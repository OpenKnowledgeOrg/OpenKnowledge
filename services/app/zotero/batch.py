"""A page of citations, then child notes for parents confirmed on that page."""

from html import escape
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field, StrictBool, TypeAdapter

from openknowledge_contracts.api import CorpusId
from services.app.user.zotero import Store
from services.app.zotero.client import Key, Zotero
from services.problem import Problem


class Approval(BaseModel, extra="forbid"):
    key: Key
    version: int = Field(ge=0)
    action: Literal["adopt", "retry", "add"]


class Batch(BaseModel, extra="forbid"):
    user: int = Field(gt=0)
    folder: UUID | None = None
    collection: Key | None = None
    notes: StrictBool = False
    after: tuple[AwareDatetime, CorpusId] | None = None
    approve: list[Approval] = Field(default_factory=list[Approval], max_length=50)


type State = Literal[
    "missing",
    "uncertain",
    "trashed",
    "collision",
    "present",
    "ask_add",
    "denied",
    "locked",
    "conflict",
    "rate_limited",
    "unavailable",
    "invalid",
    "failed",
    "confirmed",
    "recheck",
    "skipped",
]
_REFUSED = {400, 403, 409, 413, 429}
_FAILURES: dict[int, State] = {
    403: "denied",
    409: "locked",
    412: "conflict",
    429: "rate_limited",
    503: "unavailable",
}


class Result(BaseModel):
    paper: str
    note: bool
    state: State
    key: str | None = None
    version: int | None = None
    title: str | None = None


class Remote(BaseModel):
    key: Key
    version: int = Field(gt=0)
    itemType: str
    title: str = ""
    parentItem: str | None = None
    deleted: bool = False
    collections: list[Key] = Field(default_factory=list)


class Item(BaseModel):
    data: Remote


class Failure(BaseModel):
    code: int


class Written(BaseModel):
    successful: dict[str, Item]
    unchanged: dict[str, Key]
    failed: dict[str, Failure]


type Objects = dict[str, dict[str, object]]
_ITEMS = TypeAdapter(Annotated[list[Item], Field(max_length=50)])


def child(key: str, note: str) -> dict[str, object]:
    return {
        "itemType": "note",
        "parentItem": key,
        "note": "<p>" + escape(note).replace("\n", "<br>") + "</p>",
    }


def matches(remote: Remote, payload: dict[str, object]) -> bool:
    if payload["itemType"] == "note":
        return remote.itemType == "note" and remote.parentItem == payload["parentItem"]
    return remote.itemType not in ("note", "attachment", "annotation") and not remote.parentItem


async def send(
    store: Store, client: Zotero, batch: Batch, objects: Objects, *, note: bool
) -> list[Result]:
    if not objects:
        return []
    rows = await store.reserve(batch.user, list(objects), note)
    keys = ",".join(row.object_key for row in rows)
    found = _ITEMS.validate_python(
        await client.api("/items?includeTrashed=1&limit=50&itemKey=" + keys)
    )
    current = {item.data.key: item.data for item in found}
    approved = {(a.key, a.version, a.action) for a in batch.approve}
    destination = None if note else batch.collection
    results: dict[str, Result] = {}
    writes: Objects = {}
    adopted: list[str] = []
    new: list[str] = []
    for row in rows:
        key: str = row.object_key
        payload = objects[row.paper_id]
        result = results[key] = Result(paper=row.paper_id, note=note, key=key, state="missing")
        remote = current.get(key)
        if remote is None:
            if row.state == "confirmed":
                continue
            if row.state == "pending" and (key, 0, "retry") not in approved:
                result.state = "uncertain"
                result.version = 0
                continue
            writes[key] = dict(payload, key=key, version=0)
            if destination:
                writes[key]["collections"] = [destination]
            new.append(key)
            continue
        result.version = remote.version
        result.title = remote.title[:500]
        if remote.deleted:
            result.state = "trashed"
        elif row.state == "reserved" or not matches(remote, payload):
            result.state = "collision"
        elif row.state == "pending" and (key, remote.version, "adopt") not in approved:
            result.state = "uncertain"
        else:
            if row.state == "pending":
                adopted.append(key)
            result.state = "present"
            if destination and destination not in remote.collections:
                result.state = "ask_add"
                if (key, remote.version, "add") in approved:
                    writes[key] = dict(
                        key=key,
                        version=remote.version,
                        collections=[*remote.collections, destination],
                    )
    if adopted:
        await store.mark(batch.user, adopted, "confirmed")
    if writes:
        # Even if the answer never arrives, the next page must reconcile these keys first.
        await store.mark(batch.user, new, "pending")
        try:
            reply = Written.model_validate(await client.api("/items", list(writes.values())))
        except Problem as error:
            if new and error.status in _REFUSED:
                await store.mark(batch.user, new, "reserved")
            raise
        confirmed: list[str] = []
        rejected: list[str] = []
        for n, key in enumerate(writes):
            i = str(n)
            result = results[key]
            result.state = "uncertain"
            if i in reply.failed:
                code = reply.failed[i].code
                result.state = _FAILURES.get(code, "invalid" if 400 <= code < 500 else "failed")
                if key in new and code in _REFUSED:
                    rejected.append(key)
            elif i in reply.successful:
                item = reply.successful[i].data
                if (
                    item.key == key
                    and not item.deleted
                    and matches(item, objects[result.paper])
                    and (not destination or destination in item.collections)
                ):
                    result.state = "confirmed"
                    result.version = item.version
                    confirmed.append(key)
            elif reply.unchanged.get(i) == key:
                # A key alone does not establish membership or parentage. Read again on repeat.
                result.state = "recheck"
        if confirmed:
            await store.mark(batch.user, confirmed, "confirmed")
        if rejected:
            await store.mark(batch.user, rejected, "reserved")
    return list(results.values())
