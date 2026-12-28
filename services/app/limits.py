"""Request budgets and fair slots per client, in the memory of one app process."""

from asyncio import CancelledError, Future, get_running_loop, wait
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncGenerator, Callable, Hashable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from math import ceil
from time import monotonic

from openknowledge_contracts.api import CONCURRENT_READS, READ_SECONDS
from services.http import BODY_SECONDS
from services.problem import RateLimited
from services.service_auth import TOKEN_SECONDS


# Compared by identity: two policies with equal numbers still have separate budgets.
@dataclass(frozen=True, eq=False)
class Rate:
    per_minute: int
    burst: int

    @property
    def interval(self) -> float:
        return 60 / self.per_minute


@dataclass(frozen=True, eq=False)
class Places:
    """How many requests of one kind run and wait. No kind takes the places of another."""

    slots: int
    slots_per_client: int
    wait_seconds: float
    waiting: int = 16
    waiting_per_client: int = 6


@dataclass(frozen=True, eq=False)
class Work(Places, Rate):
    """A rate whose requests also occupy one of a few slots while they run."""


# Outlasts search, so a slot becomes free only after its work in the store has ended. If the
# browser leaves, both end early.
UPSTREAM_SECONDS = READ_SECONDS + 2
# Outlasts the graph worker's 25-second exploration deadline by two seconds.
GRAPH_UPSTREAM_SECONDS = 27

# One sign-in spends two, so ten people behind one address can start together.
LOGIN = Rate(per_minute=40, burst=20)
DETAIL = Work(
    per_minute=240,
    burst=60,
    slots=1,
    slots_per_client=1,
    # As long as one request can hold the only slot, so that the next client gets its turn.
    wait_seconds=TOKEN_SECONDS + UPSTREAM_SECONDS,
    # Four fewer waiting places than before: reserved for GRAPH below.
    waiting=12,
)
SEARCH = Work(
    per_minute=120,
    burst=30,
    slots=CONCURRENT_READS - DETAIL.slots,
    slots_per_client=2,
    # Outlasts most searches, so a short burst waits for its turn.
    wait_seconds=5,
    # Eleven fewer than the others: three for exports, three for Zotero, four for feedback and one
    # for a resolve request that waits.
    waiting=5,
    waiting_per_client=5,
)
# Receiving a search, resolve or graph exploration body. A slow sender holds one of these slots
# and never one for searching or graph work, and broken bodies count too.
SEARCH_BODY = Work(
    per_minute=SEARCH.per_minute,
    burst=SEARCH.burst,
    slots=12,
    slots_per_client=4,
    wait_seconds=BODY_SECONDS,
)
# Interactive graph exploration. Responses can reach ~10 MiB, so at most two run at once and one
# client never takes both places.
GRAPH = Work(
    per_minute=20,
    burst=5,
    slots=2,
    slots_per_client=1,
    wait_seconds=5,
    waiting=2,
    waiting_per_client=1,
)
# Per-visitor LLM label generation budget. Exceeding it falls back to instant c-TF-IDF labels.
GRAPH_NAMING = Rate(per_minute=4, burst=2)
# Matching a reference list, up to 25 references a request, which the browser sends one after
# another. A list of 300 takes 12 requests within the burst, and a longer one waits for the budget.
RESOLVE = Rate(per_minute=20, burst=12)
# One resolve request at a time, of all clients, takes or waits for a search place, so that lists
# leave the other places to searches. One request of another client may wait as long as a search
# can run, and takes the place before the next request of the list that held it.
RESOLVING = Places(
    slots=1, slots_per_client=1, wait_seconds=READ_SECONDS, waiting=1, waiting_per_client=1
)
# Budgets of one session, so that a stolen cookie spends nothing of its owner's other sessions.
# Without public search, every search and lookup needs a check.
ACCOUNT = Rate(per_minute=SEARCH.per_minute + DETAIL.per_minute, burst=SEARCH.burst + DETAIL.burst)
# Library changes and exports, per person. Receiving a body holds one of these places, so a slow
# sender takes no place of an account check. The rest runs in the places below. The places are
# shared by the instance, and one person never takes all of them. A body arrives in milliseconds,
# so a short burst waits here and then in the place of its check, not refused.
LIBRARY = Work(
    per_minute=120,
    burst=60,
    slots=2,
    slots_per_client=1,
    wait_seconds=BODY_SECONDS,
    waiting=2,
    waiting_per_client=1,
)
# Library questions with a body: filtering the papers and which results are saved. Apart from
# changes, so that a page of search results or typing in a filter never uses those up. They give
# way to changes and never wait: the browser asks again.
LIBRARY_READS = Work(
    per_minute=SEARCH.per_minute + DETAIL.per_minute,
    burst=SEARCH.burst + DETAIL.burst,
    slots=2,
    slots_per_client=1,
    wait_seconds=BODY_SECONDS,
    waiting=0,
    waiting_per_client=0,
)
# Every request that calls Zotero, except a sign-out, which ends a temporary key even while a batch
# of the same person runs.
ZOTERO = Places(slots=3, slots_per_client=1, wait_seconds=5, waiting=0, waiting_per_client=0)
# Exports, from the first query until the file is sent or given up: it is in memory all along. Three
# files of at most 24 MiB fit in an instance, one for each person.
DOWNLOADS = Places(slots=3, slots_per_client=1, wait_seconds=5, waiting=0, waiting_per_client=0)
# Building the file, which takes a CPU. One at a time, and the other downloads wait for it.
EXPORTS = Places(slots=1, slots_per_client=1, wait_seconds=5, waiting=2, waiting_per_client=1)
# Calls to WorkOS, whose limits all users share. A session needs one renewal in 5 minutes, but
# every tab that is open then makes its own.
RENEWAL = Rate(per_minute=10, burst=20)
# Apart from renewals, so that these cannot use up what ends the session.
SIGN_OUT = Rate(per_minute=5, burst=5)

# Places for account requests, by what they wait for. Each request uses one kind at a time. Running
# and waiting they take at most 30 of the 100 requests of an instance, searches and paper pages 50,
# graph exploration 4, library bodies 6, exports 3, Zotero 3 and feedback 4.
# Two parts of a sign-out run outside of them: writing to Postgres and ending a temporary key at
# Zotero.
# Checks of a valid token need only Postgres and take milliseconds. Per person, enough for ten tabs
# at once, and one person never runs them all.
CHECKS = Places(slots=4, slots_per_client=3, wait_seconds=3, waiting=8, waiting_per_client=7)
# Renewals and sign-outs, which wait for WorkOS. Per person, also enough for ten tabs.
RENEWALS = Places(slots=4, slots_per_client=4, wait_seconds=3, waiting=6)
# Callbacks, which anyone can send. Per address, and one can use them all: if WorkOS takes half a
# second, ten people behind it can come back within two seconds, right after a start as well. If all
# ten come at the same instant, eight are admitted. More would take places that are left for search.
SIGN_INS = Places(slots=4, slots_per_client=4, wait_seconds=3, waiting=4)
# Feedback, from receiving it to storing it. Few, since a slow sender holds one for its whole body.
FEEDBACK = Places(slots=2, slots_per_client=1, wait_seconds=3, waiting=2, waiting_per_client=1)


@dataclass
class _Pool:
    """Invariant: no client waits while it could run."""

    places: Places
    running: Counter[Hashable] = field(default_factory=Counter[Hashable])
    # A waiter ends with True once it has a slot, or with False if it lost its place.
    waiting: OrderedDict[Hashable, deque[Future[bool]]] = field(
        default_factory=OrderedDict[Hashable, deque[Future[bool]]]
    )

    def take(self, client: Hashable) -> bool:
        free = (
            self.running.total() < self.places.slots
            and self.running[client] < self.places.slots_per_client
        )
        if free:
            self.running[client] += 1
        return free

    def release(self, client: Hashable) -> None:
        self.running[client] -= 1
        if not self.running[client]:
            del self.running[client]
        # Whoever was just served goes behind everyone else.
        if client in self.waiting:
            self.waiting.move_to_end(client)
        # One release lets at most one waiting request run.
        for following, queue in self.waiting.items():
            if self.take(following):
                waiter = queue.popleft()
                self.waiting.move_to_end(following)
                if not queue:
                    del self.waiting[following]
                waiter.set_result(True)
                return

    def displace(self, client: Hashable) -> bool:
        """Free a place for the client, unless it would then hold more than the one losing it."""
        most = max(self.waiting.values(), key=len, default=deque[Future[bool]]())
        if len(self.waiting.get(client, ())) + 1 > len(most) - 1:
            return False
        most.pop().set_result(False)
        return True

    def enqueue(self, client: Hashable) -> Future[bool]:
        waiter: Future[bool] = get_running_loop().create_future()
        self.waiting.setdefault(client, deque()).append(waiter)
        return waiter

    def leave(self, client: Hashable, waiter: Future[bool]) -> bool:
        """Stop waiting and tell whether the client has a slot."""
        if waiter.done():
            return waiter.result()
        queue = self.waiting[client]
        queue.remove(waiter)
        if not queue:
            del self.waiting[client]
        return False


class Limiter:
    """Refuse with RateLimited. Every method runs on the event loop of the app."""

    def __init__(self, *, clients: int = 10_000, clock: Callable[[], float] = monotonic) -> None:
        # Holds exactly as long as it exceeds the clients that can run or wait, under 100.
        self._clients = clients
        self._clock = clock
        # When each budget is full again, least recently seen client first.
        self._full_at: OrderedDict[Hashable, dict[Rate, float]] = OrderedDict()
        self._pools: dict[Places, _Pool] = {}

    def spend(self, client: Hashable, rate: Rate) -> None:
        """Take one request from the client's budget."""
        now = self._clock()
        if client not in self._full_at:
            self._forget_idle(now)
        full_at = self._full_at.setdefault(client, {})
        self._full_at.move_to_end(client)
        # Rounded, because sums of intervals are not exact.
        spent = round(max(0.0, full_at.get(rate, now) - now) / rate.interval, 6)
        if spent > rate.burst - 1:
            raise RateLimited(ceil((spent - rate.burst + 1) * rate.interval))
        full_at[rate] = now + (spent + 1) * rate.interval

    @asynccontextmanager
    async def admit(self, client: Hashable, work: Work) -> AsyncGenerator[None]:
        """Spend one request, then hold a slot for the length of the block."""
        self.spend(client, work)
        async with self.hold(client, work):
            yield

    @asynccontextmanager
    async def hold(self, client: Hashable, places: Places) -> AsyncGenerator[None]:
        """Hold a slot for the length of the block."""
        pool = self._pools.setdefault(places, _Pool(places))
        if not pool.take(client):
            await self._wait(client, pool)
        try:
            yield
        finally:
            pool.release(client)

    async def _wait(self, client: Hashable, pool: _Pool) -> None:
        """Return with a slot, or raise without one."""
        places = pool.places
        refused = RateLimited(ceil(places.wait_seconds))
        full = sum(map(len, pool.waiting.values())) >= places.waiting
        if len(pool.waiting.get(client, ())) >= places.waiting_per_client or (
            full and not pool.displace(client)
        ):
            raise refused
        waiter = pool.enqueue(client)
        try:
            # Unlike wait_for, this never cancels the waiter, so its result stays readable.
            await wait((waiter,), timeout=places.wait_seconds)
        except CancelledError:
            if pool.leave(client, waiter):
                pool.release(client)
            raise
        if not pool.leave(client, waiter):
            raise refused

    def _busy(self, client: Hashable) -> bool:
        return any(client in p.running or client in p.waiting for p in self._pools.values())

    def _forget_idle(self, now: float) -> None:
        """Drop clients with full budgets and, at capacity, the one seen longest ago."""
        while True:
            # Only running and waiting clients are skipped, so this looks at a few at most.
            oldest = next((c for c in self._full_at if not self._busy(c)), None)
            if oldest is None or (
                len(self._full_at) < self._clients
                and max(self._full_at[oldest].values(), default=now) > now
            ):
                return
            del self._full_at[oldest]
