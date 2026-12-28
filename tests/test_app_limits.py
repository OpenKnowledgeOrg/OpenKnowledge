"""Budgets and slots, on a clock the test controls."""

import asyncio
from collections import defaultdict
from collections.abc import Callable

import pytest

from services.app.limits import (
    ACCOUNT,
    CHECKS,
    DETAIL,
    DOWNLOADS,
    FEEDBACK,
    GRAPH,
    GRAPH_NAMING,
    LIBRARY,
    LIBRARY_READS,
    LOGIN,
    RENEWAL,
    RENEWALS,
    RESOLVING,
    SEARCH,
    SEARCH_BODY,
    SIGN_INS,
    SIGN_OUT,
    ZOTERO,
    Limiter,
    Rate,
    Work,
)
from services.problem import RateLimited


async def turn() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def requests(
    work: Work,
) -> tuple[Callable[..., list[asyncio.Task[None]]], list[str], defaultdict[str, asyncio.Event]]:
    """Start requests by name, see who got a slot, and end them. The first letter is the client."""
    limiter = Limiter(clock=lambda: 0)
    served: list[str] = []
    finish = defaultdict[str, asyncio.Event](asyncio.Event)

    async def run(name: str) -> None:
        async with limiter.admit(name[0], work):
            served.append(name)
            await finish[name].wait()

    def start(*names: str) -> list[asyncio.Task[None]]:
        return [asyncio.create_task(run(name)) for name in names]

    return start, served, finish


def test_policies() -> None:
    assert [(p.per_minute, p.burst) for p in (SEARCH, DETAIL, LOGIN)] == [
        (120, 30),
        (240, 60),
        (40, 20),
    ]
    assert [(p.per_minute, p.burst) for p in (ACCOUNT, RENEWAL, SIGN_OUT)] == [
        (360, 90),
        (10, 20),
        (5, 5),
    ]
    assert [(p.per_minute, p.burst) for p in (GRAPH, GRAPH_NAMING)] == [(20, 5), (4, 2)]
    assert [
        (p.slots, p.slots_per_client, p.waiting, p.waiting_per_client)
        for p in (SEARCH, DETAIL, SEARCH_BODY, GRAPH)
    ] == [(3, 2, 5, 5), (1, 1, 12, 6), (12, 4, 16, 6), (2, 1, 2, 1)]
    # Of the 40 requests of an instance.
    assert sum(p.slots + p.waiting for p in (CHECKS, RENEWALS, SIGN_INS)) == 30
    # Every place of an instance, which takes 100 requests at once.
    places = (
        *(SEARCH, DETAIL, SEARCH_BODY, GRAPH, CHECKS, RENEWALS, SIGN_INS),
        # Building an export happens in the place of its download.
        *(LIBRARY, LIBRARY_READS, DOWNLOADS, ZOTERO, FEEDBACK),
    )
    # A resolve request runs in a search place, so only the one waiting for it comes on top.
    assert sum(p.slots + p.waiting for p in places) + RESOLVING.waiting == 100
    # One person must leave a place for checking others, and for others' library bodies or graphs.
    for places in (CHECKS, LIBRARY, LIBRARY_READS, GRAPH):
        assert places.slots_per_client < places.slots


@pytest.mark.parametrize(("work", "waits"), [(LIBRARY, True), (LIBRARY_READS, False)])
async def test_slow_library_bodies_of_one_person_leave_a_place(work: Work, waits: bool) -> None:
    start, served, finish = requests(work)
    async with asyncio.timeout(1):
        slow = start("a0", "a1", "a2")
        await turn()
        # One runs, a change waits, and the rest is refused at once.
        assert served == ["a0"] and [task.done() for task in slow] == [False, not waits, True]
        assert all(isinstance(t.exception(), RateLimited) for t in slow if t.done())
        other = start("b0", "b1")
        await turn()
        assert served == ["a0", "b0"] and other[1].done() is not waits
        for name in ("a0", "a1", "b0", "b1"):
            finish[name].set()
        await asyncio.gather(*(t for t in (*slow, *other) if not t.done()))
        assert served == ["a0", "b0", "a1", "b1"] if waits else ["a0", "b0"]


def test_budget_refills_and_state_stays_bounded() -> None:
    now = 1000.1
    limiter = Limiter(clients=2, clock=lambda: now)
    rate = Rate(per_minute=20, burst=3)
    for _ in range(3):
        limiter.spend("a", rate)
    with pytest.raises(RateLimited) as refused:
        limiter.spend("a", rate)
    assert refused.value.retry_after == 3
    limiter.spend("a", Rate(per_minute=20, burst=3))
    limiter.spend("b", rate)
    now += 3
    limiter.spend("a", rate)
    with pytest.raises(RateLimited):
        limiter.spend("a", rate)
    # A third client displaces the one seen longest ago, not the exhausted one.
    limiter.spend("c", rate)
    with pytest.raises(RateLimited):
        limiter.spend("a", rate)
    # Two more displace it as well, so its budget starts over.
    limiter.spend("d", rate)
    limiter.spend("e", rate)
    limiter.spend("a", rate)


async def test_running_client_survives_a_flood_of_addresses() -> None:
    limiter = Limiter(clients=10, clock=lambda: 0)
    async with limiter.admit("busy", DETAIL):
        for _ in range(DETAIL.burst - 1):
            limiter.spend("busy", DETAIL)
        for address in range(100):
            limiter.spend(address, DETAIL)
        with pytest.raises(RateLimited):
            limiter.spend("busy", DETAIL)


async def test_slots_are_shared_in_turn_and_never_leak() -> None:
    start, served, finish = requests(SEARCH)
    async with asyncio.timeout(1):
        greedy = start(*(f"a{n}" for n in range(8)))
        await turn()
        # Two run, five wait, the eighth is refused at once.
        assert served == ["a0", "a1"] and isinstance(greedy[7].exception(), RateLimited)
        others = start("b0", "b1", "c0")
        await turn()
        # The queue was full, so b1 and c0 took the places of a6 and a5.
        assert served[2:] == ["b0"] and [t.done() for t in greedy[2:]] == [False] * 3 + [True] * 3
        finish["a0"].set()
        await turn()
        assert served[3:] == ["b1"]
        finish["b0"].set()
        await turn()
        assert served[4:] == ["c0"]
        finish["c0"].set()
        await turn()
        assert served[5:] == ["a2"]
        # a3 gets the slot of a1 in the same step in which it is cancelled.
        greedy[1].add_done_callback(lambda _: greedy[3].cancel())
        finish["a1"].set()
        await turn()
        assert greedy[3].cancelled() and served[6:] == ["a4"]
        # a8 leaves while it still waits, so the next slot goes to a9.
        greedy += start("a8", "a9")
        await turn()
        greedy[8].cancel()
        await turn()
        finish["a2"].set()
        await turn()
        assert greedy[8].cancelled() and served[7:] == ["a9"]
        for task in (*greedy, *others):
            task.cancel()
        await asyncio.gather(*greedy, *others, return_exceptions=True)
        served.clear()
        finish.clear()
        fresh = start("a0", "a1", "b0")
        await turn()
        assert served == ["a0", "a1", "b0"]
        for event in finish.values():
            event.set()
        await asyncio.gather(*fresh)


async def test_a_few_clients_cannot_keep_others_out_of_a_full_queue() -> None:
    start, served, finish = requests(SEARCH_BODY)
    async with asyncio.timeout(1):
        greedy = {f"{c}{n}": start(f"{c}{n}")[0] for c in "abc" for n in range(10)}
        await turn()
        # Twelve run and sixteen wait: six of b, and five each of a and c after c8 took a place.
        refused = {"a9", "c9"}
        assert len(served) == 12 and {n for n, t in greedy.items() if t.done()} == refused
        others = start("d0")
        await turn()
        refused.add("b9")
        assert {n for n, t in greedy.items() if t.done()} == refused
        assert all(isinstance(greedy[name].exception(), RateLimited) for name in refused)
        # a8 loses its place in the same step in which it is cancelled.
        others += start("e0")
        greedy["a8"].cancel()
        await turn()
        assert greedy["a8"].cancelled() and not others[1].done()
        # d gets two more places. A fourth would leave it with more than the client losing one.
        others += start("d1", "d2", "d3")
        await turn()
        assert [task.done() for task in others] == [False, False, False, False, True]
        for name in ("a0", "b0"):
            finish[name].set()
        await turn()
        assert served[12:] == ["d0", "e0"]
        for task in (*greedy.values(), *others):
            task.cancel()
        await asyncio.gather(*greedy.values(), *others, return_exceptions=True)
        # Exactly the twelve slots are free again.
        served.clear()
        finish.clear()
        fresh = start(*(f"{c}{n}" for c in "abcd" for n in range(4)))
        await turn()
        assert served == [f"{c}{n}" for c in "abc" for n in range(4)]
        for task in fresh:
            task.cancel()
        await asyncio.gather(*fresh, return_exceptions=True)


async def test_waiting_ends_without_keeping_a_place() -> None:
    limiter = Limiter(clock=lambda: 0)
    brief = Work(per_minute=60, burst=9, slots=1, slots_per_client=1, wait_seconds=0.01, waiting=1)
    async with limiter.admit("a", brief):
        for _ in range(2):
            with pytest.raises(RateLimited) as refused:
                async with limiter.admit("b", brief):
                    pass
            assert refused.value.retry_after == 1
    async with limiter.admit("b", brief):
        pass


async def test_detail_wait_queue_is_bounded() -> None:
    limiter = Limiter(clock=lambda: 0)

    async def run(client: int, work: Work) -> None:
        async with limiter.admit(client, work):
            pass

    async with limiter.admit("busy", DETAIL):
        waiting = [asyncio.create_task(run(client, DETAIL)) for client in range(DETAIL.waiting + 1)]
        await turn()
        assert [task.done() for task in waiting] == [False] * DETAIL.waiting + [True]
        assert isinstance(waiting[DETAIL.waiting].exception(), RateLimited)
        # A full queue of lookups leaves searches their own places.
        async with (
            limiter.admit("a", SEARCH),
            limiter.admit("a", SEARCH),
            limiter.admit("b", SEARCH),
        ):
            search = asyncio.create_task(run(0, SEARCH))
            await turn()
            assert not search.done()
        await search
    async with asyncio.timeout(1):
        await asyncio.gather(*waiting[: DETAIL.waiting])
