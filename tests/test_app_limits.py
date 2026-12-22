"""Budgets and slots, on a clock the test controls."""

import asyncio

import pytest

from services.app.limits import DETAIL, LOGIN, SEARCH, SEARCH_BODY, Bounds, Limiter, Rate, Work
from services.problem import RateLimited


async def turn() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def test_policies() -> None:
    assert [(p.per_minute, p.burst) for p in (SEARCH, DETAIL, LOGIN)] == [
        (120, 30),
        (240, 60),
        (40, 20),
    ]
    assert [(p.slots, p.slots_per_client) for p in (SEARCH, DETAIL, SEARCH_BODY)] == [
        (3, 2),
        (1, 1),
        (12, 4),
    ]


def test_budget_refills_and_state_stays_bounded() -> None:
    now = 1000.1
    limiter = Limiter(bounds=Bounds(clients=2), clock=lambda: now)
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
    limiter = Limiter(bounds=Bounds(clients=10), clock=lambda: 0)
    async with limiter.admit("busy", DETAIL):
        for _ in range(DETAIL.burst - 1):
            limiter.spend("busy", DETAIL)
        for address in range(100):
            limiter.spend(address, DETAIL)
        with pytest.raises(RateLimited):
            limiter.spend("busy", DETAIL)


async def test_slots_are_shared_in_turn_and_never_leak() -> None:
    limiter = Limiter(clock=lambda: 0)
    served: list[str] = []
    finish: dict[str, asyncio.Event] = {}

    async def search(name: str) -> None:
        finish[name] = asyncio.Event()
        async with limiter.admit(name[0], SEARCH):
            served.append(name)
            await finish[name].wait()

    def start(*names: str) -> list[asyncio.Task[None]]:
        return [asyncio.create_task(search(name)) for name in names]

    async with asyncio.timeout(1):
        greedy = start(*(f"a{n}" for n in range(9)))
        await turn()
        # Two run, six wait, the ninth is refused at once.
        assert served == ["a0", "a1"] and isinstance(greedy[8].exception(), RateLimited)
        others = start("b0", "b1", "c0")
        await turn()
        assert served[2:] == ["b0"]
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
        # a5 leaves while it still waits, so the next slot goes to a6.
        greedy[5].cancel()
        await turn()
        finish["a2"].set()
        await turn()
        assert greedy[5].cancelled() and served[7:] == ["a6"]
        for task in (*greedy, *others):
            task.cancel()
        await asyncio.gather(*greedy, *others, return_exceptions=True)
        served.clear()
        fresh = start("a0", "a1", "b0")
        await turn()
        assert served == ["a0", "a1", "b0"]
        for event in finish.values():
            event.set()
        await asyncio.gather(*fresh)


async def test_waiting_ends_without_keeping_a_place() -> None:
    limiter = Limiter(bounds=Bounds(waiting=1), clock=lambda: 0)
    brief = Work(per_minute=60, burst=9, slots=1, slots_per_client=1, wait_seconds=0.01)
    async with limiter.admit("a", brief):
        for _ in range(2):
            with pytest.raises(RateLimited) as refused:
                async with limiter.admit("b", brief):
                    pass
            assert refused.value.retry_after == 1
    async with limiter.admit("b", brief):
        pass


async def test_only_sixteen_requests_wait() -> None:
    limiter = Limiter(clock=lambda: 0)

    async def run(client: int, work: Work) -> None:
        async with limiter.admit(client, work):
            pass

    async with limiter.admit("busy", DETAIL):
        waiting = [asyncio.create_task(run(client, DETAIL)) for client in range(17)]
        await turn()
        assert [task.done() for task in waiting] == [False] * 16 + [True]
        assert isinstance(waiting[16].exception(), RateLimited)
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
        await asyncio.gather(*waiting[:16])
