from askpeps.ratelimit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_per_client_window() -> None:
    clock = Clock()
    limiter = RateLimiter(per_client=2, window=60, daily=None, clock=clock)
    assert limiter.check("a") is None
    assert limiter.check("a") is None
    reason = limiter.check("a")
    assert reason is not None and "wait" in reason
    assert limiter.check("b") is None  # other visitors are not affected
    clock.now += 61
    assert limiter.check("a") is None


def test_daily_cap_resets_next_day() -> None:
    clock = Clock()
    limiter = RateLimiter(per_client=100, daily=2, clock=clock)
    assert limiter.check("a") is None
    assert limiter.check("b") is None
    reason = limiter.check("c")
    assert reason is not None and "daily limit" in reason
    clock.now += 86400
    assert limiter.check("c") is None


def test_forgets_idle_clients() -> None:
    clock = Clock()
    limiter = RateLimiter(per_client=5, daily=None, clock=clock)
    for i in range(10_001):
        limiter.check(str(i))
    clock.now += 120
    limiter.check("new")
    assert len(limiter._hits) == 1
