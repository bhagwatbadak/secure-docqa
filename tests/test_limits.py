from datetime import date, timedelta

from src.limits import DailyCounter


def test_counter_blocks_after_limit():
    c = DailyCounter(2)
    assert c.allow(); c.record()
    assert c.allow(); c.record()
    assert not c.allow()


def test_counter_resets_on_new_day():
    c = DailyCounter(1)
    c.record()
    assert not c.allow()
    c._day = date.today() - timedelta(days=1)     # pretend the count is from yesterday
    assert c.allow()
