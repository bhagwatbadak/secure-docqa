"""
limits.py - a simple daily counter shared by ALL visitors of the app.

Why: a free LLM key has a daily quota. If many people use your public demo,
the quota runs out. This counter lets the app switch to "Without LLM" mode
before that happens. It resets automatically at midnight.
"""
import threading
from datetime import date


class DailyCounter:
    def __init__(self, max_per_day: int):
        self.max = max_per_day
        self.count = 0
        self._day = date.today()
        self._lock = threading.Lock()      # several visitors can click at the same time

    def _roll_over(self):
        if date.today() != self._day:      # a new day started: reset
            self._day = date.today()
            self.count = 0

    def allow(self) -> bool:
        with self._lock:
            self._roll_over()
            return self.count < self.max

    def record(self) -> None:
        with self._lock:
            self._roll_over()
            self.count += 1
