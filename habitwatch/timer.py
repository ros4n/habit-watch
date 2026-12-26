"""Turn a flickering 'hand is in the zone' signal into single, calm alarms."""
from dataclasses import dataclass


@dataclass
class HabitTimer:
    dwell: float = 1.5     # seconds of contact before the alarm
    release: float = 0.8   # seconds without contact before the episode ends
    held: float = 0.0
    alarming: bool = False
    _prev: float | None = None
    _last_touch: float | None = None

    def update(self, now, touching, confirm=lambda: True):
        """Returns True once per episode, at the moment the alarm starts.

        confirm is asked when the time is up; while it says no, the alarm waits.
        """
        # A long gap (suspend, stalled camera) must not count as contact time.
        dt = 0.0 if self._prev is None else min(max(now - self._prev, 0.0), 0.3)
        self._prev = now
        if touching:
            if self._last_touch is not None:
                self.held += dt
            self._last_touch = now
        elif self._last_touch is not None and now - self._last_touch > self.release:
            self.reset()
        if touching and self.held >= self.dwell and not self.alarming and confirm():
            self.alarming = True
            return True
        return False

    @property
    def progress(self):
        return min(self.held / self.dwell, 1.0) if self.dwell > 0 else 1.0

    def reset(self):
        self.held, self.alarming, self._last_touch = 0.0, False, None
