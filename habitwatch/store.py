"""Settings and daily counts, kept as small JSON files on this computer."""
import json
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, timedelta
from pathlib import Path

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "habit-watch"
DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "habit-watch"


def _read(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


@dataclass
class Settings:
    habits: list = field(default_factory=lambda: ["nails", "hair", "brows"])
    dwell: float = 1.5
    hair_dwell: float = 0.4  # the hair model has already watched for a moment, so it can warn sooner
    size: float = 1.0
    sound: bool = True
    screen: bool = True
    objects: bool = True   # stay quiet while a cup, food or phone is in the hand
    coach: bool = True
    model: bool = True     # let the trained model, if there is one, double-check
    hair_model: bool = True  # also use the public hair model, not only the hair zone
    person: str = "me"

    @classmethod
    def load(cls):
        known = {f.name: f.type for f in fields(cls)}
        s = cls()
        for k, v in _read(CONFIG / "settings.json").items():
            if k in known and isinstance(v, (int, float) if known[k] is float else known[k]):
                setattr(s, k, v)
        s.hair_dwell = min(max(s.hair_dwell, 0.2), 3.0)
        s.dwell, s.size = min(max(s.dwell, 0.5), 5.0), min(max(s.size, 0.7), 1.4)
        return s

    def save(self):
        _write(CONFIG / "settings.json", asdict(self))


class Stats:
    def __init__(self):
        self.path, self.more_path = DATA / "stats.json", DATA / "progress.json"
        self.days = _read(self.path)
        more = _read(self.more_path)
        self.hours = more.get("hours", {})        # "14" -> warnings between 14:00 and 15:00
        self.best = more.get("best_streak", 0)    # seconds

    def _save(self):
        _write(self.path, self.days)
        _write(self.more_path, {"hours": self.hours, "best_streak": self.best})

    def add(self, habit, by=1):
        """Count a warning, or take one back with by=-1."""
        now = datetime.now()
        for table, key in ((self.days.setdefault(now.date().isoformat(), {}), habit),
                           (self.hours, str(now.hour))):
            table[key] = max(table.get(key, 0) + by, 0)
        self._save()

    def streak(self, seconds):
        if seconds > self.best:
            self.best = int(seconds)
            self._save()

    def busiest_hour(self):
        """The hour with the most warnings, once there are enough to mean something."""
        if sum(self.hours.values()) < 10:
            return None
        return int(max(self.hours, key=self.hours.get))

    def today(self):
        return self.days.get(date.today().isoformat(), {})

    def week(self):
        """[(day, total)] for the last seven days, oldest first."""
        days = [date.today() - timedelta(d) for d in range(6, -1, -1)]
        return [(d, sum(self.days.get(d.isoformat(), {}).values())) for d in days]
