"""Runs the trained model with plain NumPy, so the app itself doesn't need PyTorch."""
import numpy as np

from .clips import DEPTH, HARMLESS, PHOTO, SEEN, possible, tip_distances
from .detector import MODELS
from .store import DATA

PATH = DATA / "model.npz"
HAIR = MODELS / "hair.npz"  # learned from public recordings of hair pulling
SURE = 0.8  # how certain the model must be to warn when the rules see nothing
HAIR_IN_ZONE, HAIR_ALONE = 0.5, 0.8  # the same for the hair model, with and without a hand in the hair zone


def _conv(x, w, b):
    pad = w.shape[2] // 2
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (pad, pad))), w.shape[2], axis=1)
    flat = windows.transpose(1, 0, 2).reshape(windows.shape[1], -1)
    return np.maximum(w.reshape(len(w), -1) @ flat.T + b[:, None], 0)


def plain(x):
    """Only what the public recordings also have: positions, without depth, face movement or photo score."""
    x = x.copy()
    x[..., DEPTH] = 0
    x[..., SEEN:] = 0
    return x


class Net:
    """A few small networks that vote. vetoes and raises list the habits where testing showed that
    letting the model cancel, or start, a warning does more good than harm."""

    def __init__(self, members, classes, vetoes=None, raises=(), plain=False, photo_id=0):
        self.members, self.classes = members, list(classes)
        self.vetoes = set(self.classes if vetoes is None else vetoes) - {HARMLESS}
        self.raises = set(raises)
        self.plain = plain        # uses hand and face positions only
        self.photo_id = photo_id  # the photo model whose scores it learned with

    @classmethod
    def load(cls, path=PATH):
        try:
            with np.load(path) as d:
                members = [{k.split("/")[1]: d[k] for k in d.files if k.startswith(f"{i}/")}
                           for i in range(int(d["members"]))]
                names = lambda key: [str(c) for c in d[key]]
                return cls(members, names("classes"), names("vetoes"), names("raises"),
                           bool(d["plain"]), int(d["photo_id"]))
        except (OSError, ValueError, KeyError):
            return None

    def save(self, path=PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("model.tmp.npz")
        np.savez(tmp, plain=self.plain, photo_id=self.photo_id, members=len(self.members), classes=np.array(self.classes, str),
                 vetoes=np.array(sorted(self.vetoes), str), raises=np.array(sorted(self.raises), str),
                 **{f"{i}/{k}": v for i, m in enumerate(self.members) for k, v in m.items()})
        tmp.replace(path)

    def predict(self, x, photo_id=None):
        """x: (FRAMES, SIZE) clip. Returns {class: probability}."""
        if self.plain:
            x = plain(x)
        elif photo_id is not None and photo_id != self.photo_id:
            x = x.copy()
            x[:, PHOTO:] = 0
        x = np.concatenate([x, *tip_distances(x)], axis=1).T / 2
        total = 0
        for w in self.members:
            h = _conv(x, w["c1.weight"], w["c1.bias"])
            h = _conv(h, w["c2.weight"], w["c2.bias"])
            z = w["out.weight"] @ np.concatenate([h.max(axis=1), h.mean(axis=1)]) + w["out.bias"]
            p = np.exp(z - z.max())
            total = total + p / p.sum()
        return dict(zip(self.classes, (total / len(self.members)).tolist()))

    def allows(self, habit, p):
        """False only when the model may cancel this habit and thinks the clip is harmless."""
        return habit not in self.vetoes or p[HARMLESS] < 0.5

    def agrees(self, habit, x):
        return self.allows(habit, self.predict(x))

    def spots(self, p, x):
        """Habits the model is sure about on its own, while a hand is at the head."""
        return {h for h in self.raises if p[h] >= SURE and possible(h, x[-1])}

    def hair_chance(self, x):
        """For the public hair model: how likely is hair pulling right now, 0..1?"""
        return self.predict(x)["hair"] if possible("hair", x[-1]) else 0.0

    def sees_hair(self, x, in_zone=False):
        """Less proof is needed when the hand is in the hair zone."""
        return self.hair_chance(x) >= (HAIR_IN_ZONE if in_zone else HAIR_ALONE)

    def add_hair(self, touched, chance):
        if "nails" in touched:  # a hand at the mouth is not pulling hair
            return touched - {"hair"}
        sure = chance >= (HAIR_IN_ZONE if "hair" in touched else HAIR_ALONE)
        return touched | {"hair"} if sure else touched - {"hair"}
