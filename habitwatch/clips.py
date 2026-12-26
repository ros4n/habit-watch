"""Two-second clips of hand and face points: the training data. No pictures are stored."""
import re
import time

import numpy as np

from .store import DATA
from .zones import HABITS, TIPS

FRAMES, RATE = 24, 12          # two seconds at 12 steps per second
SECONDS = FRAMES / RATE
HAND = 64                      # one "is there a hand" flag, 21 points (x, y) and their 21 depths
XY = 43                        # where the depths start inside a hand
# Face movements that help tell biting from resting. Left and right are averaged.
SHAPES = (("jawOpen",), ("mouthClose",), ("mouthFunnel",), ("mouthPucker",), ("mouthRollLower",),
          ("mouthRollUpper",), ("mouthShrugLower",), ("mouthShrugUpper",),
          ("eyeBlinkLeft", "eyeBlinkRight"), ("browDownLeft", "browDownRight"))
MOUTH_AT = 2 * HAND
SEEN = MOUTH_AT + 2            # flag: the face itself was visible, not just remembered
PHOTO = SEEN + 1 + len(SHAPES)  # flag and score of the nail-biting photo model (photo.py)
SIZE = PHOTO + 2
DEPTH = [i * HAND + k for i in (0, 1) for k in range(XY, HAND)]
HEAD_MIDDLE = (0.0, -0.1)
NEAR = 1.9                     # fingertips within this many eye distances of the head's middle
FOLDER = DATA / "clips"
ZONE_KEYS = list(HABITS)

HARMLESS = "harmless"
# folder: (what the person sees, what the model learns it as)
LABELS = {
    "nails": ("Biting nails", "nails"),
    "hair": ("Pulling hair", "hair"),
    "brows": ("Pulling brows or lashes", "brows"),
    "drinking": ("Eating or drinking", HARMLESS),
    "chin": ("Resting chin or fist on face", HARMLESS),
    "scratch": ("Scratching, fixing hair or glasses", HARMLESS),
    "work": ("Normal work", HARMLESS),
    "wrong_alert": ("Wrong alerts", HARMLESS),
}


def encode(face, hands, depths=None, shapes=None, photo=None):
    """One frame as numbers, measured from the face so distance and position don't matter."""
    v = np.zeros(SIZE, np.float32)
    if face is None:
        return v
    depths = depths or [np.zeros(21)] * len(hands)
    local = [(face.local(h), d / face.unit) for h, d in zip(hands, depths)]
    local.sort(key=lambda q: np.linalg.norm(q[0][list(TIPS)] - face.mouth, axis=1).min())
    for i, (q, d) in enumerate(local[:2]):
        v[i * HAND] = 1
        v[i * HAND + 1:i * HAND + XY] = np.clip(q, -4, 4).ravel()
        v[i * HAND + XY:(i + 1) * HAND] = np.clip(d, -4, 4)
    v[MOUTH_AT:SEEN] = face.mouth
    if shapes is not None:
        v[SEEN], v[SEEN + 1:PHOTO] = 1, shapes
    if photo is not None:
        v[PHOTO:] = 1, photo
    return v


def tips(x, hand):
    """Fingertip positions of one hand: (..., 5, 2). Works on NumPy arrays and PyTorch tensors."""
    at = [hand * HAND + 1 + 2 * t + k for t in TIPS for k in (0, 1)]
    return x[..., at].reshape(*x.shape[:-1], 5, 2)


def tip_distances(x):
    """How far each fingertip is from the mouth, per hand; 0 when there is no hand."""
    return [((tips(x, i) - x[..., None, MOUTH_AT:SEEN]) ** 2).sum(-1) ** 0.5 * x[..., i * HAND:i * HAND + 1]
            for i in (0, 1)]


def near_head(x):
    """For each frame: is a fingertip close enough to the head for a habit to be possible?"""
    close = [(np.linalg.norm(tips(x, i) - np.array(HEAD_MIDDLE), axis=-1).min(-1) < NEAR) & (x[..., i * HAND] == 1)
             for i in (0, 1)]
    return close[0] | close[1]


def possible(habit, x):
    """For each frame: could this habit be happening? Long hair can be pulled well away from the head."""
    return x[..., 0] == 1 if habit == "hair" else near_head(x)


def zone_bits(touched):
    return sum(1 << i for i, z in enumerate(ZONE_KEYS) if z in touched)


def cut(buffer, end):
    """Clip ending at time `end` from [(time, features, zone bits)], or None if too short."""
    if not buffer or buffer[0][0] > end - SECONDS + 0.25 or buffer[-1][0] < end - 0.25:
        return None
    times = np.array([b[0] for b in buffer])
    want = end - (FRAMES - 1 - np.arange(FRAMES)) / RATE
    pick = np.abs(times[None] - want[:, None]).argmin(axis=1)
    return (np.stack([buffer[i][1] for i in pick]),
            np.array([buffer[i][2] for i in pick], np.uint8))


def usable(label, x):
    """Skip clips where the camera didn't see what the label promises."""
    has_face = (x[:, MOUTH_AT + 1] != 0).mean() >= 0.5
    has_hand = (x[:, 0] == 1).mean() >= 0.5
    return has_face and (has_hand or label == "work")


def save(label, person, session, n, clip, photo_id=0):
    person = re.sub(r"[^\w-]+", "-", person.strip().lower()).strip("-_") or "me"
    person = re.sub(r"_+", "-", person)
    path = FOLDER / label / f"{person}__{session}__{n}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=clip[0], zones=clip[1], photo_id=photo_id)


def new_session():
    return time.strftime("%Y%m%d-%H%M%S")


def counts():
    return {k: len(list((FOLDER / k).glob("*.npz"))) for k in LABELS}


def load(photo_id=0):
    """[(label, person, person+session, features, zone bits)]

    Photo scores made by another photo model than photo_id are left out, because scores don't compare.
    """
    out = []
    for label in LABELS:
        for p in sorted((FOLDER / label).glob("*.npz")):
            person, session, _ = p.stem.split("__")
            with np.load(p) as d:
                x = d["x"].copy()
                if int(d["photo_id"]) != photo_id:
                    x[:, PHOTO:] = 0
                out.append((label, person, f"{person}__{session}", x, d["zones"]))
    return out
