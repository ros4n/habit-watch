"""Turns the public hair-pulling recordings into clips like the ones the app saves.

    python -m habitwatch.public day-1-3-bfrb.zip day-4-5-6-bfrb.zip

The files come from Kaggle (novasparkrext/day-1-3-bfrb and day-4-5-6-bfrb, listed as CC0): MediaPipe body and
hand points of four people, 15 per second, with the times of "hair pulling" and "grooming". No pictures.
"""
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

from . import clips
from .zones import HEAD_C, HEAD_R, TIPS

PATH = Path(__file__).resolve().parent.parent / "data" / "public_hair.npz"
PER_SESSION = 45        # clips of each kind from one session, so long sessions don't dominate
WIDE = 9 / 16           # the points were stretched from a 16:9 video
KINDS = {"hair pulling": "hair", "grooming": "scratch"}


def seconds(text):
    total = 0.0
    for part in text.strip().split(":"):
        total = total * 60 + float(part)
    return total


def read(archive, name, notes):
    """One session as (features at 12 per second, hair-zone flags, [(start, end, kind)])."""
    points = [f"pose_{k}_{a}" for k in (3, 6, 9, 10) for a in "xy"]
    points += [f"{side}_{k}_{a}" for side in ("lh", "rh") for k in range(21) for a in "xyz"]
    with archive.open(name) as f:
        head = f.readline().decode().strip().split(",")
        use = [head.index(c) for c in ["timestamp_ms", "lh_present", "rh_present", *points]]
        a = np.genfromtxt(io.TextIOWrapper(f), delimiter=",", usecols=use)
    grid = np.arange(0, a[-1, 0] / 1000, 1 / clips.RATE)
    a = a[np.clip(np.searchsorted(a[:, 0] / 1000, grid), 0, len(a) - 1)]
    pose = a[:, 3:11].reshape(-1, 4, 2) * [1, WIDE]
    hand = a[:, 11:].reshape(-1, 2, 21, 3) * [1, WIDE, 1]
    right, left, mouth = pose[:, 1], pose[:, 0], pose[:, 2:].mean(1)
    origin, across = (left + right) / 2, left - right
    eye = np.maximum(np.linalg.norm(across, axis=1), 1e-3)
    unit = np.maximum(np.maximum(eye, 1.2 * np.linalg.norm(mouth - origin, axis=1)), 0.05)
    ex = across / eye[:, None]
    ey = np.stack([-ex[:, 1], ex[:, 0]], 1)
    ey[ey[:, 1] < 0] *= -1
    local = lambda p, o, u: np.stack([((p - o) * ex.reshape(-1, *[1] * (p.ndim - 2), 2)).sum(-1),
                                      ((p - o) * ey.reshape(-1, *[1] * (p.ndim - 2), 2)).sum(-1)], -1) / u
    xy = local(hand[..., :2], origin[:, None, None], unit[:, None, None, None])
    m = local(mouth, origin, unit[:, None])
    depth = (hand[..., 2] - hand[:, :, :1, 2]) / unit[:, None, None]
    there = (a[:, 1:3] > 0) & np.isfinite(xy).all((2, 3)) & np.isfinite(m).all(1)[:, None]
    far = np.where(there, np.linalg.norm(xy[:, :, list(TIPS)] - m[:, None, None], axis=-1).min(-1), np.inf)
    order = np.argsort(far, axis=1)
    x = np.zeros((len(a), clips.SIZE), np.float32)
    rows = np.arange(len(a))
    for i in (0, 1):
        h = order[:, i]
        on = there[rows, h]
        x[on, i * clips.HAND] = 1
        x[on, i * clips.HAND + 1:i * clips.HAND + clips.XY] = np.clip(xy[rows, h][on], -4, 4).reshape(-1, 42)
        x[on, i * clips.HAND + clips.XY:(i + 1) * clips.HAND] = np.clip(depth[rows, h][on], -4, 4)
    good = np.isfinite(m).all(1)
    x[good, clips.MOUTH_AT:clips.SEEN] = m[good]
    spans = []
    for r in csv.DictReader(io.StringIO(archive.read(notes).decode("utf-8-sig", "replace"))):
        try:
            v = list(r.values())
            kind = KINDS.get((r.get("label") or v[-1]).strip().lower().replace("_", " "))
            if kind:
                spans.append((seconds(v[0]), seconds(v[1]), kind))
        except (ValueError, AttributeError, TypeError):
            continue
    return x, in_hair_zone(x), spans


def in_hair_zone(x):
    """What the plain rules would say (zones.py, with an average face outline)."""
    out = np.zeros(len(x), bool)
    for i in (0, 1):
        q = clips.tips(x, i)[:, :3]
        head = (((q - HEAD_C) / HEAD_R) ** 2).sum(-1) <= 1
        face = (((q - (0, 0.32)) / (0.75, 0.97)) ** 2).sum(-1) <= 1
        above = q[..., 1] < x[:, None, clips.MOUTH_AT + 1]
        out |= ((head & ~face & above).sum(1) >= 2) & (x[:, i * clips.HAND] == 1)
    return out


def sessions(paths):
    for path in paths:
        archive = zipfile.ZipFile(path)
        names = archive.namelist()
        for n in names:
            if n.endswith("features.csv"):
                notes = [k for k in names if k.startswith(n[:-len("features.csv")]) and "annot" in k]
                if notes:
                    who, s = re.search(r"(P\d+)_(S\d+)", n).groups()
                    yield str(path), n, notes[0], who, n.split("/")[0] + s


def cut(x, zone, spans, rng):
    """[(kind, clip, zone bits)]: two seconds each, fully inside or well outside the marked times."""
    ends = {"hair": [], "scratch": [], "work": []}
    for s, e, kind in spans:
        ends[kind] += list(np.arange(s + 2, e + 0.01, 2))
    ends["work"] = [t for t in np.arange(5, len(x) / clips.RATE, 2) if all(t + 1 < s or t - 3 > e for s, e, _ in spans)]
    out = []
    for kind, times in ends.items():
        for t in rng.permutation(times)[:PER_SESSION]:
            i = int(t * clips.RATE)
            if clips.FRAMES <= i <= len(x):
                bits = np.where(zone[i - clips.FRAMES:i], clips.zone_bits({"hair"}), 0).astype(np.uint8)
                out.append((kind, x[i - clips.FRAMES:i], bits))
    return out


def _one(job):
    path, name, notes, who, session, seed = job
    return [(k, who, session, x, z) for k, x, z in
            cut(*read(zipfile.ZipFile(path), name, notes), np.random.default_rng(seed))]


def load():
    """[(label, person, session, features, zone bits)] like clips.load(), or [] if the file isn't there."""
    if not PATH.exists():
        return []
    with np.load(PATH) as d:
        x = np.zeros((len(d["x"]), clips.FRAMES, clips.SIZE), np.float32)
        x[:, :, :clips.SEEN] = d["x"]
        return [(str(k), f"public-{p}", f"public-{s}", v, z)
                for k, p, s, v, z in zip(d["kind"], d["person"], d["session"], x, d["zones"])]


def main(paths):
    from multiprocessing import Pool
    jobs = [(*s, i) for i, s in enumerate(sessions(paths))]
    with Pool(6) as pool:
        rows = [r for part in pool.imap(_one, jobs) for r in part]
    PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(PATH, kind=[r[0] for r in rows], person=[r[1] for r in rows], session=[r[2] for r in rows],
                        x=np.stack([r[3] for r in rows])[:, :, :clips.SEEN].astype(np.float16),
                        zones=np.stack([r[4] for r in rows]))
    print(f"Saved {len(rows)} clips from {len(jobs)} sessions to {PATH}")


if __name__ == "__main__":
    main(sys.argv[1:])
