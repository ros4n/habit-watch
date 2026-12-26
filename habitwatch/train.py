"""Train a model on your own clips:  ./train.sh  (the Teach tab does the same)

./train.sh --hair rebuilds the hair model from the public recordings instead.
"""
import sys
from collections import Counter

import numpy as np
import torch
from torch import nn

from . import clips, net, photo, public

MIN_CLIPS = 20
STEPS = 700  # fixed number of updates, so small collections get enough training too
MEMBERS = 3  # networks that vote
HABITS = ("nails", "hair", "brows")


class Model(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.c1 = nn.Conv1d(clips.SIZE + 10, 32, 5, padding=2)
        self.c2 = nn.Conv1d(32, 32, 5, padding=2)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(64, classes)

    def forward(self, x):  # (batch, FRAMES, SIZE)
        x = torch.cat([x, *clips.tip_distances(x)], 2)
        h = torch.relu(self.c1(x.transpose(1, 2) / 2))
        h = torch.relu(self.c2(self.drop(h)))
        return self.out(self.drop(torch.cat([h.amax(2), h.mean(2)], 1)))


FLAGS = [0, clips.HAND, clips.SEEN, clips.PHOTO]
SIDEWAYS = [i * clips.HAND + 1 + 2 * k for i in (0, 1) for k in range(21)] + [clips.MOUTH_AT]


def vary(x):
    """Small changes, so the model learns the movement and not the exact recording."""
    n = len(x)
    there = x != 0                                                    # leave missing hands missing
    there[:, :, FLAGS] = False
    flip = torch.ones(n, 1, clips.SIZE)                               # left hand <-> right hand
    flip[torch.rand(n) < 0.5] = flip[0].index_fill(1, torch.tensor(SIDEWAYS), -1.0)
    x = x * flip
    x = torch.where(there, x * (1 + 0.06 * torch.randn(n, 1, 1)) + 0.02 * torch.randn_like(x), x)
    for part in (list(range(clips.SEEN, clips.PHOTO)), list(range(clips.PHOTO, clips.SIZE)), clips.DEPTH):
        gone = torch.zeros(clips.SIZE, dtype=torch.bool)              # don't lean on any one of these too much
        gone[part] = True
        x = torch.where((torch.rand(n, 1, 1) < 0.25) & gone, 0.0, x)
    middle = (clips.FRAMES - 1) / 2                                   # a little earlier, later, slower or faster
    at = (torch.arange(clips.FRAMES) - middle) * (0.8 + 0.4 * torch.rand(n, 1)) + middle + 6 * torch.rand(n, 1) - 3
    at = at.round().long().clamp(0, clips.FRAMES - 1)
    return x[torch.arange(n)[:, None], at]


def fit_one(x, y, n_classes, extra=None, steps=None, odds=None, older=None):
    """extra: (x, y, odds) of public clips that are mixed in, one for each of your own. odds: how often to use each clip.
    older: replaces the first part of some clips, see just_begun."""
    model, steps = Model(n_classes), steps or STEPS
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    even = lambda y: 1 / torch.bincount(y).float()[y]  # every class equally often
    mine, size = (even(y), 32) if odds is None else (odds, 96)
    if extra:
        public_odds = extra[2]
        start, x, y = len(y), torch.cat([x, extra[0]]), torch.cat([y, extra[1]])
    for _ in range(steps):
        batch = torch.multinomial(mine, size, replacement=True)
        if extra:
            batch = torch.cat([batch, start + torch.multinomial(public_odds, 32, replacement=True)])
        opt.zero_grad()
        loss_fn(model(vary(older(x[batch], batch) if older else x[batch])), y[batch]).backward()
        opt.step()
        plan.step()
    return model.eval()


def export(models, classes):
    return net.Net([{k: v.detach().numpy() for k, v in m.state_dict().items()} for m in models], classes)


def fit(x, y, classes, extra=None, steps=None, odds=None, older=None):
    return export([fit_one(x, y, len(classes), extra, steps, odds, older) for _ in range(MEMBERS)], classes)


def public_clips(classes, without=()):
    """The public hair recordings as (x, y, odds), or None when they can't help. without: people to leave out."""
    data = [d for d in public.load() if d[1] not in without] if "hair" in classes else []
    if not data:
        return None
    x = torch.tensor(net.plain(np.stack([d[3] for d in data])))
    # Webcam photos and point recordings count equally, and so do the kinds of clips in each.
    group = [(d[2].startswith("public-photo"), clips.LABELS[d[0]][1], d[0]) for d in data]
    n, kinds = Counter(group), Counter(g[:2] for g in set(group))
    odds = torch.tensor([1 / (n[g] * kinds[g[:2]]) for g in group])
    return x, torch.tensor([classes.index(g[1]) for g in group]), odds


def just_begun(x, pulling, sessions):
    """Teaches the model to answer quickly: in most clips the older part shows something else from the same recording,
    as if the pulling had only just begun (or just ended)."""
    pull, calm, rng = {}, {}, np.random.default_rng(0)
    for i, s in enumerate(sessions):
        (pull if pulling[i] else calm).setdefault(s, []).append(i)
    any_calm = [i for v in calm.values() for i in v]

    def older(clip, batch):
        for q, i in enumerate(batch.tolist()):
            if rng.random() < 0.6:
                ended = not pulling[i] and rng.random() < 0.35
                pool = (pull.get(sessions[i]) if ended else None) or calm.get(sessions[i]) or any_calm
                k = int(rng.integers(4, 19))
                clip[q, :k] = x[pool[rng.integers(len(pool))], -k:]
        return clip
    return older


def hair_model(without=()):
    """The public hair model, or None without the data. without: people to leave out, for testing."""
    classes = ["hair", clips.HARMLESS]
    data = public_clips(classes, without)
    if data is None:
        return None
    x, y, odds = data
    sessions = [d[2] for d in public.load() if d[1] not in without]
    model = fit(x, y, classes, steps=1600, odds=odds, older=just_begun(x, (y == 0).tolist(), sessions))
    model.plain = True
    return model


def train_hair():
    model = hair_model()
    if model is None:
        print(f"{public.PATH} is missing. See README.md.")
        return 1
    model.save(net.HAIR)
    print(f"Saved {net.HAIR}, trained on {len(public.load())} public clips.")
    return 0


def split(data, target, classes):
    """Test groups that keep whole people together, or whole recordings if there are too few people.

    Returns (unit name, list of masks), or None when a class was recorded only once.
    """
    for unit, col in (("people", 1), ("recordings", 2)):
        groups = np.array([d[col] for d in data])
        per_class = [sorted({g for g, t in zip(groups, target) if t == c}) for c in classes]
        k = min(5, *map(len, per_class))
        if k < 2:
            continue
        rng, fold = np.random.default_rng(0), {}
        for names in sorted(per_class, key=len):  # spread each class over all test groups
            names = [g for g in names if g not in fold]
            rng.shuffle(names)
            for g in names:
                sizes = [sum(f == i for f in fold.values()) for i in range(k)]
                mine = [sum(fold.get(o) == i for o in names) for i in range(k)]
                fold[g] = min(range(k), key=lambda i: (mine[i], sizes[i]))
        masks = [np.array([fold[g] == i for g in groups]) for i in range(k)]
        y = np.array(target)
        if all(set(y[~m]) == set(classes) for m in masks):
            return unit, [m for m in masks if m.any()]
    return None


def rules_fire(habit, zones):
    return ((zones & clips.zone_bits({habit})) != 0).mean() >= 0.75


def judge(data, target, guess, habits, hair_model=None):
    """Decide per habit what the model may do. Returns (vetoes, raises, table rows).

    guess: the model's answer for each clip, from a round in which it had not seen that clip.
    """
    y = np.array(target)
    harmless = y == clips.HARMLESS
    vetoes, raises, rows, fired = set(), set(), [], {}
    for h in habits:
        mine = y == h
        if h == "hair" and hair_model:  # what the app does without your own model
            rule = np.array([hair_model.sees_hair(d[3], rules_fire(h, d[4])) and not rules_fire("nails", d[4])
                             for d in data])
        else:
            rule = np.array([rules_fire(h, d[4]) for d in data])
        calm = np.array([p[clips.HARMLESS] >= 0.5 for p in guess])
        sure = np.array([p[h] >= net.SURE and clips.possible(h, d[3]).mean() >= 0.75 for p, d in zip(guess, data)])
        now = rule
        kept = rule & ~calm
        if rule[harmless].mean() - kept[harmless].mean() > rule[mine].mean() - kept[mine].mean():
            vetoes.add(h)
            now = kept
        more = now | sure
        found = more[mine].mean() - now[mine].mean()
        extra = more[harmless].mean() - now[harmless].mean()
        if found > 2 * extra and extra <= 0.03:
            raises.add(h)
            now = more
        fired[h] = rule, now
        rows.append((h, int(mine.sum()), rule[mine].mean(), now[mine].mean(),
                     rule[harmless].mean(), now[harmless].mean()))
    y_habit = [i for i, t in enumerate(target) if t in habits]
    total = [(np.mean([fired[target[i]][k][i] for i in y_habit]),
              np.any([fired[h][k] for h in habits], axis=0)[harmless].mean()) for k in (0, 1)]
    return vetoes, raises, rows, total


def main(hair=False):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if hair:
        return train_hair()
    pictures = photo.NailPhoto.load()
    photo_id = pictures.id if pictures else 0
    data = clips.load(photo_id)
    target = [clips.LABELS[d[0]][1] for d in data]
    have = {c: target.count(c) for c in (*HABITS, clips.HARMLESS)}
    print("Clips:", ", ".join(f"{k} {v}" for k, v in have.items()))
    classes = [c for c, n in have.items() if n >= MIN_CLIPS]
    if clips.HARMLESS not in classes or len(classes) < 2:
        print(f"Not enough yet. Record at least {MIN_CLIPS} clips of one habit and {MIN_CLIPS} harmless ones.")
        return 1
    for c, n in have.items():
        if 0 < n < MIN_CLIPS:
            print(f"Leaving out {c}: it needs at least {MIN_CLIPS} clips.")
    keep = [i for i, t in enumerate(target) if t in classes]
    data, target = [data[i] for i in keep], [target[i] for i in keep]
    x = torch.tensor(np.stack([d[3] for d in data]))
    y = torch.tensor([classes.index(t) for t in target])

    parts = split(data, target, classes)
    if parts is None:
        print("Record each action in at least two separate recordings, so there is something to test on.")
        return 1
    unit, masks = parts
    guess, extra = [None] * len(data), public_clips(classes)
    if extra:
        print(f"Adding {len(extra[1])} public hair-pulling clips to the training, not to the test.")
    for n, test in enumerate(masks, 1):
        print(f"Testing {n} of {len(masks)}", flush=True)
        m = fit(x[torch.tensor(~test)], y[torch.tensor(~test)], classes, extra)
        for i in np.flatnonzero(test):
            guess[i] = m.predict(data[i][3])

    habits = [c for c in classes if c != clips.HARMLESS]
    vetoes, raises, rows, (old, new) = judge(data, target, guess, habits, net.Net.load(net.HAIR))
    print(f"\nTested on {unit} the model had not seen ({have[clips.HARMLESS]} harmless clips):")
    print(f"{'':10}{'clips':>6}{'caught: now':>15}{'+ model':>9}{'false: now':>14}{'+ model':>9}  model may")
    for h, n, a, b, c, d in rows:
        may = " and ".join([w for w, s in (("cancel", vetoes), ("warn", raises)) if h in s]) or "do nothing"
        print(f"{h:10}{n:>6}{a:>15.0%}{b:>9.0%}{c:>14.0%}{d:>9.0%}  {may}")
    for label in sorted({d[0] for d, t in zip(data, target) if t == clips.HARMLESS}):
        mine = [p[clips.HARMLESS] >= 0.5 for p, d in zip(guess, data) if d[0] == label]
        print(f"  {clips.LABELS[label][0]}: {np.mean(mine):.0%} of {len(mine)} recognised as harmless")
    if len({d[1] for d in data}) == 1:
        print("Only one person recorded, so this says nothing about how it works for others.")

    final = fit(x, y, classes, extra)
    final.photo_id = photo_id
    final.vetoes, final.raises = vetoes, raises
    final.save(net.PATH)
    print(f"\nSaved {net.PATH}")
    print(f"Summary: habits caught {old[0]:.0%} → {new[0]:.0%}, false warnings {old[1]:.0%} → {new[1]:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main(hair="--hair" in sys.argv))
