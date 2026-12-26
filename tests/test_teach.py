"""Recording, training and the trained model, on made-up movements."""
import numpy as np
import pytest

from habitwatch import clips, net
from habitwatch.timer import HabitTimer
from test_logic import hand_at, make_face


def fake_clip(kind, rng):
    """nails: hand stays at the mouth and jitters. drinking: comes up, tips, goes down."""
    face = make_face(scale=rng.uniform(60, 140))
    out = []
    for i in range(clips.FRAMES):
        if kind == "nails":
            xy = (rng.normal(0, .06), .8 + rng.normal(0, .04))
        else:
            xy = (rng.normal(.1, .06), .8 + .25 * abs(i - 12) / 12 + rng.normal(0, .04))
        out.append(clips.encode(face, [hand_at(face, xy, palm=.9 if kind == "nails" else 1.2)]))
    return np.stack(out), np.full(clips.FRAMES, clips.zone_bits({"nails"}), np.uint8)


def test_features_ignore_distance_and_tilt():
    a, b = make_face(60, 0.3, (200, 200)), make_face(150, -0.2)
    np.testing.assert_allclose(clips.encode(a, [hand_at(a, (0, .8))]),
                               clips.encode(b, [hand_at(b, (0, .8))]), atol=1e-4)


def test_cut_needs_two_full_seconds():
    v = np.zeros(clips.SIZE, np.float32)
    assert clips.cut([(i / 10, v, 0) for i in range(10)], 0.9) is None
    x, z = clips.cut([(i / 10, v + i, i) for i in range(31)], 3.0)
    assert x.shape == (clips.FRAMES, clips.SIZE) and z[-1] == 30 and z[0] in (10, 11)


def test_model_can_hold_back_a_warning_until_it_agrees():
    t, says = HabitTimer(dwell=1.0), [False]
    fired = [i for i in range(40) if (says.__setitem__(0, i >= 25), t.update(i / 10, True, lambda: says[0]))[1]]
    assert fired == [25]


def test_train_end_to_end(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from habitwatch import train
    monkeypatch.setattr(clips, "FOLDER", tmp_path / "clips")
    monkeypatch.setattr(net, "PATH", tmp_path / "model.npz")
    assert train.main() == 1  # nothing recorded yet
    rng = np.random.default_rng(0)
    for person in ("Asha K", "b__c"):
        for label in ("nails", "drinking"):
            for n in range(15):
                clips.save(label, person, "20260101-000000", n, fake_clip(label, rng))
    assert {d[1] for d in clips.load()} == {"asha-k", "b-c"}
    assert train.main() == 0
    assert "people the model had not seen" in capsys.readouterr().out
    m = net.Net.load(tmp_path / "model.npz")
    right = [m.agrees("nails", fake_clip(k, rng)[0]) == (k == "nails") for k in ("nails", "drinking") * 40]
    assert np.mean(right) > .9
    assert m.agrees("hair", fake_clip("drinking", rng)[0])  # never trained on hair, so no veto
    assert m.vetoes == {"nails"}  # every made-up drink sets off the rules, so cancelling must help


def test_one_person_split_keeps_recordings_whole_and_covers_every_class():
    pytest.importorskip("torch")
    from habitwatch import train
    data, target = [], []
    for c, sessions in (("nails", 3), ("hair", 3), ("harmless", 8)):
        for s in range(sessions):
            for _ in range(10):
                data.append((c, "me", f"me__{c}{s}", None, None))
                target.append(c)
    unit, masks = train.split(data, target, ["nails", "hair", "harmless"])
    assert unit == "recordings" and len(masks) == 3
    assert (np.sum(masks, axis=0) == 1).all()
    for m in masks:
        assert {t for t, held in zip(target, m) if held} == {"nails", "hair", "harmless"}
        assert not {d[2] for d, held in zip(data, m) if held} & {d[2] for d, held in zip(data, m) if not held}
    once = [i for i, d in enumerate(data) if d[2] not in ("me__hair1", "me__hair2")]
    assert train.split([data[i] for i in once], [target[i] for i in once], ["nails", "hair", "harmless"]) is None


def judged(caught_by_rules, sure, false_by_rules, model_calm):
    from habitwatch import train
    near = clips.encode(make_face(), [hand_at(make_face(), (0, .8))])
    x = np.tile(near, (clips.FRAMES, 1))
    bits = lambda on: np.full(clips.FRAMES, clips.zone_bits({"nails"}) if on else 0, np.uint8)
    data = [("nails", "me", "a", x, bits(caught_by_rules))] * 40 + [("chin", "me", "b", x, bits(false_by_rules))] * 40
    guess = ([{"nails": .9 if sure else .6, "harmless": .1 if sure else .4}] * 40
             + [{"nails": .1, "harmless": .9} if model_calm else {"nails": .9, "harmless": .1}] * 40)
    return train.judge(data, ["nails"] * 40 + ["harmless"] * 40, guess, ["nails"])


def test_model_is_only_trusted_where_it_helped():
    pytest.importorskip("torch")
    vetoes, raises, _, (old, new) = judged(False, True, False, True)
    assert raises == {"nails"} and old == (0, 0) and new == (1, 0)      # finds what the rules miss
    vetoes, raises, _, _ = judged(False, True, False, False)
    assert not raises                                                    # would warn about everything
    vetoes, raises, _, (old, new) = judged(True, True, True, True)
    assert vetoes == {"nails"} and old == (1, 1) and new == (1, 0)      # cancels false warnings


def test_model_warns_alone_only_with_a_hand_at_the_head():
    m = net.Net([], ["nails", "harmless"], raises=["nails"])
    f, sure = make_face(), {"nails": .95, "harmless": .05}
    at, away = (np.tile(clips.encode(f, [hand_at(f, xy)]), (clips.FRAMES, 1)) for xy in ((0, .8), (0, 3)))
    assert m.spots(sure, at) == {"nails"} and m.spots(sure, away) == set()
    assert m.spots({"nails": .6, "harmless": .4}, at) == set()


def test_photo_scores_from_another_photo_model_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "FOLDER", tmp_path)
    f = make_face()
    x = np.tile(clips.encode(f, [hand_at(f, (0, .8))], photo=.7), (clips.FRAMES, 1))
    clips.save("nails", "me", "s", 0, (x, np.zeros(clips.FRAMES, np.uint8)), photo_id=5)
    assert clips.load(5)[0][3][0, clips.PHOTO:].tolist() == [1, pytest.approx(.7)]
    assert not clips.load(6)[0][3][:, clips.PHOTO:].any()
    assert (clips.load(6)[0][3][:, :clips.PHOTO] == x[:, :clips.PHOTO]).all()


def test_public_recordings_land_in_the_same_place_as_the_camera(tmp_path):
    """A pretend recording, stretched like the real files, must give the features the app would make."""
    import zipfile
    from habitwatch import public
    f, tip = make_face(100, .2, (300, 200)), (-.9, -.6)
    hand, q = hand_at(f, tip), lambda p: np.asarray(p) / 400 * [1, 16 / 9]
    pose = {3: f.pixel((.5, 0))[0], 6: f.pixel((-.5, 0))[0], 9: f.pixel(f.mouth)[0], 10: f.pixel(f.mouth)[0]}
    row = {"timestamp_ms": 0, "lh_present": 0, "rh_present": 1}
    for k, p in pose.items():
        row[f"pose_{k}_x"], row[f"pose_{k}_y"] = q(p)
    for k in range(21):
        for side in ("lh", "rh"):
            (row[f"{side}_{k}_x"], row[f"{side}_{k}_y"]), row[f"{side}_{k}_z"] = q(hand[k]), 0
    lines = [",".join(row)] + [",".join(str(v if c != "timestamp_ms" else i * 66) for c, v in row.items()) for i in range(60)]
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("d/P01_S01_features.csv", "\n".join(lines))
        z.writestr("d/P01_S01_annotations.csv", "start_time,end_time,label\n00:01,00:03,hair_pulling\n")
    path, name, notes, who, _ = next(public.sessions([tmp_path / "a.zip"]))
    x, zone, spans = public.read(zipfile.ZipFile(path), name, notes)
    assert who == "P01" and spans == [(1, 3, "hair")] and zone.all()
    np.testing.assert_allclose(x[5], clips.encode(f, [hand]), atol=.02)


def test_hair_model_needs_less_proof_in_the_hair_zone(monkeypatch):
    m, f = net.Net([], ["hair", "harmless"], plain=True), make_face()
    x = np.tile(clips.encode(f, [hand_at(f, (-1, -.6))]), (clips.FRAMES, 1))
    for p, zone, alone in ((.9, True, True), (.6, True, False), (.1, False, False)):
        monkeypatch.setattr(m, "predict", lambda x: {"hair": p, "harmless": 1 - p})
        assert m.sees_hair(x, True) == zone and m.sees_hair(x) == alone
        assert m.add_hair({"hair"}, p) == ({"hair"} if zone else set())
        assert m.add_hair(set(), p) == ({"hair"} if alone else set())
        assert m.add_hair({"nails", "hair"}, p) == {"nails"}


def test_hair_model_ignores_everything_the_public_data_lacks():
    m = net.Net.load(net.HAIR)
    if m is None:
        pytest.skip("hair model not built")
    f = make_face()
    a = np.tile(clips.encode(f, [hand_at(f, (-1, -.6))]), (clips.FRAMES, 1))
    b = np.tile(clips.encode(f, [hand_at(f, (-1, -.6))], [np.ones(21) * 40], np.ones(10), .9), (clips.FRAMES, 1))
    assert m.predict(a) == m.predict(b)
    assert not m.sees_hair(np.zeros((clips.FRAMES, clips.SIZE), np.float32))  # no hand, no warning


def test_numpy_model_matches_pytorch():
    torch = pytest.importorskip("torch")
    from habitwatch import train
    models = [train.Model(3).eval() for _ in range(2)]
    x = np.random.default_rng(1).normal(size=(clips.FRAMES, clips.SIZE)).astype(np.float32)
    want = np.mean([torch.softmax(m(torch.tensor(x[None])), 1)[0].detach().numpy() for m in models], axis=0)
    got = train.export(models, ["nails", "hair", "harmless"]).predict(x)
    np.testing.assert_allclose(list(got.values()), want, atol=1e-5)
