import numpy as np
import pytest

from habitwatch import zones as Z
from habitwatch.timer import HabitTimer


def make_face(scale=100.0, angle=0.0, center=(320, 240)):
    """Synthetic face with typical proportions, in eye distances."""
    p = np.zeros((478, 2))
    for i, th in zip(Z.OVAL, np.linspace(0, 2 * np.pi, len(Z.OVAL), endpoint=False)):
        p[i] = (0.75 * np.sin(th), 0.32 - 0.97 * np.cos(th))
    p[Z.EYE_OUT_A], p[Z.EYE_IN_A] = (-0.5, 0), (-0.18, 0)
    p[Z.EYE_OUT_B], p[Z.EYE_IN_B] = (0.5, 0), (0.18, 0)
    p[Z.BROW_A], p[Z.BROW_B] = (-0.35, -0.25), (0.35, -0.25)
    for i, q in zip(Z.MOUTH, [(-0.28, 0.8), (0.28, 0.8), (0, 0.78), (0, 0.82)]):
        p[i] = q
    c, s = np.cos(angle), np.sin(angle)
    return Z.Face.from_points(p @ np.array([[c, s], [-s, c]]) * scale + np.array(center))


def hand_at(face, xy, palm=0.9):
    """All fingertips at xy, wrist well below."""
    q = np.tile(np.array(xy, float), (21, 1))
    q[Z.MIDDLE_KNUCKLE] = np.array(xy) + (0, 0.8)
    q[Z.WRIST] = np.array(xy) + (0, 0.8 + palm)
    return face.pixel(q)


@pytest.mark.parametrize("scale", [40, 100, 220])
@pytest.mark.parametrize("angle", [-0.5, 0, 0.5])
@pytest.mark.parametrize("xy,want", [
    ((0, 0.8), {"nails"}), ((0.3, 0.75), {"nails"}),
    ((0, -1.1), {"hair"}), ((0, -1.8), {"hair"}), ((0, -2.3), set()), ((-1.0, -0.3), {"hair"}),
    ((0.35, -0.15), {"brows"}), ((0.55, 0.45), {"face"}),
    ((0, 1.35), set()), ((2.0, 0.5), set()), ((0, 3.0), set()), ((1.0, 1.0), set()),
])
def test_zones_follow_the_face(scale, angle, xy, want):
    f = make_face(scale, angle)
    assert Z.zones_touched(f, [hand_at(f, xy)]) == want


def test_hand_close_to_camera_is_ignored():
    f = make_face()
    assert Z.zones_touched(f, [hand_at(f, (0, 0.8), palm=2.5)]) == set()


def test_two_hands_two_habits():
    f = make_face()
    assert Z.zones_touched(f, [hand_at(f, (0, 0.8)), hand_at(f, (0, -1.1))]) == {"nails", "hair"}


def run(timer, pattern, fps=10):
    return [i / fps for i, on in enumerate(pattern) if timer.update(i / fps, on)]


def test_quick_scratch_is_ignored():
    assert run(HabitTimer(dwell=1.5), [1] * 10 + [0] * 30) == []


def test_alarm_fires_once_per_episode():
    fired = run(HabitTimer(dwell=1.5), [1] * 60 + [0] * 20 + [1] * 30)
    assert len(fired) == 2 and fired[0] == pytest.approx(1.5, abs=0.11)


def test_flicker_does_not_restart_or_stop_it():
    assert len(run(HabitTimer(dwell=1.5), ([1] * 3 + [0]) * 15)) == 1


def test_long_gap_is_not_contact_time():
    t = HabitTimer(dwell=1.5)
    t.update(0, True)
    assert not t.update(600, True)


def test_one_raised_finger_near_the_head_is_not_hair_pulling():
    f = make_face()
    q = f.local(hand_at(f, (-1.8, 0.2)))
    q[8] = (-1.0, -0.3)
    assert Z.zones_touched(f, [f.pixel(q)]) == set()
