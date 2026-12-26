"""Decide which habit zone a hand is in, from face and hand landmarks.

Everything is measured in a face-aligned frame: origin between the eyes, x along
the eyes, y towards the chin, in units of eye distance. That keeps the zones in
place when the person leans in, leans back or tilts their head.
"""
from dataclasses import dataclass

import cv2
import numpy as np

HABITS = {
    "nails": "Nail biting",
    "hair": "Hair pulling",
    "brows": "Brow / lash pulling",
    "face": "Touching / picking face",
}

# MediaPipe face mesh indices
EYE_OUT_A, EYE_IN_A, EYE_OUT_B, EYE_IN_B = 33, 133, 263, 362
BROW_A, BROW_B, TOP, CHIN = 105, 334, 10, 152
MOUTH = (61, 291, 13, 14)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

WRIST, MIDDLE_KNUCKLE = 0, 9
TIPS = (4, 8, 12, 16, 20)
PINCH_TIPS = (4, 8, 12)  # thumb, index and middle do the pulling
MAX_PALM = 1.9  # a palm larger than this (in eye distances) is far in front of the face


@dataclass
class Face:
    origin: np.ndarray
    ex: np.ndarray
    ey: np.ndarray
    unit: float
    mouth: np.ndarray
    brows: list
    oval: np.ndarray

    @classmethod
    def from_points(cls, p):
        """p: (478, 2) array of pixel coordinates."""
        a, b = p[EYE_OUT_A], p[EYE_OUT_B]
        eye = float(np.linalg.norm(b - a))
        height = float(np.linalg.norm(p[CHIN] - p[TOP]))
        unit = max(eye, 0.5 * height, 1e-3)  # eye distance shrinks when the head turns
        ex = (b - a) / max(eye, 1e-3)
        ey = np.array([-ex[1], ex[0]])
        if np.dot(ey, p[CHIN] - p[TOP]) < 0:
            ey = -ey
        f = cls((a + b) / 2, ex, ey, unit, None, None, None)
        f.mouth = f.local(p[list(MOUTH)]).mean(axis=0)
        f.brows = [f.local(p[[EYE_OUT_A, EYE_IN_A, BROW_A, BROW_A]]).mean(axis=0),
                   f.local(p[[EYE_OUT_B, EYE_IN_B, BROW_B, BROW_B]]).mean(axis=0)]
        f.oval = f.local(p[list(OVAL)]).astype(np.float32)
        return f

    def local(self, pts):
        d = np.atleast_2d(pts) - self.origin
        return np.stack([d @ self.ex, d @ self.ey], axis=1) / self.unit

    def pixel(self, pts):
        pts = np.atleast_2d(pts)
        return self.origin + self.unit * (pts[:, :1] * self.ex + pts[:, 1:] * self.ey)


def _in_ellipse(q, center, rx, ry):
    return ((q[0] - center[0]) / rx) ** 2 + ((q[1] - center[1]) / ry) ** 2 <= 1


# Ellipse sizes in eye distances
MOUTH_R = (0.45, 0.32)
BROW_R = (0.32, 0.26)
HEAD_C, HEAD_R = (0.0, -0.35), (1.25, 1.65)  # reaches above the crown, where a pulling hand sits


def zone_of_point(face, q, size=1.0):
    """Zone containing one fingertip, given in face coordinates, or None."""
    if _in_ellipse(q, face.mouth, MOUTH_R[0] * size, MOUTH_R[1] * size):
        return "nails"
    if any(_in_ellipse(q, c, BROW_R[0] * size, BROW_R[1] * size) for c in face.brows):
        return "brows"
    if cv2.pointPolygonTest(face.oval, (float(q[0]), float(q[1])), False) >= 0:
        return "face"
    if q[1] < face.mouth[1] and _in_ellipse(q, HEAD_C, HEAD_R[0] * size, HEAD_R[1] * size):
        return "hair"
    return None


def hand_zones(face, hands, size=1.0):
    """The habit zone each hand is in, or None. hands: list of (21, 2) pixel arrays."""
    out = []
    for h in hands:
        if np.linalg.norm(h[MIDDLE_KNUCKLE] - h[WRIST]) > MAX_PALM * face.unit:
            out.append(None)
            continue
        local = face.local(h)
        zones = {i: zone_of_point(face, local[i], size) for i in TIPS}
        if "nails" in zones.values():  # one hand counts once, and the mouth wins
            out.append("nails")
            continue
        pinch = [zones[i] for i in PINCH_TIPS]
        # pulling hair takes two fingers
        out.append(next((z for z, needed in (("brows", 1), ("hair", 2), ("face", 1))
                         if pinch.count(z) >= needed), None))
    return out


def zones_touched(face, hands, size=1.0):
    return {z for z in hand_zones(face, hands, size) if z}
