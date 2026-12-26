"""Looks at the mouth itself: does this look like nail biting? Uses a small image model made by the Colab notebook."""
import hashlib

import cv2
import numpy as np

from .detector import MODELS

PATH = MODELS / "nail_photo.onnx"
W, H = 128, 64
WIDTH = 1.7   # width of the crop in eye distances; matches the photos the model learned from


def mouth_crop(frame, face):
    """Grey 128 x 64 picture of the mouth area."""
    w = WIDTH * face.unit
    x, y = face.pixel(face.mouth)[0]
    m = np.array([[W / w, 0, W / 2 - x * W / w], [0, W / w, H / 2 - y * W / w]])
    if w > 2 * W:  # shrink smoothly when the face is large
        frame = cv2.blur(frame, (int(w / W),) * 2)
    return cv2.cvtColor(cv2.warpAffine(frame, m, (W, H), flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)


def as_input(crop):
    """Same preparation as in the notebook: brightness and contrast evened out."""
    v = crop.astype(np.float32)
    return ((v - v.mean()) / (v.std() + 8))[None, None]


class NailPhoto:
    def __init__(self, path=PATH):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        # Scores from different models don't mix, so clips remember which one made them.
        self.id = int(hashlib.sha256(path.read_bytes()).hexdigest()[:6], 16)

    @classmethod
    def load(cls, path=PATH):
        try:
            return cls(path) if path.exists() else None
        except cv2.error:
            return None

    def score(self, frame, face):
        """0..1, how much the mouth area looks like nail biting."""
        self.net.setInput(as_input(mouth_crop(frame, face)))
        return float(1 / (1 + np.exp(-self.net.forward().ravel()[0])))
