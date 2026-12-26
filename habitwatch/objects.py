"""Notices a cup, food or phone in the hand that is near the face."""
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .detector import MODELS

# Finger-shaped things (donut, banana, hot dog, toothbrush...) are left out: a bare hand gets mistaken for them.
HELD = ["cup", "bottle", "wine glass", "bowl", "fork", "spoon", "sandwich", "pizza", "apple", "cell phone"]
EVERY = 0.3   # seconds between looks; this model is only used while a hand is near the face
KEEP = 1.5    # stay quiet this long after the last sighting


class HeldObject:
    def __init__(self):
        self.model = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "objects.tflite")),
            category_allowlist=HELD, score_threshold=0.35, max_results=8))
        self.name, self._looked, self._seen = None, -1e9, -1e9

    def look(self, frame, hands):
        """Name of an object held by one of these hands in this frame, or None."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for d in self.model.detect(image).detections:
            b = d.bounding_box
            for h in hands:
                inside = ((h[:, 0] > b.origin_x) & (h[:, 0] < b.origin_x + b.width)
                          & (h[:, 1] > b.origin_y) & (h[:, 1] < b.origin_y + b.height))
                if inside.sum() >= 4:
                    return d.categories[0].category_name
        return None

    def update(self, frame, now, hands):
        """hands: the ones currently in a habit zone. Returns the object's name or None."""
        if hands and now - self._looked >= EVERY:
            self._looked = now
            name = self.look(frame, hands)
            if name:
                self.name, self._seen = name, now
        return self.name if now - self._seen <= KEEP else None

    def close(self):
        self.model.close()
