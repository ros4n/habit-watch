"""MediaPipe wrapper: one BGR frame in, one face and up to two hands out."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .clips import SHAPES
from .zones import Face

MODELS = Path(__file__).resolve().parent.parent / "models"
FACE_HOLD = 1.0  # keep the last face this long when a hand hides it


class Detector:
    def __init__(self):
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "hand.task")),
            running_mode=mode, num_hands=2,
            min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "face.task")),
            running_mode=mode, num_faces=1, output_face_blendshapes=True))
        self.depths = []   # how far each hand point is in front of or behind its wrist, in pixels
        self.shapes = None  # mouth, eye and brow movement, or None while a hand hides the face
        self._ms = -1
        self._face = None
        self._face_t = 0.0

    def process(self, frame, now):
        h, w = frame.shape[:2]
        self._ms = max(self._ms + 1, int(now * 1000))  # must always increase
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        px = lambda marks: np.array([(m.x * w, m.y * h) for m in marks])
        found = self.hands.detect_for_video(image, self._ms).hand_landmarks
        hands = [px(m) for m in found]
        self.depths = [np.array([p.z * w for p in m]) for m in found]
        seen = self.face.detect_for_video(image, self._ms)
        faces, self.shapes = seen.face_landmarks, None
        if seen.face_blendshapes:
            score = {c.category_name: c.score for c in seen.face_blendshapes[0]}
            self.shapes = np.array([np.mean([score.get(n, 0.0) for n in names]) for names in SHAPES])
        if faces:
            self._face, self._face_t = Face.from_points(px(faces[0])), now
        elif not hands or now - self._face_t > FACE_HOLD:
            self._face = None
        return self._face, hands

    def close(self):
        self.hands.close()
        self.face.close()
