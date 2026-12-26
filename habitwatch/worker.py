"""Camera thread: reads frames, finds the hands and face, reports what it sees."""
import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from . import clips
from .detector import Detector
from .net import HAIR, SURE, Net
from .objects import HeldObject
from .photo import NailPhoto
from .timer import HabitTimer
from .zones import BROW_R, HABITS, HEAD_C, HEAD_R, MOUTH_R, hand_zones

FPS = 12  # plenty for a habit that lasts seconds, and light on the CPU
RETRY = 3.0


class Worker(QThread):
    status = Signal(str, str)         # state, text
    progress = Signal(dict)           # habit -> 0..1
    alarm = Signal(str)               # habit
    calm = Signal()                   # no habit is alarming any more
    picture = Signal(QImage)
    recorded = Signal(int, int)       # clips saved, clips skipped

    def __init__(self, settings, source=0):
        super().__init__()
        self.settings, self.source = settings, source
        self.preview = True
        self.model = Net.load()
        self.hair = Net.load(HAIR)
        self.photo = NailPhoto.load()
        self.photo_id = self.photo.id if self.photo else 0
        self.last_alarm = None        # (habit, clip) of the latest warning
        self.quiet = False            # no warnings during a guided recording
        self.record = None            # (label, person, seconds) while the window asks for a recording
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    def set_paused(self, on):
        self.pause_event.set() if on else self.pause_event.clear()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if not isinstance(self.source, str):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        detector = objects = None
        try:
            self.status.emit("wait", "Starting…")
            detector, objects = Detector(), HeldObject()
            while not self.stop_event.is_set():
                if self.pause_event.is_set():
                    self.status.emit("paused", "Paused. The camera is off.")
                    while self.pause_event.is_set() and not self.stop_event.wait(0.2):
                        pass
                    continue
                cap = self._open()
                try:
                    if cap.isOpened():
                        self._watch(cap, detector, objects)
                finally:
                    cap.release()
                    if self.record:
                        self.record = None
                        self.recorded.emit(0, 0)
                self.calm.emit()
                self.progress.emit({})
                if not self.pause_event.is_set() and not self.stop_event.is_set():
                    self.status.emit("error", "Can't read the camera. Another app may be using it. Retrying…")
                    self.stop_event.wait(RETRY)
        except Exception as e:  # shown in the window instead of dying silently
            self.status.emit("error", f"Detection stopped: {e}")
        finally:
            self.calm.emit()  # never leave a warning on screen after detection ends
            for model in (detector, objects):
                if model:
                    model.close()

    def _watch(self, cap, detector, objects):
        timers = {h: HabitTimer() for h in HABITS}
        last, was_alarming, said, misses = 0.0, False, None, 0
        buffer, rec_start = deque(maxlen=60), None
        while not self.stop_event.is_set() and not self.pause_event.is_set():
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if misses > 10:
                    return
                self.stop_event.wait(0.05)
                continue
            misses = 0
            if isinstance(self.source, str):  # play test videos at normal speed
                self.stop_event.wait(1 / (cap.get(cv2.CAP_PROP_FPS) or 30))
            now = time.monotonic()
            if now - last < 1 / FPS - 0.01:
                continue
            last = now
            s = self.settings
            face, hands = detector.process(frame, now)
            zones = hand_zones(face, hands, s.size) if face else []
            touched = {z for z in zones if z}
            score = self.photo.score(frame, face) if self.photo and face and hands else None
            buffer.append((now, clips.encode(face, hands, detector.depths, detector.shapes, score),
                           clips.zone_bits(touched)))
            model = self.model if s.model else None
            clip = clips.cut(buffer, now) if face and hands else None
            by_model = bool(self.hair and s.hair_model)
            chance = self.hair.hair_chance(clip[0]) if by_model and clip else None
            if chance is not None:
                touched = self.hair.add_hair(touched, chance)
            p = model.predict(clip[0], self.photo_id) if model and clip else None
            spotted = model.spots(p, clip[0]) & set(s.habits) if p else set()
            if spotted:  # the model knows better which habit it is
                touched = {h for h in touched if h not in model.classes} | spotted

            if self.record:
                if rec_start is None:
                    rec_start, taken = now, []
                taken.append(buffer[-1])
                if now - rec_start >= self.record[2]:
                    self.recorded.emit(*self._save_recording(taken, rec_start))
                    self.record = rec_start = None
            if self.record or self.quiet:
                touched = set()

            held = None
            if s.objects:
                held = objects.update(frame, now, hands if spotted or "hair" in touched else
                                      [h for h, z in zip(hands, zones) if z in s.habits])
                if held:  # a finger can look like a small object, so a sure model wins
                    touched &= {h for h in touched if p and p.get(h, 0) >= SURE}
            for habit, t in timers.items():
                t.dwell = s.hair_dwell if habit == "hair" and by_model else s.dwell
                if habit not in s.habits:
                    t.reset()
                elif t.update(now, habit in touched, lambda: p is None or model.allows(habit, p)):
                    self.last_alarm = (habit, clips.cut(buffer, now))
                    self.alarm.emit(habit)
            alarming = any(t.alarming for t in timers.values())
            if was_alarming and not alarming:
                self.calm.emit()
            was_alarming = alarming
            self.progress.emit({h: t.progress for h, t in timers.items()})

            say = (("wait", "Recording") if self.record else
                   ("alarm", "Hand down") if alarming else
                   ("ok", f"Ignoring: {held} in hand") if held else
                   ("ok", "Watching") if face else ("wait", "No face in view"))
            if say != said:
                self.status.emit(*say)
                said = say
            if self.preview:
                self.picture.emit(self._draw(frame, face, hands, touched & set(s.habits), chance))

    def _save_recording(self, taken, start):
        label, person, seconds = self.record
        session, saved, skipped = clips.new_session(), 0, 0
        for n in range(int(seconds / clips.SECONDS)):
            clip = clips.cut(taken, start + (n + 1) * clips.SECONDS)
            if clip is not None and clips.usable(label, clip[0]):
                clips.save(label, person, session, n, clip, self.photo_id)
                saved += 1
            else:
                skipped += 1
        return saved, skipped

    def _draw(self, frame, face, hands, touched, chance=None):
        img = frame.copy()
        if face:
            size = self.settings.size
            shapes = [("nails", face.mouth, MOUTH_R), ("hair", HEAD_C, HEAD_R)]
            shapes += [("brows", c, BROW_R) for c in face.brows]
            th = np.linspace(0, 2 * np.pi, 60)
            for habit, c, r in shapes:
                if habit not in self.settings.habits:
                    continue
                pts = np.stack([c[0] + r[0] * size * np.cos(th), c[1] + r[1] * size * np.sin(th)], 1)
                if habit == "hair":
                    pts = pts[pts[:, 1] < face.mouth[1]]
                    pts = pts[np.argsort(np.arctan2(pts[:, 0], -pts[:, 1]))]
                color = (60, 60, 230) if habit in touched else (200, 200, 200)
                cv2.polylines(img, [face.pixel(pts).astype(np.int32)], habit != "hair", color, 2, cv2.LINE_AA)
        for h in hands:
            for i, (x, y) in enumerate(h.astype(int)):
                cv2.circle(img, (int(x), int(y)), 5 if i in (4, 8, 12, 16, 20) else 2, (90, 210, 120), -1, cv2.LINE_AA)
        img = cv2.flip(img, 1)
        if chance is not None and "hair" in self.settings.habits:
            for color, thick in (((0, 0, 0), 4), ((80, 80, 255) if "hair" in touched else (255, 255, 255), 1)):
                cv2.putText(img, f"Hair pulling {chance:.0%}", (12, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thick, cv2.LINE_AA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
