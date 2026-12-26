"""The warning itself: a red frame with a message on every screen, and a tone."""
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget


class Overlay(QWidget):
    """Clicks and typing go straight through it, so it can never lock anyone out."""

    def __init__(self, screen):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus
                         | Qt.X11BypassWindowManagerHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(screen.geometry())
        self.text = self.hint = ""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(214, 48, 49), 28))
        p.drawRect(self.rect())
        box = QRect(0, 0, min(720, self.width() - 80), 130)
        box.moveCenter(self.rect().center())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(28, 28, 30, 235))
        p.drawRoundedRect(box, 16, 16)
        p.setPen(QColor("white"))
        p.setFont(QFont(self.font().family(), 26, QFont.DemiBold))
        if not self.hint:
            p.drawText(box, Qt.AlignCenter, self.text)
            return
        p.drawText(box.adjusted(0, 14, 0, -50), Qt.AlignCenter, self.text)
        p.setFont(QFont(self.font().family(), 15))
        p.setPen(QColor(210, 210, 214))
        p.drawText(box.adjusted(0, 72, 0, -14), Qt.AlignCenter, self.hint)


class Alerts:
    def __init__(self):
        self.overlays = []
        self.tone = Path(tempfile.mkdtemp(prefix="habit-watch-")) / "tone.wav"
        self._make_tone()
        self._player = None

    def _make_tone(self):
        rate, out = 44100, bytearray()
        for freq, secs in ((660, 0.16), (0, 0.05), (880, 0.24)):
            n = int(rate * secs)
            for i in range(n):
                fade = min(1, i / 400, (n - i) / 2000)
                out += struct.pack("<h", int(11000 * fade * math.sin(2 * math.pi * freq * i / rate)))
        with wave.open(str(self.tone), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(bytes(out))

    def play(self):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(self.tone), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        if self._player and self._player.poll() is None:
            return
        cmd = next((c for c in ("pw-play", "paplay", "aplay", "afplay") if shutil.which(c)), None)
        if cmd:
            self._player = subprocess.Popen([cmd, str(self.tone)], stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)

    def show(self, text, hint=""):
        self.hide()
        for screen in QGuiApplication.screens():
            o = Overlay(screen)
            o.text, o.hint = text, hint
            o.show()
            self.overlays.append(o)

    def hide(self):
        for o in self.overlays:
            o.close()
            o.deleteLater()
        self.overlays = []

    def close(self):
        self.hide()
        shutil.rmtree(self.tone.parent, ignore_errors=True)
