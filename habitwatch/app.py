"""Window, tray icon and wiring."""
import argparse
import os
import signal
import sys
from pathlib import Path

# On Wayland an app can't put a click-through warning above everything, so use XWayland.
if sys.platform == "linux" and os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu,
                               QProgressBar, QPushButton, QSlider, QSystemTrayIcon, QTabWidget, QVBoxLayout, QWidget)

from . import clips
from .alerts import Alerts
from .net import Net
from .store import Settings, Stats
from .worker import Worker
from .zones import HABITS

# Importing OpenCV points Qt at OpenCV's own plugins, which would stop the window from opening.
for _name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    if "cv2" in os.environ.get(_name, ""):
        del os.environ[_name]

COLORS = {"ok": "#2e9e5b", "wait": "#8a8a8e", "paused": "#8a8a8e", "alarm": "#d63031", "error": "#c77700"}
MESSAGES = {"nails": "Hand down: you're biting your nails", "hair": "Hand down: you're pulling your hair",
            "brows": "Hand down: leave your brows alone", "face": "Hand down: you're touching your face"}

COACH_SECONDS = 60
RECORD_SECONDS = 20
HOWTO = {"nails": "Hold a nail at your teeth. Change fingers and hands as you go.",
         "hair": "Hold and gently tug a strand, near the scalp and further along it. Change the spot and the hand.",
         "brows": "Pinch at a brow or lash. Change sides as you go.",
         "drinking": "Drink or eat something, slowly.",
         "chin": "Rest your chin, cheek or mouth on your hand, in different ways.",
         "scratch": "Scratch your face, fix your hair, touch your glasses.",
         "work": "Type, use the mouse and look around as usual."}

# Everything once per round. The rounds differ, so the model doesn't learn one single pose.
GUIDE = [(label, hint) for hint, labels in (
    ("Sit as usual.", ("nails", "chin", "hair", "drinking", "scratch", "work")),
    ("Use your other hand, and lean back a little.", ("nails", "chin", "hair", "drinking", "scratch", "work")),
    ("Switch hands and fingers often, and turn your head a little.", ("nails", "hair"))) for label in labels]
GET_READY = 8
FEW = 5  # a guided recording with fewer clips than this is repeated once


def clock(seconds):
    m = int(seconds) // 60
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def dot_icon(color):
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(6, 6, 52, 52)
    p.setBrush(QColor("white"))
    p.drawEllipse(22, 22, 20, 20)
    p.end()
    return QIcon(pm)


class Window(QWidget):
    def __init__(self, source=0):
        super().__init__()
        self.setWindowTitle("Habit Watch")
        self.settings, self.stats, self.alerts = Settings.load(), Stats(), Alerts()
        self.quitting = self.told_tray = False
        self.state_key = "wait"
        self._build()
        self._tray()
        self.repeat = QTimer(self, interval=4000)
        self.repeat.timeout.connect(self._beep)
        self.save_soon = QTimer(self, interval=400, singleShot=True)
        self.save_soon.timeout.connect(self.settings.save)

        self.streak, self.coach_left, self.countdown, self.last_habit = 0, 0, 0, None
        self.guide, self.guide_at, self.recording = None, 0, None
        self.trainer = QProcess(self)
        self.trainer.setProcessChannelMode(QProcess.MergedChannels)
        self.trainer.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        self.trainer.readyReadStandardOutput.connect(self.on_training)
        self.trainer.finished.connect(self.on_trained)
        self.trainer.errorOccurred.connect(lambda _: self.on_trained(1))
        self.training_text = ""
        self.second = QTimer(self, interval=1000)
        self.second.timeout.connect(self.on_second)
        self.second.start()

        self.worker = Worker(self.settings, source)
        self.worker.recorded.connect(self.on_recorded)
        self._model_label()
        self.worker.status.connect(self.on_status)
        self.worker.progress.connect(self.on_progress)
        self.worker.alarm.connect(self.on_alarm)
        self.worker.calm.connect(self.on_calm)
        self.worker.picture.connect(self.on_picture)
        self.refresh_stats()
        self.worker.start()

    # layout
    def _build(self):
        self.view = QLabel("Camera preview", alignment=Qt.AlignCenter)
        self.view.setFixedSize(640, 480)
        self.view.setStyleSheet("background:#1c1c1e; color:#aaa; border-radius:8px")
        self.state = QLabel(wordWrap=True)
        tabs = QTabWidget()
        for name, items in (("Watch", self._watch_tab()), ("Settings", self._settings_tab()),
                            ("Teach", self._teach_tab())):
            page = QWidget()
            col = QVBoxLayout(page)
            col.setSpacing(10)
            for item in items:
                if item is None:
                    col.addStretch()
                elif isinstance(item, QWidget):
                    col.addWidget(item)
                else:
                    col.addLayout(item)
            tabs.addTab(page, name)
        panel = QWidget()
        panel.setFixedWidth(330)
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self.state)
        side.addWidget(tabs)
        root = QHBoxLayout(self)
        root.addWidget(self.view)
        root.addWidget(panel)
        self._labels()

    def _check(self, text, name):
        box = QCheckBox(text, checked=getattr(self.settings, name))
        box.toggled.connect(lambda on: self.change(name, on))
        return box

    def _watch_tab(self):
        grid, self.bars, self.counts = QGridLayout(), {}, {}
        grid.addWidget(QLabel("Today"), 0, 2, Qt.AlignRight)
        for row, (key, name) in enumerate(HABITS.items(), 1):
            box = QCheckBox(name, checked=key in self.settings.habits)
            box.toggled.connect(lambda on, k=key: self.set_habit(k, on))
            bar = QProgressBar(maximum=100, textVisible=False)
            bar.setFixedSize(60, 8)
            self.bars[key], self.counts[key] = bar, QLabel("0")
            grid.addWidget(box, row, 0)
            grid.addWidget(bar, row, 1)
            grid.addWidget(self.counts[key], row, 2, Qt.AlignRight)
        self.wrong_button = QPushButton("That warning was wrong", enabled=False)
        self.wrong_button.clicked.connect(self.wrong_alert)
        self.right_button = QPushButton("That warning was right", enabled=False)
        self.right_button.clicked.connect(self.right_alert)
        self.coach_label = QLabel(wordWrap=True)
        self.streak_label, self.week = QLabel(wordWrap=True), QLabel(wordWrap=True)
        self.pause_button = QPushButton("Pause", checkable=True)
        self.pause_button.toggled.connect(self.set_paused)
        return [grid, self.right_button, self.wrong_button, self.coach_label, None, self.streak_label, self.week, self.pause_button]

    def _settings_tab(self):
        self.dwell_label, self.hair_label, self.size_label = QLabel(), QLabel(), QLabel()
        dwell = QSlider(Qt.Horizontal, minimum=5, maximum=50, value=round(self.settings.dwell * 10))
        size = QSlider(Qt.Horizontal, minimum=70, maximum=140, value=round(self.settings.size * 100))
        hair = QSlider(Qt.Horizontal, minimum=2, maximum=30, value=round(self.settings.hair_dwell * 10))
        hair.valueChanged.connect(lambda v: self.change("hair_dwell", v / 10))
        dwell.valueChanged.connect(lambda v: self.change("dwell", v / 10))
        size.valueChanged.connect(lambda v: self.change("size", v / 100))
        self.model_box = self._check("Use my trained model", "model")
        test = QPushButton("Test alert")
        test.clicked.connect(self.test_alert)
        return [self.dwell_label, dwell, self.hair_label, hair, self.size_label, size, self._check("Play a sound", "sound"),
                self._check("Show a warning on screen", "screen"),
                self._check("Ignore while holding a cup, food or phone", "objects"),
                self._check("Suggest something else to do", "coach"),
                self._check("Use the trained hair-pulling model", "hair_model"), self.model_box, None, test]

    def _teach_tab(self):
        intro = QLabel("Record examples to train your own model. Only hand and face points are saved, "
                       "never pictures.", wordWrap=True)
        self.person = QLineEdit(self.settings.person, maxLength=30)
        self.person.textChanged.connect(lambda t: self.change("person", t.strip() or "me"))
        self.label_box = QComboBox()
        for key in HOWTO:
            self.label_box.addItem(clips.LABELS[key][0], key)
        self.howto = QLabel(wordWrap=True)
        self.label_box.currentIndexChanged.connect(self._teach_labels)
        self.record_button = QPushButton(f"Record {RECORD_SECONDS} seconds")
        self.record_button.clicked.connect(self.start_recording)
        self.record_state, self.clip_counts = QLabel(wordWrap=True), QLabel(wordWrap=True)
        self.guide_button = QPushButton(f"Record everything, then train ({self._guide_minutes()} min)")
        self.guide_button.setStyleSheet("font-weight:600; padding:8px")
        self.guide_button.clicked.connect(self.toggle_guide)
        self.skip_button = QPushButton("Skip this one", visible=False)
        self.skip_button.clicked.connect(self.skip_step)
        self.train_button = QPushButton("Train now")
        self.train_button.clicked.connect(self.train)
        self.record_state.setStyleSheet("font-size:15px")
        self._teach_labels()
        self.single = QWidget()  # hidden during a guided recording, to make room for the instructions
        box = QVBoxLayout(self.single)
        box.setContentsMargins(0, 0, 0, 0)
        for w in (QLabel("Or record one thing"), self.label_box, self.howto, self.record_button, self.train_button):
            box.addWidget(w)
        return [intro, QLabel("Who is recording"), self.person, self.guide_button, self.record_state,
                self.skip_button, None, self.single, self.clip_counts]

    def _teach_labels(self):
        self.howto.setText(HOWTO[self.label_box.currentData()])
        n = clips.counts()
        self.clip_counts.setText("Clips so far\n" + "\n".join(
            f"{n[k]:>4}  {clips.LABELS[k][0]}" for k in n if n[k]) if any(n.values()) else "No clips yet.")

    def _labels(self):
        self.dwell_label.setText(f"Warn after {self.settings.dwell:.1f} seconds")
        self.hair_label.setText(f"Hair pulling: warn {self.settings.hair_dwell:.1f} seconds after the model is sure")
        self.size_label.setText(f"Zone size {self.settings.size:.0%}")

    def _tray(self):
        self.tray = QSystemTrayIcon(dot_icon(COLORS["wait"]), self)
        menu = QMenu()
        for text, slot in (("Open", self.open), ("That warning was wrong", self.wrong_alert), ("Pause / resume", self.pause_button.toggle), ("Quit", self.quit)):
            menu.addAction(QAction(text, self, triggered=slot))
        self.tray.setContextMenu(menu)
        self.tray_menu = menu
        self.tray.activated.connect(lambda why: self.open() if why == QSystemTrayIcon.Trigger else None)
        self.tray.show()

    # settings
    def change(self, name, value):
        setattr(self.settings, name, value)
        self._labels()
        self.save_soon.start()

    def set_habit(self, key, on):
        self.change("habits", [h for h in HABITS if (on if h == key else h in self.settings.habits)])

    def set_paused(self, on):
        self.pause_button.setText("Resume" if on else "Pause")
        if on and self.guide:
            self.stop_guide("Stopped because the camera was paused.")
        elif on and self.countdown:
            self.countdown = 0
            self.on_recorded(0, 0)
        self.worker.set_paused(on)

    # events from the camera thread
    def on_status(self, state, text):
        self.state_key = state
        self.state.setText(text)
        self.state.setStyleSheet(f"font-size:18px; font-weight:600; color:{COLORS[state]}")
        self.tray.setIcon(dot_icon(COLORS[state]))
        self.tray.setToolTip(f"Habit Watch: {text}")
        if state in ("paused", "error"):
            self.view.setPixmap(QPixmap())
            self.view.setText(text)

    def on_progress(self, values):
        for key, bar in self.bars.items():
            bar.setValue(round(100 * values.get(key, 0)))

    def on_picture(self, image):
        if not self.pause_button.isChecked():
            self.view.setPixmap(QPixmap.fromImage(image).scaled(
                self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def on_alarm(self, habit):
        self.last_habit = habit
        self.wrong_button.setEnabled(True)
        self.right_button.setEnabled(habit in clips.LABELS)
        self.stats.streak(self.streak)
        self.streak, self.coach_left = 0, 0
        self.stats.add(habit)
        self.refresh_stats()
        if self.settings.screen:
            self.alerts.show(MESSAGES[habit], "Make a loose fist and hold it instead" if self.settings.coach else "")
        self._beep()
        self.repeat.start()

    def on_calm(self):
        if self.repeat.isActive() and self.settings.coach:
            self.coach_left = COACH_SECONDS
        self.repeat.stop()
        self.alerts.hide()

    def wrong_alert(self):
        """Take the last warning back and keep its points as a harmless example."""
        if self.last_habit is None:
            return
        habit, self.last_habit = self.last_habit, None
        self.wrong_button.setEnabled(False)
        self.right_button.setEnabled(False)
        self.repeat.stop()
        self.alerts.hide()
        self.coach_left = 0
        self.stats.add(habit, -1)
        alarm = self.worker.last_alarm
        if alarm and alarm[1] is not None:
            clips.save("wrong_alert", self.settings.person, clips.new_session(), 0, alarm[1], self.worker.photo_id)
        self.coach_label.setText("Thanks. Taken off today's count and saved as an example.")
        self.refresh_stats()
        self._teach_labels()

    def right_alert(self):
        """Keep the last warning's points as a real example of the habit."""
        habit, self.last_habit = self.last_habit, None
        self.wrong_button.setEnabled(False)
        self.right_button.setEnabled(False)
        alarm = self.worker.last_alarm
        if habit in clips.LABELS and alarm and alarm[1] is not None:
            clips.save(habit, self.settings.person, clips.new_session(), 0, alarm[1], self.worker.photo_id)
            self.coach_label.setText("Thanks. Saved as a real example.")
            self._teach_labels()

    def on_second(self):
        if self.state_key == "ok":
            self.streak += 1
        if self.coach_left:
            self.coach_left -= 1
            self.coach_label.setText(f"Keep a loose fist for {self.coach_left} s, until the urge passes."
                                     if self.coach_left else "Well done.")
        if self.countdown:
            self.countdown -= 1
            if self.countdown:
                self.record_state.setText(f"{self._step_text()}\nStarts in {self.countdown}")
            else:
                self.recording = RECORD_SECONDS
                if self.guide:
                    self.alerts.play()
                label = self.guide[self.guide_at][0] if self.guide else self.label_box.currentData()
                self.worker.record = (label, self.settings.person, RECORD_SECONDS)
        if self.recording:
            self.record_state.setText(f"{self._step_text()}\nRecording, keep going: {self.recording}")
            self.recording -= 1
        self._streak_text()

    def _streak_text(self):
        text = f"Without a warning: {clock(self.streak)}  (best {clock(max(self.stats.best, self.streak))})"
        hour = self.stats.busiest_hour()
        if hour is not None:
            text += f"\nHappens most around {hour:02d}:00 to {(hour + 1) % 24:02d}:00"
        self.streak_label.setText(text)

    # guided recording and training
    @staticmethod
    def _guide_minutes():
        return round(len(GUIDE) * (GET_READY + RECORD_SECONDS) / 60)

    def _step_text(self):
        if not self.guide:
            return ""
        label, hint = self.guide[self.guide_at][:2]
        return f"{self.guide_at + 1} of {len(self.guide)}: {clips.LABELS[label][0].upper()}\n{HOWTO[label]} {hint}"

    def _lock_teach(self, on):
        for w in (self.record_button, self.label_box, self.person, self.train_button):
            w.setEnabled(not on)

    def toggle_guide(self):
        if self.guide:
            self.stop_guide("Stopped. What you recorded is kept.")
        elif self.state_key not in ("ok", "wait", "alarm") or self.pause_button.isChecked():
            self.record_state.setText("The camera isn't running.")
        elif not self.countdown and not self.recording:
            self.guide, self.guide_at = [(*g, False) for g in GUIDE], -1
            self.worker.quiet = True
            self._lock_teach(True)
            self.guide_button.setText("Stop")
            self.skip_button.show()
            self.single.hide()
            self.record_state.setMinimumHeight(170)
            self.next_step()

    def next_step(self):
        self.guide_at += 1
        self.recording = None
        if self.guide_at >= len(self.guide):
            self.stop_guide("")
            self.train()
            return
        self.countdown = GET_READY
        self.record_state.setText(f"{self._step_text()}\nStarts in {self.countdown}")

    def skip_step(self):
        if self.guide and not self.recording:
            self.next_step()

    def stop_guide(self, text):
        self.guide, self.countdown, self.recording = None, 0, None
        self.worker.record, self.worker.quiet = None, False
        self._lock_teach(False)
        self.guide_button.setText(f"Record everything, then train ({self._guide_minutes()} min)")
        self.skip_button.hide()
        self.single.show()
        self.record_state.setMinimumHeight(0)
        self.record_state.setText(text)

    def train(self):
        if self.trainer.state() != QProcess.NotRunning:
            return
        self.training_text = ""
        self.train_button.setEnabled(False)
        self.guide_button.setEnabled(False)
        self.record_state.setText("Training. This takes about a minute.")
        self.trainer.start(sys.executable, ["-m", "habitwatch.train"])

    def on_training(self):
        self.training_text += bytes(self.trainer.readAllStandardOutput()).decode(errors="replace")

    def on_trained(self, code, _=None):
        self.on_training()
        self.train_button.setEnabled(True)
        self.guide_button.setEnabled(True)
        lines = [s for s in self.training_text.splitlines() if s.strip()]
        if code == 0:
            self.worker.model = Net.load()
            self._model_label()
            self.record_state.setText("Trained, and in use now.\n" + lines[-1].removeprefix("Summary: "))
        else:
            self.record_state.setText(lines[-1] if lines else "Training could not start.")

    def _model_label(self):
        there = self.worker.model is not None
        self.model_box.setEnabled(there)
        self.model_box.setText("Use my trained model" if there else "Use my trained model (none yet)")

    # recording
    def start_recording(self):
        if self.state_key not in ("ok", "wait", "alarm") or self.pause_button.isChecked():
            self.record_state.setText("The camera isn't running.")
            return
        if self.countdown or self.recording:
            return
        self._lock_teach(True)
        self.countdown = 4
        self.record_state.setText("Get ready")

    def on_recorded(self, saved, skipped):
        self.recording = None
        self._teach_labels()
        if self.guide:
            if not saved and not skipped:
                self.stop_guide("The camera stopped. What you recorded is kept.")
                return
            self.alerts.play()
            label, hint, again = self.guide[self.guide_at]
            if saved < FEW and not again:
                self.guide.append((label, "Keep your face and hand in the picture.", True))
            self.next_step()
            return
        self._lock_teach(False)
        text = f"Saved {saved} clips."
        if skipped:
            text += f" Skipped {skipped}: your face or hand wasn't visible."
        self.record_state.setText(text if saved or skipped else "The camera stopped, so nothing was saved.")

    def _beep(self):
        if self.settings.sound:
            self.alerts.play()

    def test_alert(self):
        self.alerts.show("This is what a warning looks like")
        self.alerts.play()
        QTimer.singleShot(1800, lambda: None if self.repeat.isActive() else self.alerts.hide())

    def refresh_stats(self):
        today = self.stats.today()
        for key, label in self.counts.items():
            label.setText(str(today.get(key, 0)))
        self.week.setText("Last 7 days:  " + "   ".join(f"{d:%a} {n}" for d, n in self.stats.week()))

    # window and shutdown
    def open(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def showEvent(self, e):
        self.worker.preview = True

    def closeEvent(self, e):
        if self.quitting or not self.tray.isVisible() or not QSystemTrayIcon.isSystemTrayAvailable():
            self.quit()
            return
        e.ignore()
        self.hide()
        self.worker.preview = False
        if not self.told_tray:
            self.told_tray = True
            self.tray.showMessage("Habit Watch is still watching", "Use the tray icon to open, pause or quit.")

    def quit(self):
        if self.quitting:
            return
        self.quitting = True
        if self.trainer.state() != QProcess.NotRunning:
            self.trainer.blockSignals(True)
            self.trainer.kill()
            self.trainer.waitForFinished(2000)
        self.worker.stop()
        self.worker.wait(5000)
        self.settings.save()
        self.stats.streak(self.streak)
        self.alerts.close()
        self.tray.hide()
        QApplication.quit()


def main():
    ap = argparse.ArgumentParser(prog="habit-watch", description="Warns you when you bite your nails or pull your hair.")
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--video", help="use a video file instead of the camera, for testing")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Habit Watch")
    app.setQuitOnLastWindowClosed(False)
    window = Window(args.video or args.camera)
    signal.signal(signal.SIGINT, lambda *_: window.quit())
    signal.signal(signal.SIGTERM, lambda *_: window.quit())
    tick = QTimer(interval=300)  # lets Python notice Ctrl+C
    tick.timeout.connect(lambda: None)
    tick.start()
    window.show()
    return app.exec()
