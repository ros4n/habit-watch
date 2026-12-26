# Habit Watch

Watches your webcam and warns you when you bite your nails or pull your hair.

**[Try it in your browser](https://habit-watch-demo.vercel.app)**, with your own camera or a recording. The page also lists the
training data, test results and limits.

![The demo catching hair pulling in a recording of hand points](docs/demo.png)

## Three-minute video

[![Watch the video: Habit Watch, explained](web/video/cover.jpg)](https://habit-watch-demo.vercel.app/#video)

[Watch it on the demo page](https://habit-watch-demo.vercel.app/#video), with narration and captions. It follows one real recording from
the hand points to the warning, then shows the training data and the test results. The file is `web/video/habit-watch-explained.mp4`.

## Run the desktop app

You need [uv](https://docs.astral.sh/uv/). Developed and tested on Linux.

    git clone https://github.com/ros4n/habit-watch.git
    cd habit-watch
    ./run.sh

- Closing the window keeps it running in the tray. Quit from the tray icon.
- `./run.sh --camera 1` uses another camera, `--video file.mp4` tests on a recording.
- Video is never saved or sent. `run.sh` also starts the app without network access.
- Settings: `~/.config/habit-watch`. Daily counts: `~/.local/share/habit-watch`.
- Tests: `uv run pytest`

## How it works

`detector.py` finds the face and hands (MediaPipe), `zones.py` checks whether fingertips are at the
mouth, hair or brows, `timer.py` waits until the hand has stayed there, `app.py` shows the warning.

Hair pulling: a trained model (`models/hair.npz`) looks at the last two seconds of hand movement. With the hand in the hair
zone it needs to be 50% sure, elsewhere 80%. The camera picture shows how sure it is. Switch it off in Settings to use the zone alone.

Recordings of people it had not seen, replayed as if live (3.7 hours of hand points from 4 people who touch their hair all the
time, so expect fewer false warnings in normal use). The slider "Hair pulling: warn ... seconds after" sets the balance:

| Slider | Pulls of 3+ seconds caught | Typical delay | False warnings an hour |
|---|---|---|---|
| 0.2 s | 92% | 1.0 s | 59 |
| 0.4 s (standard) | 91% | 1.2 s | 48 |
| 0.8 s | 90% | 1.5 s | 36 |
| 1.5 s | 88% | 2.3 s | 20 |

At a webcam (12 people, acted) it caught 98% at the standard setting; the hair zone alone caught 86% with more than twice as many
false warnings. The limits were chosen on these same people, so real results can be a little worse.

So scratching or fixing your hair can set it off. Your own clips are what teaches it the difference.

## Train your own model

1. In the **Teach** tab, press **Record everything, then train**. It tells you what to do, one 20-second recording
   at a time. Acting the habits out is fine.
2. It then trains and starts using the model by itself. `./train.sh` or **Train now** does only the training,
   and `./train.sh` also prints the full results.
3. For better results, record again on other days, in other light, and with other people who agree to it.
   Real moments count most: use **That warning was right** and **That warning was wrong**, then press **Train now**.

The model is tested on recordings (or people) it hasn't seen and compared with the plain rules. For each habit it may
cancel a warning, or warn when the rules see nothing, only if that test showed it helps. That choice is made on the same
test, so real results can be a little worse than the table.

Clips hold hand and face points and a few face movements (such as an open jaw), not pictures. They live in
`~/.local/share/habit-watch/clips`. Delete that folder to erase them.

### Public data

- **Hair:** from Kaggle: photos `victordaniel102/trichotillomania` (Apache 2.0, about 12 people at a webcam), and hand points
  `novasparkrext/day-1-3-bfrb`, `day-4-5-6-bfrb`, `abinayaarasu/bfrb-landmark-a1`, `-g2`, `-h1`, `-k2`, `bfrb-landmarks-k3` (CC0, 4 people).
  They are already combined in `data/public_hair.npz` (points only, no pictures), made with `data/scripts`. `./train.sh --hair`
  rebuilds the model and `data/scripts/test_unseen.py` repeats the test. Once you have 20 hair clips of your own, the public
  clips are also mixed into your training, never into the test.
- **Nails:** open `colab/nail_photo_v2.ipynb` in Google Colab, run all (about 45 minutes, no GPU needed), and put the downloaded
  `nail_photo.onnx` in `models/`. The app then gives each moment a "looks like biting" score. The score never warns or
  cancels by itself: it is one more thing your own model can learn from, so record your clips after adding the file.
  Scores from an older photo model are ignored. The photos of other actions (Stanford 40) are meant for research.

## Web demo

`web/` is the browser version, live at https://habit-watch-demo.vercel.app (Vercel project `habit-watch-demo`). It runs the same rules
and models on the visitor's device and lists the training data and results. After training a new model, copy `nail_photo.onnx`
to `web/models/`, run `data/scripts/export_web.py` and `tests/web_parity.mjs`, update the numbers in `web/index.html`, then run
`npx vercel deploy --prod` in `web/`. The nail model learned partly from research-only photos, so check that before selling anything.

## Known limits

It sees where the hand is, not what it is doing. Resting a fist on your mouth can set it off.
It tries to stay quiet when it sees a cup, food or phone in your hand, but won't always notice. It can't see the back of your head. This is an awareness
tool, not a medical treatment.

## Credits

Made by [Roshan Poudel](https://www.roshanpoudel.info.np). The training data belongs to the authors listed under **Public data**. Hand, face and
object detection use Google's [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) models (Apache 2.0). The web demo also includes
[ONNX Runtime](https://onnxruntime.ai/) (MIT) and the fonts Gabarito and Atkinson Hyperlegible Next (OFL); their licences are next to the files.
The video was made with [HyperFrames](https://github.com/heygen-com/hyperframes) and [Remotion](https://www.remotion.dev/). Its voice is computer-generated
with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0).
