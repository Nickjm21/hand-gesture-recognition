# Hand Gesture Recognition

Real-time hand-gesture recognition from a webcam. [MediaPipe][mediapipe]
detects 21 hand landmarks per frame, and a **logistic-regression classifier
implemented from scratch** maps those landmarks to a gesture label.

The classifier is not pulled from a library — the cost function, L2
regularization, gradient, and one-vs-all training loop are all hand-written and
fitted with SciPy's [TNC (truncated Newton)][tnc] optimizer. The bundled model
recognizes the hand signs for the numbers **1, 2, and 3**.

<p align="center">
  <img src="docs/demo.gif" alt="Live hand-gesture recognition demo" width="600">
</p>

## How it works

1. **Landmark extraction** — MediaPipe's HandLandmarker (Tasks API) returns 21
   `(x, y, z)` landmarks for the detected hand.
2. **Feature engineering** — every landmark is re-centered on the wrist, making
   the representation translation-invariant, and the wrist is dropped. This
   yields a 60-dimensional feature vector (20 points × 3 coordinates).
3. **Classification** — a one-vs-all logistic-regression model scores the
   feature vector for each gesture class. The highest-scoring class is shown
   once its normalized confidence exceeds a threshold.

## Project structure

```
hand_gesture/
├── detector.py     # MediaPipe HandLandmarker setup, model download, drawing
├── landmarks.py    # landmark → feature-vector conversion + sigmoid
├── collect.py      # interactive tool to record labelled samples
├── train.py        # one-vs-all regularized logistic regression (SciPy TNC)
└── recognize.py    # real-time webcam recognition
data/
├── gestures.csv    # recorded training samples (60 features + label)
└── model.csv       # trained model weights (one row per class)
```

## Setup

```bash
uv sync
```

That creates a virtual environment and installs the exact dependencies from
`uv.lock`. A working webcam is required. On first run, the MediaPipe
HandLandmarker model (~7 MB) is downloaded automatically to `models/`.

## Usage

Run the live recognizer (uses the pre-trained `data/model.csv`):

```bash
uv run hand-gesture
```

Hold up 1, 2, or 3 fingers; the predicted number is drawn on the frame. Press
**Esc** to quit.

### Training your own gestures

1. **Collect samples** — press `1`, `2`, or `3` to record 100 samples for each
   gesture class, then Esc to save to `data/gestures.csv`:

   ```bash
   uv run hand-gesture-collect
   ```

2. **Train** — fit the model and review the training accuracy. Add `--save` to
   overwrite `data/model.csv`:

   ```bash
   uv run hand-gesture-train --save
   ```

## Roadmap

- Support dynamic (motion-based) gestures by classifying short sequences of
  frames instead of a single frame, accounting for varying signing speeds.
- A faster, more guided UI for collecting training data.
- Expand the gesture vocabulary beyond the initial static set.

## License

[MIT](LICENSE)

[mediapipe]: https://github.com/google-ai-edge/mediapipe
[tnc]: https://en.wikipedia.org/wiki/Truncated_Newton_method
