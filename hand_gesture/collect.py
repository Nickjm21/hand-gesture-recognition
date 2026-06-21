"""Interactive tool to record labelled hand-gesture samples.

Run it, then press ``1``, ``2``, or ``3`` to start recording samples for that
gesture class. One sample is captured every ``CAPTURE_EVERY`` frames until
``LEN_PER_CLASS`` samples have been collected for the class. Press Esc to save
the dataset and quit.

The output is a CSV of ``NUM_FEATURES`` landmark features followed by a single
integer label column, matching the format expected by ``train.py``.
"""

from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.vision import RunningMode

from .detector import create_landmarker, draw_landmarks, to_mp_image
from .landmarks import NUM_FEATURES, landmarks_to_features

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "gestures.csv"

NUM_CLASSES = 3
LEN_PER_CLASS = 100
CAPTURE_EVERY = 10  # capture one sample every N frames


def main():
    dataset = np.zeros((NUM_CLASSES * LEN_PER_CLASS, NUM_FEATURES + 1))
    sample_count = 0
    active_class = None  # gesture currently being recorded (1..NUM_CLASSES)
    frame_index = 0

    cap = cv2.VideoCapture(0)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    with create_landmarker(RunningMode.VIDEO, num_hands=1) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            frame_index += 1
            image = cv2.flip(frame, 1)  # selfie-view
            result = landmarker.detect_for_video(to_mp_image(image), frame_index)

            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # Esc
                break
            if key in (ord("1"), ord("2"), ord("3")):
                active_class = key - ord("0")

            landmarks = result.hand_landmarks[0] if result.hand_landmarks else None
            if landmarks is not None:
                draw_landmarks(image, landmarks)

            if active_class is not None and landmarks is not None:
                recording = frame_index % CAPTURE_EVERY == 0
                color = (0, 255, 0) if recording else (0, 0, 255)
                cv2.putText(
                    image,
                    f"Recording gesture {active_class}",
                    (int(width / 2), int(height / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                )
                if recording:
                    features = landmarks_to_features(landmarks)
                    dataset[sample_count, :NUM_FEATURES] = features
                    dataset[sample_count, NUM_FEATURES] = active_class
                    sample_count += 1
                    if sample_count % LEN_PER_CLASS == 0:
                        active_class = None  # class complete

            cv2.imshow("Hand Gesture Recognition", image)

    cap.release()
    cv2.destroyAllWindows()

    np.savetxt(DATA_PATH, dataset, fmt="%2.8f", delimiter=",")
    print(f"Saved {sample_count} samples to {DATA_PATH}")


if __name__ == "__main__":
    main()
