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
import mediapipe as mp
import numpy as np

from .landmarks import NUM_FEATURES, landmarks_to_features

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "gestures.csv"

NUM_CLASSES = 3
LEN_PER_CLASS = 100
CAPTURE_EVERY = 10  # capture one sample every N frames

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands


def main():
    dataset = np.zeros((NUM_CLASSES * LEN_PER_CLASS, NUM_FEATURES + 1))
    sample_count = 0
    active_class = None  # gesture currently being recorded (1..NUM_CLASSES)
    frame_index = 0

    cap = cv2.VideoCapture(0)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    with mp_hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cap.isOpened():
            frame_index += 1
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)

            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # Esc
                break
            if key in (ord("1"), ord("2"), ord("3")):
                active_class = key - ord("0")

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

            if active_class is not None and results.multi_hand_landmarks:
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
                    features = landmarks_to_features(
                        results.multi_hand_landmarks[0].landmark
                    )
                    dataset[sample_count, :NUM_FEATURES] = features
                    dataset[sample_count, NUM_FEATURES] = active_class
                    sample_count += 1
                    if sample_count % LEN_PER_CLASS == 0:
                        active_class = None  # class complete

            cv2.imshow("MediaPipe Hands", image)

    cap.release()
    cv2.destroyAllWindows()

    np.savetxt(DATA_PATH, dataset, fmt="%2.8f", delimiter=",")
    print(f"Saved {sample_count} samples to {DATA_PATH}")


if __name__ == "__main__":
    main()
