"""Real-time hand-gesture recognition from a webcam.

MediaPipe's HandLandmarker (Tasks API) detects 21 hand landmarks per frame;
the custom one-vs-all logistic-regression model (see ``train.py``) classifies
the gesture. The predicted label is drawn on the frame when the confidence
clears ``CONFIDENCE_THRESHOLD``. Press Esc to quit.
"""

from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.vision import RunningMode

from .detector import create_landmarker, draw_landmarks, to_mp_image
from .landmarks import landmarks_to_features, sigmoid

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "model.csv"
CONFIDENCE_THRESHOLD = 0.75


def predict(features, model):
    """Return ``(label, confidence)`` for a 60-d feature vector."""
    x = np.insert(features, 0, 1.0)  # prepend bias term
    scores = sigmoid(x.dot(model.T))
    confidence = scores.max() / scores.sum()
    label = int(scores.argmax()) + 1
    return label, confidence


def main():
    model = np.loadtxt(MODEL_PATH, delimiter=",")

    cap = cv2.VideoCapture(0)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    with create_landmarker(RunningMode.VIDEO, num_hands=1) as landmarker:
        frame_index = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            frame_index += 1
            image = cv2.flip(frame, 1)  # selfie-view
            result = landmarker.detect_for_video(to_mp_image(image), frame_index)

            label, confidence = None, 0.0
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                features = landmarks_to_features(landmarks)
                label, confidence = predict(features, model)
                draw_landmarks(image, landmarks)

            if confidence > CONFIDENCE_THRESHOLD:
                cv2.putText(
                    image,
                    f"Number: {label}",
                    (int(width - 200), int(height - 50)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Hand Gesture Recognition", image)
            if cv2.waitKey(5) & 0xFF == 27:  # Esc
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
