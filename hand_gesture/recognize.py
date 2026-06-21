"""Real-time hand-gesture recognition from a webcam.

MediaPipe Hands detects 21 hand landmarks per frame; the custom one-vs-all
logistic-regression model (see ``train.py``) classifies the gesture. The
predicted label is drawn on the frame when the confidence clears
``CONFIDENCE_THRESHOLD``. Press Esc to quit.
"""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .landmarks import landmarks_to_features, sigmoid

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "model.csv"
CONFIDENCE_THRESHOLD = 0.75

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands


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

    with mp_hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Flip for a selfie-view display and convert BGR -> RGB.
            image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
            image.flags.writeable = False  # pass by reference for speed
            results = hands.process(image)

            label, confidence = None, 0.0
            if results.multi_hand_landmarks:
                features = landmarks_to_features(
                    results.multi_hand_landmarks[0].landmark
                )
                label, confidence = predict(features, model)

            # Draw the hand annotations on the image.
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

            cv2.imshow("MediaPipe Hands", image)
            if cv2.waitKey(5) & 0xFF == 27:  # Esc
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
