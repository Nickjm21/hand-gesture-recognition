"""Convert MediaPipe hand landmarks into feature vectors for the classifier."""

import numpy as np

# MediaPipe Hands returns 21 landmarks per hand. The wrist (landmark 0) is
# used as the origin and then dropped, leaving 20 points * 3 coordinates.
NUM_LANDMARKS = 21
NUM_FEATURES = (NUM_LANDMARKS - 1) * 3  # 60


def landmarks_to_array(landmarks):
    """Convert a MediaPipe landmark list into a (21, 3) array of (x, y, z)."""
    coords = np.zeros((NUM_LANDMARKS, 3))
    for i, lm in enumerate(landmarks):
        coords[i] = (lm.x, lm.y, lm.z)
    return coords


def landmarks_to_features(landmarks):
    """Build a translation-invariant 60-d feature vector from landmarks.

    Re-centering every point on the wrist makes the gesture invariant to
    where the hand appears in the frame. The wrist itself becomes the
    origin and is dropped.
    """
    coords = landmarks_to_array(landmarks)
    coords = coords - coords[0]
    return coords[1:].flatten()


def sigmoid(z):
    """Logistic sigmoid, applied element-wise."""
    return 1.0 / (1.0 + np.exp(-z))
