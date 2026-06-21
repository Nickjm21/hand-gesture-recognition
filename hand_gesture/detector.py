"""MediaPipe Tasks HandLandmarker setup, model management, and drawing.

The legacy ``mediapipe.solutions`` API was removed from recent MediaPipe
builds, so detection uses the current Tasks API. The model bundle is
downloaded to ``models/`` on first use.
"""

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
)

# Standard MediaPipe 21-point hand topology, used to draw the skeleton.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
)


def ensure_model(path=MODEL_PATH):
    """Download the HandLandmarker model bundle on first use and return its path."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def create_landmarker(running_mode=RunningMode.VIDEO, num_hands=1):
    """Create a configured HandLandmarker for the given running mode."""
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=running_mode,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


def to_mp_image(bgr_frame):
    """Wrap an OpenCV BGR frame as an RGB MediaPipe Image."""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def draw_landmarks(image, landmarks):
    """Draw the hand skeleton and joints on a BGR image, in place."""
    h, w = image.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(image, points[start], points[end], (255, 255, 255), 2)
    for point in points:
        cv2.circle(image, point, 4, (0, 0, 255), -1)
