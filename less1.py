import cv2
import urllib.request
import os

# === Download model (if it doesnt exist) ===
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Download the model for  indicating hand...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("The model downloaded!")

# === Importing MEDIAPIPE ===
import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
)
from mediapipe.tasks.python.core.base_options import BaseOptions

# === Setup/ configuration detector ===
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH), num_hands=2
)
detector = HandLandmarker.create_from_options(options)

# === open camera ===
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("camera didn't find!")
    exit()

print("Show hand to the camera. Press 'q' for exit.")

while True:
    good, img = camera.read()
    if not good:
        break

    # Converts for MediaPipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    # Detecting hand(for photo/video frame)
    results = detector.detect(mp_image)

    # Drawing the points and lines on the hand
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            # Connecting points (скелет руки)
            connections = [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),  # big finger
                (0, 5),
                (5, 6),
                (6, 7),
                (7, 8),  # index finger
                (0, 9),
                (9, 10),
                (10, 11),
                (11, 12),  # middle finger
                (0, 13),
                (13, 14),
                (14, 15),
                (15, 16),  # ring finger
                (0, 17),
                (17, 18),
                (18, 19),
                (19, 20),  # little finger
                (5, 9),
                (9, 13),
                (13, 17),  # palm
            ]
            # drawing blue lines
            for connection in connections:
                pt1 = hand_landmarks[connection[0]]
                pt2 = hand_landmarks[connection[1]]
                x1, y1 = int(pt1.x * img.shape[1]), int(pt1.y * img.shape[0])
                x2, y2 = int(pt2.x * img.shape[1]), int(pt2.y * img.shape[0])
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # drawing green points with black border
            for landmark in hand_landmarks:
                x = int(landmark.x * img.shape[1])
                y = int(landmark.y * img.shape[0])
                cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
                cv2.circle(img, (x, y), 5, (0, 0, 0), 1)

    cv2.imshow("Hand Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
