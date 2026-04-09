import cv2
import mediapipe as mp
import os
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

DATA_DIR = "dataset"
X = []
y = []

GESTURES = ["up", "down", "left", "right", "shoot"]

for label, gesture in enumerate(GESTURES):
    folder = os.path.join(DATA_DIR, gesture)

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(image_rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                features = []
                for lm in hand_landmarks.landmark:
                    features.append(lm.x)
                    features.append(lm.y)

                X.append(features)
                y.append(label)

np.save("X.npy", np.array(X))
np.save("y.npy", np.array(y))

print("Feature extraction complete!")