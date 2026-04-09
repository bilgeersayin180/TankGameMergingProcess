import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import Counter

model = joblib.load("gesture_model.pkl")

GESTURES = ["up", "down", "left", "right", "shoot"]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

predictions = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            features = []

            for lm in hand_landmarks.landmark:
                features.append(lm.x)
                features.append(lm.y)

            prediction = model.predict([features])[0]

            predictions.append(prediction)

            if len(predictions) > 5:
                predictions.pop(0)

            final_pred = Counter(predictions).most_common(1)[0][0]
            gesture_name = GESTURES[final_pred]

            cv2.putText(frame, gesture_name, (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

            print("Detected:", gesture_name)

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()