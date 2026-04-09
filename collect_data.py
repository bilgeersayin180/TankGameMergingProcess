import cv2
import os

GESTURES = ["up", "down", "left", "right", "shoot"]

gesture = "left"  # CHANGE THIS EACH TIME
save_dir = f"dataset/{gesture}"

os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("Press 's' to save image, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(frame, f"Gesture: {gesture}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Capture", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        img_path = f"{save_dir}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        print("Saved:", img_path)
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()