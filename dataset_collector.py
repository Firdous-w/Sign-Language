import cv2
import os
from cvzone.HandTrackingModule import HandDetector

# 📁 dataset folder
dataset_path = "dataset"
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

for letter in letters:
    os.makedirs(f"{dataset_path}/{letter}", exist_ok=True)

cap = cv2.VideoCapture(0)

# 🔥 faster + dual hand
detector = HandDetector(maxHands=2, detectionCon=0.7, minTrackCon=0.5)

cap.set(3, 640)
cap.set(4, 480)
cap.set(5, 30)

current_letter = 'A'
count = 0
offset = 20

while True:
    success, img = cap.read()
    if not success or img is None:
        continue

    img = cv2.flip(img, 1)
    img = cv2.resize(img, (640, 480))

    hands, img = detector.findHands(img, draw=False)

    crops = []  # 👉 store both hands

    if hands:
        for hand in hands:

            x, y, w, h = hand["bbox"]
            lmList = hand["lmList"]

            # 👉 box
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 👉 left/right FIX after mirror
            handType = hand["type"]
            handType = "Right" if handType == "Left" else "Left"

            # 👉 label
            cv2.putText(img, handType, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            # 👉 bold points
            for lm in lmList:
                cv2.circle(img, (lm[0], lm[1]), 5, (255, 0, 255), cv2.FILLED)

            # 👉 connections
            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            for c in connections:
                cv2.line(img,
                         (lmList[c[0]][0], lmList[c[0]][1]),
                         (lmList[c[1]][0], lmList[c[1]][1]),
                         (0, 255, 255), 2)

            # 👉 crop hand
            x1 = max(0, x - offset)
            y1 = max(0, y - offset)
            x2 = min(640, x + w + offset)
            y2 = min(480, y + h + offset)

            hand_crop = img[y1:y2, x1:x2]

            if hand_crop.size != 0:
                crops.append(hand_crop)

    # 🖥️ UI
    cv2.putText(img, f'Letter: {current_letter}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(img, f'Images: {count}', (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Dataset Collector PRO", img)

    key = cv2.waitKey(1) & 0xFF

    # 👉 save ALL detected hands
    if key == ord('s') and crops:
        for crop in crops:
            save_path = f"{dataset_path}/{current_letter}/{count}.jpg"
            cv2.imwrite(save_path, crop)
            print(f"Saved: {save_path}")
            count += 1

    # 👉 next letter
    elif key == ord('n'):
        count = 0
        if current_letter != 'Z':
            current_letter = chr(ord(current_letter) + 1)

    # 👉 exit
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()