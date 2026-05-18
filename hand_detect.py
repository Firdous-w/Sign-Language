import cv2
import os
from cvzone.HandTrackingModule import HandDetector

dataset_path = "dataset"
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

for letter in letters:
    os.makedirs(f"{dataset_path}/{letter}", exist_ok=True)

cap = cv2.VideoCapture(0)

# 👉 BEST BALANCED SETTINGS
detector = HandDetector(maxHands=2, detectionCon=0.6, minTrackCon=0.5)

current_letter = "A"
count = 0

# 👉 MEMORY SYSTEM
last_left = None
last_right = None
left_timer = 0
right_timer = 0
MAX_DELAY = 10   # frames

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.resize(img, (640, 480))
    img = cv2.flip(img, 1)

    img_display = img.copy()

    hands, _ = detector.findHands(img, draw=False)

    current_left = None
    current_right = None
    hand_crops = []

    if hands:
        for hand in hands:
            # 👉 FIX flip
            if hand["type"] == "Left":
                current_right = hand
            else:
                current_left = hand

    # 👉 UPDATE MEMORY
    if current_left is not None:
        last_left = current_left
        left_timer = 0
    else:
        left_timer += 1

    if current_right is not None:
        last_right = current_right
        right_timer = 0
    else:
        right_timer += 1

    # 👉 RESET if too old
    if left_timer > MAX_DELAY:
        last_left = None
    if right_timer > MAX_DELAY:
        last_right = None

    # 👉 DRAW BOTH HANDS (stable)
    for hand, label in [(last_left, "Left"), (last_right, "Right")]:
        if hand is not None:

            x, y, w, h = hand["bbox"]
            lmList = hand["lmList"]

            # box
            cv2.rectangle(img_display, (x, y), (x+w, y+h), (0,255,0), 2)

            # skeleton
            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            for c in connections:
                cv2.line(img_display,
                         (lmList[c[0]][0], lmList[c[0]][1]),
                         (lmList[c[1]][0], lmList[c[1]][1]),
                         (0,255,255), 2)

            for lm in lmList:
                cv2.circle(img_display, (lm[0], lm[1]), 3, (0,255,255), cv2.FILLED)

            # crop
            x1 = max(0, x-20)
            y1 = max(0, y-20)
            x2 = min(640, x+w+20)
            y2 = min(480, y+h+20)

            crop = img[y1:y2, x1:x2]

            if crop.size != 0:
                hand_crops.append(crop)

            # label
            cv2.putText(img_display, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # UI
    cv2.putText(img_display, f"Letter: {current_letter}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.putText(img_display, f"Images: {count}", (20,75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.putText(img_display, "S=Save | N=Next | ESC=Exit", (20,110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    cv2.imshow("HAND DATASET FINAL STABLE", img_display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and len(hand_crops) >= 1:
        for i, crop in enumerate(hand_crops):
            cv2.imwrite(f"{dataset_path}/{current_letter}/img_{count}_{i}.jpg", crop)
        count += 1

    elif key == ord('n'):
        count = 0
        if current_letter != 'Z':
            current_letter = chr(ord(current_letter) + 1)

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()