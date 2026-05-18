import cv2
from cvzone.HandTrackingModule import HandDetector
import os

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

# Small Display Size
cap.set(3, 640)
cap.set(4, 480)

# =========================
# HAND DETECTOR
# =========================
detector = HandDetector(
    maxHands=1,
    detectionCon=0.8
)

# =========================
# SAVE FOLDER
# =========================
folder = "Dataset/A"

if not os.path.exists(folder):
    os.makedirs(folder)

counter = 0

# =========================
# MAIN LOOP
# =========================
while True:

    success, img = cap.read()

    if not success:
        continue

    # Flip Camera
    img = cv2.flip(img, 1)

    # Detect Hand
    hands, img = detector.findHands(img)

    if hands:

        hand = hands[0]

        x, y, w, h = hand["bbox"]

        offset = 20

        # Draw Hand Box
        cv2.rectangle(
            img,
            (x-offset, y-offset),
            (x+w+offset, y+h+offset),
            (0, 255, 0),
            2
        )

        # Crop Hand
        imgCrop = img[
            max(0, y-offset):y+h+offset,
            max(0, x-offset):x+w+offset
        ]

        if imgCrop.size != 0:

            # Resize Dataset Image
            imgResize = cv2.resize(
                imgCrop,
                (300, 300)
            )

            # Show Small Hand Window
            cv2.imshow(
                "Hand Crop",
                imgResize
            )

    # =========================
    # TEXT
    # =========================
    cv2.putText(
        img,
        f"Saved Images : {counter}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        img,
        "Press S to Save",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # =========================
    # SHOW CAMERA
    # =========================
    cv2.imshow(
        "Dataset Camera",
        img
    )

    key = cv2.waitKey(1)

    # SAVE IMAGE
    if key == ord("s"):

        if hands and imgCrop.size != 0:

            counter += 1

            cv2.imwrite(
                f'{folder}/Image_{counter}.jpg',
                imgResize
            )

            print("Saved :", counter)

    # ESC = EXIT
    if key == 27:
        break

# =========================
# RELEASE
# =========================
cap.release()
cv2.destroyAllWindows()