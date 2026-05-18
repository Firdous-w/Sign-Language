import cv2
import os
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# =========================================
# CREATE DATASET FOLDER
# =========================================
main_folder = "Sign_Language"
dataset_path = os.path.join(main_folder, "dataset")

os.makedirs(dataset_path, exist_ok=True)

# =========================================
# CREATE A-Z FOLDERS
# =========================================
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

for letter in letters:
    folder = os.path.join(dataset_path, letter)
    os.makedirs(folder, exist_ok=True)

print("A-Z folders created successfully!")

# =========================================
# CAMERA
# =========================================
cap = cv2.VideoCapture(0)

cap.set(3, 900)
cap.set(4, 600)

# =========================================
# HAND DETECTOR
# =========================================
detector = HandDetector(
    maxHands=1,
    detectionCon=0.9,
    minTrackCon=0.8
)

# =========================================
# SETTINGS
# =========================================
imgSize = 300
offset = 20

current_letter = "A"
count = 0

# =========================================
# MAIN LOOP
# =========================================
while True:

    success, img = cap.read()

    if not success:
        continue

    # Mirror image
    img = cv2.flip(img, 1)

    imgOutput = img.copy()

    # =====================================
    # FIND HAND
    # =====================================
    hands, img = detector.findHands(
        img,
        draw=False
    )

    imgWhite = np.ones(
        (imgSize, imgSize, 3),
        np.uint8
    ) * 255

    hand_crop = None

    # =====================================
    # PROCESS HAND
    # =====================================
    if hands:

        hand = hands[0]

        x, y, w, h = hand["bbox"]

        x1 = max(x - offset, 0)
        y1 = max(y - offset, 0)

        x2 = min(x + w + offset, img.shape[1])
        y2 = min(y + h + offset, img.shape[0])

        # Draw rectangle
        cv2.rectangle(
            imgOutput,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Crop hand
        imgCrop = img[
            y1:y2,
            x1:x2
        ]

        if imgCrop.size != 0:

            crop_h, crop_w = imgCrop.shape[:2]

            aspectRatio = crop_h / crop_w

            # =================================
            # RESIZE WITH WHITE BACKGROUND
            # =================================
            if aspectRatio > 1:

                scale = imgSize / crop_h

                new_w = int(crop_w * scale)

                imgResize = cv2.resize(
                    imgCrop,
                    (new_w, imgSize)
                )

                gap = (imgSize - new_w) // 2

                imgWhite[
                    :,
                    gap:gap + new_w
                ] = imgResize

            else:

                scale = imgSize / crop_w

                new_h = int(crop_h * scale)

                imgResize = cv2.resize(
                    imgCrop,
                    (imgSize, new_h)
                )

                gap = (imgSize - new_h) // 2

                imgWhite[
                    gap:gap + new_h,
                    :
                ] = imgResize

            hand_crop = imgWhite

            # Show crop window
            cv2.imshow(
                "HAND IMAGE",
                hand_crop
            )

    # =====================================
    # UI TEXT
    # =====================================
    cv2.putText(
        imgOutput,
        f"Letter : {current_letter}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        imgOutput,
        f"Images : {count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        imgOutput,
        "S = Save Image",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        imgOutput,
        "N = Next Letter",
        (20, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        imgOutput,
        "ESC = Exit",
        (20, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # =====================================
    # SHOW WINDOW
    # =====================================
    cv2.imshow(
        "A-Z DATASET COLLECTOR",
        imgOutput
    )

    # =====================================
    # KEYBOARD
    # =====================================
    key = cv2.waitKey(1)

    # =====================================
    # SAVE IMAGE
    # =====================================
    if key == ord('s') and hand_crop is not None:

        save_folder = os.path.join(
            dataset_path,
            current_letter
        )

        save_path = os.path.join(
            save_folder,
            f"{count}.jpg"
        )

        cv2.imwrite(
            save_path,
            hand_crop
        )

        print(f"Saved : {save_path}")

        count += 1

    # =====================================
    # NEXT LETTER
    # =====================================
    elif key == ord('n'):

        count = 0

        if current_letter != "Z":

            current_letter = chr(
                ord(current_letter) + 1
            )

    # =====================================
    # EXIT
    # =====================================
    elif key == 27:
        break

# =========================================
# RELEASE
# =========================================
cap.release()

cv2.destroyAllWindows()