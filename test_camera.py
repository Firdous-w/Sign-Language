import cv2
import numpy as np
from tensorflow.keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from collections import Counter
import time

# =========================
# LOAD MODEL
# =========================
model = load_model("sign_model.h5")

# Labels A-Z
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# =========================
# WEBCAM
# =========================
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# =========================
# HAND DETECTOR
# =========================
detector = HandDetector(
    maxHands=1,
    detectionCon=0.8
)

# =========================
# VARIABLES
# =========================
prediction_history = []
sentence = ""
last_letter = ""
last_time = time.time()

# =========================
# MAIN LOOP
# =========================
while True:

    success, img = cap.read()

    if not success:
        continue

    # Flip Image
    img = cv2.flip(img, 1)

    # Copy
    imgOutput = img.copy()

    # =========================
    # DETECTION BOX
    # =========================
    box_x1 = 390
    box_y1 = 110
    box_x2 = 890
    box_y2 = 610

    cv2.rectangle(
        imgOutput,
        (box_x1, box_y1),
        (box_x2, box_y2),
        (255, 0, 0),
        4
    )

    # =========================
    # HAND DETECTION
    # =========================
    hands, img = detector.findHands(img)

    result = "--"
    confidence_text = ""

    if hands:

        hand = hands[0]

        x, y, w, h = hand["bbox"]

        offset = 30

        # Crop Hand
        imgCrop = img[
            max(0, y-offset):y+h+offset,
            max(0, x-offset):x+w+offset
        ]

        # Hand Rectangle
        cv2.rectangle(
            imgOutput,
            (x, y),
            (x+w, y+h),
            (0, 255, 255),
            3
        )

        if imgCrop.size != 0:

            # =========================
            # IMAGE PROCESSING
            # =========================
            gray = cv2.cvtColor(
                imgCrop,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.GaussianBlur(
                gray,
                (5, 5),
                0
            )

            gray = cv2.equalizeHist(gray)

            imgResize = cv2.resize(
                gray,
                (64, 64)
            )

            # Normalize
            imgInput = imgResize.reshape(
                1,
                64,
                64,
                1
            ) / 255.0

            # =========================
            # PREDICTION
            # =========================
            prediction = model.predict(
                imgInput,
                verbose=0
            )

            index = np.argmax(prediction)

            confidence = prediction[0][index]

            confidence_text = f"{confidence*100:.2f}%"

            # =========================
            # CONFIDENCE CHECK
            # =========================
            if confidence > 0.80:

                current_prediction = labels[index]

                prediction_history.append(
                    current_prediction
                )

                # Keep last 15 predictions
                if len(prediction_history) > 15:
                    prediction_history.pop(0)

                # Stable Prediction
                result = Counter(
                    prediction_history
                ).most_common(1)[0][0]

                # =========================
                # AUTO SENTENCE CREATION
                # =========================
                current_time = time.time()

                if (
                    result != last_letter and
                    current_time - last_time > 1.2
                ):

                    sentence += result

                    last_letter = result
                    last_time = current_time

    # =========================
    # TOP PANEL
    # =========================
    cv2.rectangle(
        imgOutput,
        (450, 20),
        (830, 120),
        (0, 0, 0),
        -1
    )

    cv2.rectangle(
        imgOutput,
        (450, 20),
        (830, 120),
        (0, 255, 0),
        4
    )

    # Predicted Alphabet
    cv2.putText(
        imgOutput,
        result,
        (610, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        3,
        (255, 255, 255),
        5
    )

    # Confidence
    cv2.putText(
        imgOutput,
        confidence_text,
        (1000, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    # =========================
    # SENTENCE PANEL
    # =========================
    cv2.rectangle(
        imgOutput,
        (150, 620),
        (1130, 700),
        (0, 0, 0),
        -1
    )

    cv2.rectangle(
        imgOutput,
        (150, 620),
        (1130, 700),
        (255, 255, 0),
        3
    )

    cv2.putText(
        imgOutput,
        "TEXT : " + sentence,
        (170, 675),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        3
    )

    # =========================
    # INSTRUCTION TEXT
    # =========================
    cv2.putText(
        imgOutput,
        "SHOW HAND SIGN INSIDE BOX",
        (380, 680),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3
    )

    # =========================
    # KEYBOARD CONTROLS
    # =========================
    key = cv2.waitKey(1)

    # ESC = Exit
    if key == 27:
        break

    # C = Clear Sentence
    if key == ord('c'):
        sentence = ""

    # SPACE = Add Space
    if key == ord(' '):
        sentence += " "

    # BACKSPACE = Remove Last Character
    if key == ord('b'):
        sentence = sentence[:-1]

    # =========================
    # SHOW WINDOW
    # =========================
    cv2.imshow(
        "SIGN LANGUAGE AI",
        imgOutput
    )

# =========================
# RELEASE
# =========================
cap.release()
cv2.destroyAllWindows()