import cv2
import numpy as np
import pyttsx3
import time

from tensorflow.keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from collections import Counter

# =========================================
# TEXT TO SPEECH
# =========================================
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# =========================================
# LOAD MODEL
# =========================================
model = load_model("sign_model.h5")

# =========================================
# LABELS
# =========================================
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# =========================================
# CAMERA
# =========================================
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# =========================================
# HAND DETECTOR
# =========================================
detector = HandDetector(
    maxHands=1,
    detectionCon=0.8
)

# =========================================
# VARIABLES
# =========================================
prediction_history = []

sentence = ""

last_letter = ""
last_time = time.time()

# Mouse Click Variable
delete_clicked = False

# =========================================
# SENTENCE DATABASE
# =========================================
sentence_map = {

    "HI": "Hello How Are You",

    "HELLO": "Hello Welcome",

    "BYE": "Good Bye",

    "THANK": "Thank You",

    "HELP": "Please Help Me",

    "GOOD": "Good Morning",

    "YES": "Yes",

    "NO": "No",

    "LOVE": "I Love You",

    "SORRY": "I Am Sorry",

    "NAME": "What Is Your Name",

    "WATER": "I Need Water",

    "FOOD": "I Need Food",

    "STOP": "Please Stop",

    "WAIT": "Please Wait",

    "COLLEGE": "I Am Going To College",

    "PROJECT": "This Is My AI Project",

    "PYTHON": "Python Programming",

    "AI": "Artificial Intelligence",

    "CHAT": "Chat With Me"
}

# =========================================
# SPEAK FUNCTION
# =========================================
def speak_text(text):

    engine.say(text)
    engine.runAndWait()

# =========================================
# MOUSE CLICK FUNCTION
# =========================================
def mouse_click(event, x, y, flags, param):

    global sentence

    # Left Mouse Click
    if event == cv2.EVENT_LBUTTONDOWN:

        # DELETE BUTTON AREA
        if 1080 <= x <= 1200 and 615 <= y <= 675:

            sentence = sentence[:-1]

# =========================================
# WINDOW
# =========================================
cv2.namedWindow(
    "GESTURE TO VOICE AI",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "GESTURE TO VOICE AI",
    1280,
    720
)

# Mouse Callback
cv2.setMouseCallback(
    "GESTURE TO VOICE AI",
    mouse_click
)

# =========================================
# MAIN LOOP
# =========================================
while True:

    success, img = cap.read()

    if not success:
        continue

    # Mirror Camera
    img = cv2.flip(img, 1)

    # Better Display
    img = cv2.GaussianBlur(
        img,
        (3, 3),
        0
    )

    img = cv2.convertScaleAbs(
        img,
        alpha=1.2,
        beta=20
    )

    imgOutput = img.copy()

    # =========================================
    # DETECTION BOX
    # =========================================
    cv2.rectangle(
        imgOutput,
        (350, 120),
        (900, 620),
        (255, 0, 0),
        4
    )

    # =========================================
    # HAND DETECTION
    # =========================================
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

            # =========================================
            # IMAGE PROCESSING
            # =========================================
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

            imgInput = imgResize.reshape(
                1,
                64,
                64,
                1
            ) / 255.0

            # =========================================
            # PREDICTION
            # =========================================
            prediction = model.predict(
                imgInput,
                verbose=0
            )

            index = np.argmax(prediction)

            confidence = prediction[0][index]

            confidence_text = f"{confidence*100:.2f}%"

            # =========================================
            # STABLE PREDICTION
            # =========================================
            if confidence > 0.80:

                current_prediction = labels[index]

                prediction_history.append(
                    current_prediction
                )

                # Keep Last 15
                if len(prediction_history) > 15:
                    prediction_history.pop(0)

                result = Counter(
                    prediction_history
                ).most_common(1)[0][0]

                # =========================================
                # AUTO TEXT
                # =========================================
                current_time = time.time()

                if (
                    result != last_letter and
                    current_time - last_time > 1.0
                ):

                    sentence += result

                    last_letter = result
                    last_time = current_time

    # =========================================
    # AUTO SPEAK
    # =========================================
    if sentence in sentence_map:

        full_sentence = sentence_map[sentence]

        cv2.putText(
            imgOutput,
            full_sentence,
            (150, 560),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        speak_text(full_sentence)

    # =========================================
    # TOP PANEL
    # =========================================
    cv2.rectangle(
        imgOutput,
        (470, 20),
        (820, 130),
        (0, 0, 0),
        -1
    )

    cv2.rectangle(
        imgOutput,
        (470, 20),
        (820, 130),
        (0, 255, 0),
        4
    )

    # Result
    cv2.putText(
        imgOutput,
        result,
        (590, 100),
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
        (0, 255, 255),
        3
    )

    # =========================================
    # TEXT PANEL
    # =========================================
    cv2.rectangle(
        imgOutput,
        (50, 600),
        (1230, 690),
        (0, 0, 0),
        -1
    )

    cv2.rectangle(
        imgOutput,
        (50, 600),
        (1230, 690),
        (255, 255, 0),
        3
    )

    # Display Text
    cv2.putText(
        imgOutput,
        "TEXT : " + sentence,
        (80, 655),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        3
    )

    # =========================================
    # DELETE BUTTON
    # =========================================
    cv2.rectangle(
        imgOutput,
        (1080, 615),
        (1200, 675),
        (0, 0, 255),
        -1
    )

    cv2.putText(
        imgOutput,
        "DELETE",
        (1090, 653),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # =========================================
    # INSTRUCTION
    # =========================================
    cv2.putText(
        imgOutput,
        "Click DELETE Button To Remove Letter",
        (320, 715),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3
    )

    # =========================================
    # DISPLAY FIX
    # =========================================
    imgOutput = cv2.resize(
        imgOutput,
        (1280, 720)
    )

    # =========================================
    # SHOW WINDOW
    # =========================================
    cv2.imshow(
        "GESTURE TO VOICE AI",
        imgOutput
    )

    # =========================================
    # KEYBOARD CONTROLS
    # =========================================
    key = cv2.waitKey(1)

    # ESC = EXIT
    if key == 27:
        break

    # C = CLEAR ALL
    if key == ord('c'):
        sentence = ""

    # SPACE = ADD SPACE
    if key == ord(' '):
        sentence += " "

# =========================================
# RELEASE
# =========================================
cap.release()
cv2.destroyAllWindows()