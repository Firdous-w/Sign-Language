import cv2
from cvzone.HandTrackingModule import HandDetector

# =========================================
# CAMERA
# =========================================
cap = cv2.VideoCapture(0)

cap.set(3, 640)
cap.set(4, 480)

WIDTH = 640
HEIGHT = 480

# =========================================
# HAND DETECTOR
# =========================================
detector = HandDetector(
    maxHands=2,
    detectionCon=0.7,
    minTrackCon=0.5
)

# =========================================
# MAIN LOOP
# =========================================
while True:

    success, img = cap.read()

    if not success:
        continue

    img = cv2.resize(img, (WIDTH, HEIGHT))
    img = cv2.flip(img, 1)

    # HAND DETECTION
    hands, img = detector.findHands(img, draw=False)

    totalFingers = 0
    text = ""

    # =====================================
    # HAND PROCESSING
    # =====================================
    if hands:

        for hand in hands:

            fingers = detector.fingersUp(hand)
            count_fingers = sum(fingers)

            totalFingers += count_fingers

            lmList = hand["lmList"]
            x, y, w, h = hand["bbox"]

            # HAND BOX
            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # LEFT / RIGHT LABEL
            cx, cy = hand["center"]

            if cx < WIDTH // 2:
                handLabel = "Left"
            else:
                handLabel = "Right"

            # LANDMARK POINTS
            for lm in lmList:

                cv2.circle(
                    img,
                    (lm[0], lm[1]),
                    5,
                    (255, 0, 255),
                    cv2.FILLED
                )

            # CONNECTIONS
            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            for c in connections:

                cv2.line(
                    img,
                    (lmList[c[0]][0], lmList[c[0]][1]),
                    (lmList[c[1]][0], lmList[c[1]][1]),
                    (0, 255, 255),
                    2
                )

            # HAND LABEL
            cv2.putText(
                img,
                f"{handLabel}: {count_fingers}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    # =====================================
    # GESTURE TEXT
    # =====================================
    if totalFingers == 1:
        text = "hello arbaz"

    elif totalFingers == 2:
        text = "Yes ibrahim rashid"

    elif totalFingers == 3:
        text = "No arbaz"

    elif totalFingers == 4:
        text = "Good ibrahim"

    elif totalFingers == 5:
        text = "Bye arbaz"

    elif totalFingers == 6:
        text = "my name is mehvish"

    elif totalFingers == 7:
        text = "my name is Firdous Wani"

    elif totalFingers == 8:
        text = "my name is arbaz"

    elif totalFingers == 9:
        text = "ibrahim"

    elif totalFingers == 10:
        text = "hi arbaz ibrahim"

    # =====================================
    # BOTTOM PANEL
    # =====================================
    panel_height = 100

    cv2.rectangle(
        img,
        (0, HEIGHT - panel_height),
        (WIDTH, HEIGHT),
        (0, 0, 0),
        -1
    )

    # CENTER TEXT
    text_size = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        2
    )[0]

    text_x = (WIDTH - text_size[0]) // 2
    text_y = HEIGHT - 35

    cv2.putText(
        img,
        text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # TOP INFO
    cv2.putText(
        img,
        f"Total Fingers: {totalFingers}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.putText(
        img,
        "Press ESC to Exit",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # =====================================
    # SHOW WINDOW
    # =====================================
    cv2.imshow("SIGN LANGUAGE SYSTEM", img)

    # =====================================
    # EXIT KEY
    # =====================================
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

# =========================================
# RELEASE
# =========================================
cap.release()
cv2.destroyAllWindows()