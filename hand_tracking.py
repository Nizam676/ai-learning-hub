import cv2
import mediapipe as mp
import numpy as np
import pytesseract




pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(3, 1280) 

cap.set(4, 720)

mpHands = mp.solutions.hands
hands = mpHands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

xp, yp = 0, 0
canvas = None
drawColor = (0, 0, 255)

smoothening = 4
cx_prev, cy_prev = 0, 0

while True:
    success, img = cap.read()

    if not success:
        print("Camera not working")
        continue

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    h, w, c = img.shape

    # Toolbar
    cv2.rectangle(img, (0, 0), (1280, 80), (50, 50, 50), -1)

    cv2.rectangle(img, (20, 20), (120, 60), (0, 0, 255), -1)
    cv2.rectangle(img, (140, 20), (240, 60), (0, 255, 0), -1)
    cv2.rectangle(img, (260, 20), (360, 60), (255, 0, 0), -1)

    cv2.putText(img, "RED", (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)
    cv2.putText(img, "GREEN", (145, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0),2)
    cv2.putText(img, "BLUE", (275, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            x1 = int(handLms.landmark[8].x * w)
            y1 = int(handLms.landmark[8].y * h)

            cx = cx_prev + (x1 - cx_prev) // smoothening
            cy = cy_prev + (y1 - cy_prev) // smoothening

            cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)

            index_up = handLms.landmark[8].y < handLms.landmark[6].y
            middle_up = handLms.landmark[12].y < handLms.landmark[10].y
            ring_up = handLms.landmark[16].y < handLms.landmark[14].y
            pinky_up = handLms.landmark[20].y < handLms.landmark[18].y

            # Clear canvas
            if index_up and middle_up and ring_up and pinky_up:
                canvas = np.zeros_like(img)
                xp, yp = 0, 0

            # Color selection
            elif y1 < 80:

                xp, yp = 0, 0

                if 20 < x1 < 120:
                    drawColor = (0,0,255)

                elif 140 < x1 < 240:
                    drawColor = (0,255,0)

                elif 260 < x1 < 360:
                    drawColor = (255,0,0)

            # Eraser
            elif index_up and middle_up:
                cv2.circle(canvas, (cx, cy), 40, (0,0,0), -1)

            # Drawing
            elif index_up:

                if xp == 0 and yp == 0:
                    xp, yp = cx, cy

                cv2.line(canvas, (xp, yp), (cx, cy), drawColor, 7)

                xp, yp = cx, cy

            else:
                xp, yp = 0, 0

            cx_prev, cy_prev = cx, cy

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, inv)
    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("Air Draw", img)

    key = cv2.waitKey(1)

    if key == 27:
        break

    elif key == ord('c'):
        canvas = np.zeros_like(img)

    # OCR DETECTION
    elif key == ord('s'):

        print("S key pressed")

        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

        # Improve OCR accuracy
        _, thresh = cv2.threshold(gray_canvas, 150, 255, cv2.THRESH_BINARY)

        thresh = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        thresh = cv2.dilate(thresh, None, iterations=3)

        text = pytesseract.image_to_string(thresh, config='--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ')

        print("Detected Text:", text)

        cv2.imshow("OCR Input", thresh)

cap.release()
cv2.destroyAllWindows()