import cv2
import mediapipe as mp
import numpy as np

# Initialize Mediapipe Hand solution
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Capture webcam
cap = cv2.VideoCapture(0)

# Variables
canvas = None
draw_color = (0, 0, 255)  # Default: red
brush_thickness = 8
eraser_thickness = 50
mode = "DRAW"

# Previous point
xp, yp = 0, 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, c = img.shape

    # Initialize canvas
    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    # Convert to RGB for Mediapipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            # Draw hand landmarks
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            # Get tips: index (8), middle (12), thumb (4)
            x1, y1 = lm_list[8]
            x2, y2 = lm_list[12]
            xt, yt = lm_list[4]

            # Fingers up check (y-coordinate smaller = finger up)
            fingers = []
            for tip_id in [8, 12, 16, 20]:
                fingers.append(lm_list[tip_id][1] < lm_list[tip_id - 2][1])
            thumb_up = lm_list[4][0] > lm_list[3][0]

            # Mode selection
            if fingers[1] and not fingers[2]:
                mode = "DRAW"
            elif fingers[1] and fingers[2]:
                mode = "ERASE"

            # Clear gesture (thumb + index close)
            if abs(x1 - xt) < 40 and abs(y1 - yt) < 40:
                canvas = np.zeros((h, w, 3), np.uint8)

            # Drawing
            if mode == "DRAW" and fingers[1] and not fingers[2]:
                cv2.circle(img, (x1, y1), 10, draw_color, cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
                xp, yp = x1, y1

            elif mode == "ERASE" and fingers[1] and fingers[2]:
                cv2.circle(img, (x1, y1), 30, (0, 0, 0), cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(canvas, (xp, yp), (x1, y1), (0, 0, 0), eraser_thickness)
                xp, yp = x1, y1
            else:
                xp, yp = 0, 0

            # Display mode
            cv2.putText(img, f"Mode: {mode}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (255, 255, 255), 3, cv2.LINE_AA)

    # Merge canvas with webcam feed
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img, img_inv)
    img = cv2.bitwise_or(img, canvas)

    # Show windows
    cv2.imshow("Virtual Paint Brush", img)
    cv2.imshow("Canvas", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    elif key == ord('r'):
        draw_color = (0, 0, 255)
    elif key == ord('g'):
        draw_color = (0, 255, 0)
    elif key == ord('b'):
        draw_color = (255, 0, 0)
    elif key == ord('y'):
        draw_color = (0, 255, 255)

cap.release()
cv2.destroyAllWindows()