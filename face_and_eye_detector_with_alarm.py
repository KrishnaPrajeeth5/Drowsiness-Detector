import cv2 as cv
import numpy as np
from collections import deque
import sys
import winsound

# Load cascades
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_eye.xml")

if face_cascade.empty() or eye_cascade.empty():
    print("Error loading cascades")
    sys.exit()

# Webcam
cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_AUTO_EXPOSURE, 0.001)  
cap.set(cv.CAP_PROP_EXPOSURE, 0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print("Webcam error")
    sys.exit()

# Eye logic
EYE_CLOSED_FRAMES = 3
DROWSY_FRAMES = 20

eye_closed_counter = 0
eyes_closed = False
alarm_on = False

prev_face_y = None
head_drop_counter = 0
HEAD_DROP_FRAMES = 25
HEAD_DROP_THRESHOLD = 20
head_drowsy = False

# Profiles
PROFILES = {
    "Close": {"scale_factor": 1.15, "min_neighbors": 6, "eye_neighbors": 12,
              "min_eye_pct": 0.12, "max_eye_pct": 0.42, "blur": (7, 7), "sharpen": False},
    "Medium": {"scale_factor": 1.08, "min_neighbors": 5, "eye_neighbors": 8,
               "min_eye_pct": 0.10, "max_eye_pct": 0.40, "blur": (5, 5), "sharpen": False},
    "Far": {"scale_factor": 1.05, "min_neighbors": 4, "eye_neighbors": 4,
            "min_eye_pct": 0.08, "max_eye_pct": 0.38, "blur": (3, 3), "sharpen": True}
}

def get_profile(face_w):
    if face_w >= 180:
        return "Close"
    elif face_w >= 100:
        return "Medium"
    return "Far"

def sharpen(img):
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv.filter2D(img, -1, kernel)

# Alarm
def play_alarm():
    winsound.PlaySound('fahhh_KcgAXfs.wav',
                       winsound.SND_FILENAME | winsound.SND_LOOP | winsound.SND_ASYNC)

def stop_alarm():
    winsound.PlaySound(None, winsound.SND_PURGE)

# Tracking
face_width_history = deque(maxlen=10)
current_profile = "Medium"

# Mouse tracking
mouse_x, mouse_y = 0, 0
def on_mouse(event, x, y, flags, param):
    global mouse_x, mouse_y
    mouse_x, mouse_y = x, y

cv.namedWindow("Detection")
cv.setMouseCallback("Detection", on_mouse)

# FPS
fps_start = cv.getTickCount()
frame_count = 0

# MAIN LOOP
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv.flip(frame, 1)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5,5), 0)
    gray = cv.createCLAHE(2.5, (8,8)).apply(gray)

    P = PROFILES[current_profile]

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=8,
        minSize=(80, 80),
        maxSize=(400, 400)
    )

    faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)

    if len(faces) > 0:
        faces = [faces[0]]

    # Profile update
    if len(faces) > 0:
        largest_w = max(w for (_,_,w,_) in faces)
        face_width_history.append(largest_w)

    if len(face_width_history) > 0:
        avg_w = sum(face_width_history) / len(face_width_history)
        new_profile = get_profile(avg_w)
        if new_profile != current_profile:
            current_profile = new_profile
            P = PROFILES[current_profile]

    eyes_detected = False
    head_drowsy = False

    # ✅ FIXED LOOP (ALL LOGIC INSIDE)
    for (x, y, w, h) in faces:

        # HEAD DETECTION
        face_center_y = y + h // 2

        if prev_face_y is not None:
            if face_center_y - prev_face_y > HEAD_DROP_THRESHOLD:
                head_drop_counter += 1
            else:
                head_drop_counter = 0
        else:
            head_drop_counter = 0

        prev_face_y = face_center_y

        if head_drop_counter >= HEAD_DROP_FRAMES:
            head_drowsy = True

        # EYE DETECTION
        roi_gray = gray[y:y+h//2, x:x+w]
        roi_color = frame[y:y+h//2, x:x+w]

        if P["sharpen"]:
            roi_gray = sharpen(roi_gray)
        roi_gray = cv.GaussianBlur(roi_gray, P["blur"], 0)

        min_eye = max(int(w * P["min_eye_pct"]), 8)
        max_eye = max(int(w * P["max_eye_pct"]), 20)

        eyes = eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.05,
            minNeighbors=P["eye_neighbors"],
            minSize=(min_eye, min_eye),
            maxSize=(max_eye, max_eye)
        )

        if len(eyes) > 0:
            eyes_detected = True

        for (ex, ey, ew, eh) in eyes:
            cv.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0,255,0), 2)

    # ✅ FIXED LOGIC (removed duplicate)
    if len(faces) > 0:
        if not eyes_detected:
            eye_closed_counter += 1
        else:
            eye_closed_counter = 0
            eyes_closed = False
            alarm_on = False
            stop_alarm()

        if eye_closed_counter >= DROWSY_FRAMES or head_drowsy:
            if not alarm_on:
                alarm_on = True
                play_alarm()
            eyes_closed = True

    else:
        eye_closed_counter = 0
        eyes_closed = False
        alarm_on = False
        stop_alarm()

    # Cursor indicator
    color = (0,0,255) if eyes_closed else (0,255,0)
    symbol = "X" if eyes_closed else "O"

    cv.circle(frame, (mouse_x, mouse_y), 18, color, -1)
    cv.putText(frame, symbol, (mouse_x-7, mouse_y+6),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # Warning
    if eyes_closed:
        cv.rectangle(frame, (0,0), (2000,40), (0,0,180), -1)
        cv.putText(frame, "EYES CLOSED",
                   (10,30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    if eye_closed_counter >= DROWSY_FRAMES or head_drowsy:
        cv.putText(frame, "DROWSINESS ALERT!",
                   (450, 350), cv.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    # FPS
    frame_count += 1
    elapsed = (cv.getTickCount() - fps_start) / cv.getTickFrequency()
    fps = frame_count / elapsed if elapsed > 0 else 0

    cv.putText(frame, f"FPS: {fps:.1f}", (10,60),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv.putText(frame, f"Faces: {len(faces)}", (10,90),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,100,0), 2)
    cv.putText(frame, f"Profile: {current_profile}", (10,120),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,200), 2)

    cv.imshow("Detection", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()