import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import time
from ultralytics import YOLO
import ctypes
from joblib import load

def play_audio(file_path):
    ctypes.windll.winmm.mciSendStringW(f"open {file_path} alias s1", None, 0, 0)
    ctypes.windll.winmm.mciSendStringW("play s1", None, 0, 0)

def stop_audio():
    ctypes.windll.winmm.mciSendStringW("stop s1", None, 0, 0)
    ctypes.windll.winmm.mciSendStringW("close s1", None, 0, 0)


def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


model = load("detectefatigue.pkl")
scaler = load("scale.pkl")

def predict_fatigue(frame):
    img = cv2.resize(frame, (64, 64))
    img = img.flatten().reshape(1, -1)
    img = scaler.transform(img)
    return model.predict(img)[0]

yolo = YOLO("yolov8n.pt")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))

EAR_THRESHOLD = 0.25
TIME_THRESHOLD = 3
audio_cooldown = 5

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

start_time = None
is_playing = False
last_audio_time = 0

fatigue_status = "NORMAL"
color = (0, 255, 0)
fatigue_score = 0

print("Appuie sur ESC pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    results = yolo(frame)

    for r in results:
        for box in r.boxes:

            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                face_roi = frame[y1:y2, x1:x2]
                if face_roi.size == 0:
                    continue

                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                faces = detector(gray)

                for face in faces:
                    shape = predictor(gray, face)

                    coords = np.array([
                        (p.x + x1, p.y + y1) for p in shape.parts()
                    ])

                    left_ear = eye_aspect_ratio(coords[LEFT_EYE])
                    right_ear = eye_aspect_ratio(coords[RIGHT_EYE])
                    ear = (left_ear + right_ear) / 2.0

                    # ================= FATIGUE LOGIC =================
                    if ear < EAR_THRESHOLD:
                        if start_time is None:
                            start_time = time.time()

                        fatigue_score += 1
                        fatigue_status = "FATIGUE"
                        color = (0, 0, 255)

                        if time.time() - start_time >= TIME_THRESHOLD:
                            cv2.putText(frame, "ALERT!", (50, 120),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                                        (0, 0, 255), 2)

                            if time.time() - last_audio_time > audio_cooldown:
                                if not is_playing:
                                    play_audio("audoi.mp3")
                                    is_playing = True
                                    last_audio_time = time.time()

                    else:
                        start_time = None
                        fatigue_score = max(0, fatigue_score - 1)

                        fatigue_status = "NORMAL"
                        color = (0, 255, 0)

                        if is_playing:
                            stop_audio()
                            is_playing = False

                   

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ================= UI DISPLAY =================
    cv2.putText(frame, f"Status: {fatigue_status}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"Score: {fatigue_score}", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Fatigue Detection System", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()