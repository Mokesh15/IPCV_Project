import cv2
import os
import time
from datetime import datetime

# -------------------- LOAD NAMES --------------------
def load_names():
    names = {}
    if not os.path.exists("names.txt"):
        return names

    with open("names.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)
            if len(parts) != 2:
                continue
            try:
                label_id = int(parts[0].strip())
                label_name = parts[1].strip()
            except ValueError:
                continue
            if label_name:
                names[label_id] = label_name
    return names

names = load_names()

# -------------------- LOAD MODEL --------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

faceCascade = cv2.CascadeClassifier("haarcascade.xml")

# -------------------- ATTENDANCE --------------------
marked = set()

def markAttendance(name):
    with open("attendance.csv", "a") as f:
        now = datetime.now()
        f.write(f"{name},{now.strftime('%H:%M:%S')},{now.strftime('%d-%m-%Y')}\n")

# -------------------- CAMERA SETUP --------------------
cam = cv2.VideoCapture(0, cv2.CAP_MSMF)  # stable backend

# Reduce load (VERY IMPORTANT)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

time.sleep(2)  # camera warm-up

if not cam.isOpened():
    raise RuntimeError("Camera not accessible")

# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cam.read()

    if not ret:
        print("Camera failed. Retrying...")
        time.sleep(0.5)
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        id, confidence = recognizer.predict(face)

        print(id, confidence)  # debug

        # Lower confidence = better match
        if confidence < 70:
            name = names.get(id, "Unknown")

            if name not in marked:
                markAttendance(name)
                marked.add(name)

            label = f"{name} ({round(confidence,1)})"
        else:
            label = "Unknown"

        # Draw rectangle + label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    cv2.imshow("Face Recognition", frame)

    # Exit on ESC
    if cv2.waitKey(1) == 27:
        break

    time.sleep(0.03)  # 🔥 prevents camera crash

# -------------------- CLEANUP --------------------
cam.release()
cv2.destroyAllWindows()
