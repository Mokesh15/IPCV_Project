import cv2
import os
from datetime import datetime

# Load names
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

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

faceCascade = cv2.CascadeClassifier("haarcascade.xml")

marked = set()

def markAttendance(name):
    with open("attendance.csv", "a") as f:
        now = datetime.now()
        f.write(f"{name},{now.strftime('%H:%M:%S')},{now.strftime('%d-%m-%Y')}\n")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Failed to open camera. Check that the webcam is connected and not used by another app.")

while True:
    ret, frame = cam.read()
    if not ret:
        print("Warning: failed to read frame from camera. Stopping.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        id, confidence = recognizer.predict(face)

        print(id, confidence)  # debug

        if confidence < 90:
            name = names.get(id, "Unknown")

            if name not in marked:
                markAttendance(name)
                marked.add(name)

            label = f"{name} ({round(confidence,1)})"
        else:
            label = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, label, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()
