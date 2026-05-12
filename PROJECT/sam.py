import cv2
import os

# -------------------- LOAD NAMES --------------------
def load_names():
    names = {}
    if not os.path.exists("names.txt"):
        return names

    with open("names.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",", 1)
            if len(parts) == 2:
                try:
                    names[int(parts[0])] = parts[1]
                except:
                    pass
    return names

names = load_names()

# -------------------- LOAD MODEL --------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

faceCascade = cv2.CascadeClassifier("haarcascade.xml")

# -------------------- LOAD IMAGE --------------------
image_path = input("Enter image path: ")

if not os.path.exists(image_path):
    print("Image not found!")
    exit()

img = cv2.imread(image_path)

if img is None:
    print("Error loading image!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -------------------- DETECT FACES --------------------
faces = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.2,
    minNeighbors=5,
    minSize=(100, 100)
)

print(f"Detected {len(faces)} face(s)")

# -------------------- RECOGNITION --------------------
for (x, y, w, h) in faces:
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (200, 200))

    id, confidence = recognizer.predict(face)

    if confidence < 70:
        name = names.get(id, "Unknown")
        label = f"{name} ({round(confidence,1)})"
    else:
        label = "Unknown"

    # Draw box + label
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
    cv2.putText(
        img,
        label,
        (x, y-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

# -------------------- SAVE OUTPUT --------------------
output_path = "output_result.jpg"
cv2.imwrite(output_path, img)

print(f"Output saved as: {output_path}")

# -------------------- DISPLAY --------------------
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
