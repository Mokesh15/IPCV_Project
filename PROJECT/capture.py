import cv2
import os

dataset_path = "dataset"

# Create dataset folder if not exists
os.makedirs(dataset_path, exist_ok=True)

# 👉 Ask user name
name = input("Enter your name: ")

# 👉 Generate ID automatically
existing_ids = [int(f.replace("s", "")) for f in os.listdir(dataset_path) if f.startswith("s")]
user_id = max(existing_ids) + 1 if existing_ids else 1

print(f"Your ID is: {user_id}")

# 👉 Save name mapping
with open("names.txt", "a") as f:
    f.write(f"{user_id},{name}\n")

# Create folder
user_folder = f"{dataset_path}/s{user_id}"
os.makedirs(user_folder, exist_ok=True)

cam = cv2.VideoCapture(0)
faceCascade = cv2.CascadeClassifier("haarcascade.xml")

count = 0

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        count += 1

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        cv2.imwrite(f"{user_folder}/{count}.jpg", face)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, f"{name} {count}", (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Capturing Face", frame)

    if cv2.waitKey(1) == 27 or count >= 50:
        break

cam.release()
cv2.destroyAllWindows()

print("Capture completed ✅")
