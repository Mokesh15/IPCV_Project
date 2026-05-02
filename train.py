import os
import cv2
import numpy as np

dataset_path = "dataset"

faces = []
ids = []

for folder in os.listdir(dataset_path):

    if not folder.startswith("s"):
        continue

    id = int(folder.replace("s", ""))
    folder_path = os.path.join(dataset_path, folder)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (200, 200))

        faces.append(img)
        ids.append(id)

print("Training...")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(ids))
recognizer.save("trainer.yml")

print("Training completed ✅")
