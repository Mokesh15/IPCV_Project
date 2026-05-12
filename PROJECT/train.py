import matplotlib
matplotlib.use('Agg')   # 🔥 disables GUI

import os
import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

dataset_path = "dataset"

faces = []
ids = []

# Load dataset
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

faces = np.array(faces)
ids = np.array(ids)

# ✅ Split into train & test
X_train, X_test, y_train, y_test = train_test_split(
    faces, ids, test_size=0.2, random_state=42
)

print("Training...")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(X_train, y_train)

print("Training completed ✅")

# ✅ Prediction
y_pred = []

for face in X_test:
    label, confidence = recognizer.predict(face)
    y_pred.append(label)

# ✅ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n", cm)

# Plot
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as image ✅")
