import cv2
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# -------------------------
# Load Dataset
# -------------------------

X = []
y = []

IMG_SIZE = 64

# OBJECT images
object_folder = "dataset/object"

for file in os.listdir(object_folder):

    path = os.path.join(object_folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    feature = img.flatten()

    X.append(feature)
    y.append(1)

# NO_OBJECT images
no_object_folder = "dataset/no_object"

for file in os.listdir(no_object_folder):

    path = os.path.join(no_object_folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    feature = img.flatten()

    X.append(feature)
    y.append(0)

X = np.array(X)
y = np.array(y)

print("Training Samples:", len(X))

# -------------------------
# Train Model
# -------------------------

model = KNeighborsClassifier(
    n_neighbors=3
)

model.fit(X, y)

# -------------------------
# Save Model
# -------------------------

joblib.dump(
    model,
    "object_model.pkl"
)

print("Model Saved Successfully")