from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import joblib

# Load extracted features
X = np.load("X.npy")
y = np.load("y.npy")

# Train KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save model
joblib.dump(model, "gesture_model.pkl")

print("Model trained and saved!")