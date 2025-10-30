import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Load collected data
X = np.load("X.npy")   # features (hand landmarks)
y = np.load("y.npy")   # labels

# Convert labels to one-hot
num_classes = len(np.unique(y))
y = keras.utils.to_categorical(y, num_classes)

# Define model
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X, y, epochs=20, batch_size=32, validation_split=0.2)

# Save model
model.save("model.h5")

print("✅ Model trained and saved as model.h5")
