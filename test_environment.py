import tensorflow as tf
import numpy as np

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)

# Create a small CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),

    tf.keras.layers.Conv2D(
        16, 3, activation="relu"
    ),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        6, activation="softmax"
    )
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Generate dummy images
x = np.random.random(
    (2, 224, 224, 3)
).astype("float32")

y = np.array([0, 1])

# Test training
result = model.train_on_batch(x, y)

print("CNN training test:", result)

print("Environment is ready!")