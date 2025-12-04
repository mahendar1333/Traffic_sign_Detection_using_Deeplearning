import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from sklearn.metrics import confusion_matrix

# -----------------------------
# TensorFlow Keras Setup
# -----------------------------
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
layers = tf.keras.layers
models = tf.keras.models

# -----------------------------
# Dataset Path & Hyperparameters
# -----------------------------
dataset_path = "data"
img_size = 128
batch_size = 32
epochs = 10

# -----------------------------
# Data Augmentation + Generators
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1/255.,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False   # Required for confusion matrix
)

class_names = list(train_data.class_indices.keys())

# -----------------------------
# Model Definition
# -----------------------------
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(5, activation='softmax')  # 5 classes
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs
)

# -----------------------------
# Save Model
# -----------------------------
os.makedirs("model", exist_ok=True)
model.save("model/traffic_sign_model.h5")
print("\n Model saved successfully at model/traffic_sign_model.h5")

# -----------------------------
# Training Graphs (Accuracy/Loss)
# -----------------------------
plt.figure(figsize=(14, 5))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_plots.png")
plt.show()
print(" Saved: training_plots.png")

# -----------------------------
# Confusion Matrix
# -----------------------------
# Predictions
val_preds = model.predict(val_data)
y_pred = np.argmax(val_preds, axis=1)

# True labels
y_true = val_data.classes

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Save CM values as CSV
cm_df = pd.DataFrame(cm, columns=class_names, index=class_names)
cm_df.to_csv("confusion_matrix_values.csv")

# Plot CM
plt.figure(figsize=(9, 6))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.savefig("confusion_matrix.png")
plt.show()

print(" Saved: confusion_matrix.png")
print(" Saved: confusion_matrix_values.csv")

# -----------------------------
# Save Epoch Metrics (Accuracy/Loss per epoch)
# -----------------------------
metrics_df = pd.DataFrame({
    "epoch": list(range(1, epochs + 1)),
    "train_accuracy": history.history["accuracy"],
    "val_accuracy": history.history["val_accuracy"],
    "train_loss": history.history["loss"],
    "val_loss": history.history["val_loss"]
})

metrics_df.to_csv("epoch_metrics.csv", index=False)
print(" Saved: epoch_metrics.csv")

# -----------------------------
# Print Epoch Accuracy Summary
# -----------------------------
print("\n Epoch-wise Accuracy & Loss:")
for i in range(epochs):
    print(
        f"Epoch {i+1}: "
        f"Train Acc = {history.history['accuracy'][i]:.4f}, "
        f"Val Acc = {history.history['val_accuracy'][i]:.4f}, "
        f"Train Loss = {history.history['loss'][i]:.4f}, "
        f"Val Loss = {history.history['val_loss'][i]:.4f}"
    )
print("\n Training complete!")