import numpy as np
import tensorflow as tf
load_model = tf.keras.models.load_model

from PIL import Image
from labels import labels

model = load_model("model/traffic_sign_model.h5")
img_size = 128

def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_size, img_size))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    class_label = labels[class_index]
    confidence = np.max(prediction) * 100

    return class_label, round(confidence, 2)

# Testing
if __name__ == "__main__":
    img = "test.jpg"
    label, conf = predict_image(img)
    print(f"Prediction: {label} ({conf}%)")
