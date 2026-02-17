from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json

app = Flask(__name__)

MODEL_PATH = "../model/fruit_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Load SAME class order used during training
with open("../model/class_names.json", "r") as f:
    class_names = json.load(f)


def simplify_label(label):
    """
    Convert fine-grained Fruits-360 label
    into main fruit name.
    Example: 'Banana Lady Finger' → 'Banana'
    """
    return label.split()[0]


def predict_image(img_path):
    # Load and preprocess image
    img = Image.open(img_path).convert("RGB").resize((100, 100))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)

    # Get fine label and simplify it
    fine_label = class_names[predicted_index]
    main_label = simplify_label(fine_label)

    # Confidence score
    confidence = float(np.max(prediction)) * 100

    return main_label, round(confidence, 2)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            image_path = os.path.join("static", file.filename)
            file.save(image_path)

            prediction, confidence = predict_image(image_path)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )


if __name__ == "__main__":
    app.run(debug=True)
