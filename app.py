from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# --- THIS IS THE FIX ---
# Create the Flask application instance FIRST
app = Flask(__name__)
# --------------------

# Now you can load the model
model = load_model("pneumonia_model.h5")

# And NOW you can define the routes using 'app'
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    img_file = request.files['file']
    img_path = os.path.join('static/uploads', img_file.filename)
    img_file.save(img_path)

    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    
    prediction_prob = model.predict(x)[0][0]

    if prediction_prob > 0.5:
        result = "Pneumonia Detected 😷"
        confidence = f"{prediction_prob * 100:.2f}%"
        status = "pneumonia"
    else:
        result = "Normal 😊"
        confidence = f"{(1 - prediction_prob) * 100:.2f}%"
        status = "normal"

    return render_template('result.html', result=result, confidence=confidence, image_path=img_path, status=status)

if __name__ == '__main__':
    app.run(debug=True)