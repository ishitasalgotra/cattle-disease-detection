import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import tempfile

# Load trained model
model = load_model("cv/cv_model.h5")

# Class names
class_names = [
    "foot-and-mouth",
    "healthy",
    "lumpy"
]

IMG_SIZE = 224


def predict_image_disease(uploaded_file):

    # Save uploaded image temporarily
    temp_file = tempfile.NamedTemporaryFile(delete=False)

    temp_file.write(uploaded_file.read())

    img_path = temp_file.name

    # Load image
    img = image.load_img(
        img_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    # Convert to array
    img_array = image.img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction)

    return predicted_class, confidence