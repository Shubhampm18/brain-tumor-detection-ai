import os
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'tumor_model_mri.h5')

class_names = ['glioma', 'meningioma', 'no tumor', 'pituitary']

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        'Model file not found at %s. Place the trained model at that path before running the app.' % MODEL_PATH
    )

model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    """Load an image as the model expects it: RGB, 224x224, scaled to [0, 1]."""
    img = Image.open(image_path).convert('RGB').resize((224, 224))
    img_array = np.array(img) / 255.0
    return img_array.astype(np.float32)


def predict_image(image_path):
    """Return (class_name, confidence_percent, preprocessed_image)."""
    img_array = preprocess_image(image_path)
    x = np.expand_dims(img_array, axis=0)
    predictions = model.predict(x, verbose=0)
    class_idx = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]) * 100)
    return class_names[class_idx], confidence, img_array
