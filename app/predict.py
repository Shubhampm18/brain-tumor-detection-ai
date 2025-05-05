import tensorflow as tf
import numpy as np
from PIL import Image
import os

model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'tumor_model.h5')
model = tf.keras.models.load_model(model_path)

class_names = ['glioma', 'meningioma', 'no tumor', 'pituitary']

def predict_image(image_path):
    img = Image.open(image_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    if img_array.shape[-1] == 4:  # Remove alpha channel if present
        img_array = img_array[..., :3]
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    result = class_names[np.argmax(predictions)]
    return result
