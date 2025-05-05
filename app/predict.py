# import tensorflow as tf
# import numpy as np
# from PIL import Image
# import os

# model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'tumor_model.h5')
# model = tf.keras.models.load_model(model_path)

# class_names = ['glioma', 'meningioma', 'no tumor', 'pituitary']

# def predict_image(image_path):
#     img = Image.open(image_path).resize((224, 224))
#     img_array = np.array(img) / 255.0
#     if img_array.shape[-1] == 4:  # Remove alpha channel if present
#         img_array = img_array[..., :3]
#     img_array = np.expand_dims(img_array, axis=0)

#     predictions = model.predict(img_array)
#     result = class_names[np.argmax(predictions)]
#     return result

import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown  # NEW: for downloading from Google Drive

# Ensure 'model' directory exists
model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
os.makedirs(model_dir, exist_ok=True)

# Define the model path
model_path = os.path.join(model_dir, 'tumor_model.h5')

# Google Drive file ID (replace with your actual ID)
drive_file_id = '1rxeg1_vFI-yty4RQylXx6VUgC0JG70gz'  # 🔁 Replace this with actual ID
download_url = f'https://drive.google.com/uc?id={drive_file_id}'

# Download model if not present
if not os.path.exists(model_path):
    print("Model file not found. Downloading from Google Drive...")
    gdown.download(download_url, model_path, quiet=False)

# Load the model
model = tf.keras.models.load_model(model_path)

# Class labels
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
