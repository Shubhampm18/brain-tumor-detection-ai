import os
import numpy as np
import tensorflow as tf
from PIL import Image

from .predict import model, preprocess_image
from config import Config

HEATMAP_ALPHA = 0.45

# Small custom colormap (warm/inferno-like) so we don't need matplotlib.
_STOPS = np.array([
    [0.00, 0.0, 0.0, 0.0],
    [0.10, 0.35, 0.0, 0.35],
    [0.30, 0.60, 0.0, 0.45],
    [0.50, 0.85, 0.1, 0.25],
    [0.70, 1.0, 0.35, 0.05],
    [0.90, 1.0, 0.65, 0.0],
    [1.00, 1.0, 0.95, 0.55],
], dtype=np.float32)


def _flatten_layers(container):
    """Yield leaf layers only, descending into nested functional models."""
    for layer in container.layers:
        if isinstance(layer, tf.keras.Model):
            yield from _flatten_layers(layer)
        else:
            yield layer


def _get_target_layer():
    """Last convolutional layer of the model (works for nested models like VGG16/ResNet50)."""
    conv_layers = [l for l in _flatten_layers(model) if isinstance(l, tf.keras.layers.Conv2D)]
    if conv_layers:
        return conv_layers[-1]
    raise ValueError('No Conv2D layer found for Grad-CAM')


def _build_grad_model(target_layer):
    """Build a model that outputs [conv_activation, final_prediction].

    Handles nested functional models (VGG16, ResNet50) by using the sub-model's
    own graph for the convolutional backbone, then chaining the top-level
    classification layers after it. This preserves residual skip connections.
    """
    # Find the nested backbone model (e.g. 'resnet50' or 'vgg16')
    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            backbone = layer
            break
    if backbone is None:
        raise ValueError('No nested functional model found for Grad-CAM')

    # Locate the target layer inside the backbone
    target_in_backbone = None
    for layer in backbone.layers:
        if layer.name == target_layer.name:
            target_in_backbone = layer
            break
    if target_in_backbone is None:
        raise ValueError('Target layer %s not found in backbone' % target_layer.name)

    # Build backbone grad model: input -> [conv_activation, backbone_output]
    backbone_grad = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[target_in_backbone.output, backbone.output],
    )

    # Chain the top-level classification layers after the backbone
    inp = tf.keras.Input(shape=(224, 224, 3))
    conv_out, backbone_out = backbone_grad(inp)
    x = backbone_out
    for layer in model.layers:
        if layer is backbone:
            continue
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x)

    return tf.keras.Model(inp, [conv_out, x])


def _colormap(values):
    """Map a float array in [0, 1] to an RGB uint8 image via the LUT stops."""
    positions = _STOPS[:, 0]
    colors = _STOPS[:, 1:]
    flat = values.reshape(-1)
    rgb = np.stack([
        np.interp(flat, positions, colors[:, 0]),
        np.interp(flat, positions, colors[:, 1]),
        np.interp(flat, positions, colors[:, 2]),
    ], axis=-1)
    return (rgb * 255).astype(np.uint8).reshape(values.shape + (3,))


def generate_gradcam(image_path, base_name, img_array=None, upload_folder=None):
    """Compute a Grad-CAM heatmap for the predicted class and save the overlay.

    Returns the saved filename, or None on any failure (callers should
    degrade gracefully).
    """
    if upload_folder is None:
        upload_folder = Config.UPLOAD_FOLDER
    if img_array is None:
        img_array = preprocess_image(image_path)

    x = np.expand_dims(img_array, axis=0)
    x_tensor = tf.convert_to_tensor(x)

    conv_layer = _get_target_layer()
    grad_model = _build_grad_model(conv_layer)

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(x_tensor, training=False)
        class_idx = int(tf.argmax(predictions[0]))
        loss = predictions[0][class_idx]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_output[0]), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    heatmap_arr = heatmap.numpy()
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap_arr)).resize((224, 224), Image.LANCZOS)
    heatmap_arr = np.asarray(heatmap_img, dtype=np.float32) / 255.0

    colored = _colormap(heatmap_arr)
    base = np.array(Image.open(image_path).convert('RGB').resize((224, 224)))
    overlay = np.uint8((1 - HEATMAP_ALPHA) * base + HEATMAP_ALPHA * colored)

    out_name = 'gradcam_' + base_name
    out_path = os.path.join(upload_folder, out_name)
    Image.fromarray(overlay).save(out_path)
    return out_name
