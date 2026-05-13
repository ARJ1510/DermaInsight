import json
import os
import random

import numpy as np
from PIL import Image

from config import Config

# Global model reference
_model = None
_demo_mode = True


def init_model(app):
    """Initialize the ML model at app startup."""
    global _model, _demo_mode

    model_path = app.config.get("MODEL_PATH", Config.MODEL_PATH)

    if os.path.exists(model_path):
        try:
            import tensorflow as tf
            # Handle custom loss functions (e.g., FocalLoss from training)
            _model = tf.keras.models.load_model(model_path, compile=False)
            _model.compile(
                optimizer="adam",
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )
            _demo_mode = False
            app.logger.info(f"Loaded trained model from {model_path}")
        except Exception as e:
            app.logger.warning(f"Failed to load model: {e}. Running in demo mode.")
            _demo_mode = True
    else:
        app.logger.info("No trained model found. Running in demo mode.")
        _demo_mode = True


def preprocess_image(image_path):
    
    img = Image.open(image_path).convert("RGB")
    img = img.resize((260, 260), Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  
    return img_array


def predict(image_path):
    
    if _demo_mode:
        return _demo_predict(image_path)

    img = Image.open(image_path).convert("RGB")
    img = img.resize((260, 260), Image.LANCZOS)
    base_arr = np.array(img, dtype=np.float32)

    # Create 6 augmented versions for TTA
    augmented = [
        base_arr,                          # Original
        np.fliplr(base_arr),               # Horizontal flip
        np.flipud(base_arr),               # Vertical flip
        np.rot90(base_arr, k=1),           # 90° rotation
        np.rot90(base_arr, k=2),           # 180° rotation
        np.rot90(base_arr, k=3),           # 270° rotation
    ]

    # Predict on all augmented versions
    batch = np.stack(augmented, axis=0)
    all_preds = _model.predict(batch, verbose=0)

    # Average the predictions across augmentations
    predictions = np.mean(all_preds, axis=0)

    class_names = Config.CLASS_NAMES
    all_pred_dict = {name: float(prob) for name, prob in zip(class_names, predictions)}

    top_idx = int(np.argmax(predictions))
    top_class = class_names[top_idx]
    top_confidence = float(predictions[top_idx])

    return {
        "prediction": top_class,
        "confidence": top_confidence,
        "all_predictions": all_pred_dict,
        "demo_mode": False,
    }

def _demo_predict(image_path):
    
    try:
        file_size = os.path.getsize(image_path)
        random.seed(file_size)
    except Exception:
        random.seed(42)

    class_names = Config.CLASS_NAMES

    # Weighted random — nevi and benign keratosis are most common
    weights = [0.05, 0.10, 0.15, 0.05, 0.10, 0.45, 0.10]  # akiec, bcc, bkl, df, mel, nv, vasc

    # Generate a realistic probability distribution
    raw = [w * random.uniform(0.5, 1.5) for w in weights]

    # Pick a "winner" using weighted selection
    top_idx = random.choices(range(len(class_names)), weights=weights, k=1)[0]

    # Boost the winner's score
    raw[top_idx] *= random.uniform(2.5, 5.0)

    # Normalize to sum to 1
    total = sum(raw)
    probs = [r / total for r in raw]

    all_preds = {name: round(prob, 4) for name, prob in zip(class_names, probs)}

    top_class = class_names[top_idx]
    top_confidence = probs[top_idx]

    # Reset random seed
    random.seed()

    return {
        "prediction": top_class,
        "confidence": round(top_confidence, 4),
        "all_predictions": all_preds,
        "demo_mode": True,
    }


def is_demo_mode():
    """Return whether the model is running in demo mode."""
    return _demo_mode


# ── Grad-CAM Visualization ──

def _jet_colormap(gray):
    """Apply a JET-like colormap to a grayscale numpy array (0-255)."""
    normalized = gray.astype(np.float32) / 255.0
    r = np.clip(1.5 - np.abs(normalized * 4 - 3), 0, 1)
    g = np.clip(1.5 - np.abs(normalized * 4 - 2), 0, 1)
    b = np.clip(1.5 - np.abs(normalized * 4 - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def generate_gradcam(image_path, save_path):
    """Generate a Grad-CAM heatmap overlay and save to save_path.

    Returns the save_path on success, or None if Grad-CAM cannot be generated
    (e.g. in demo mode or if the model architecture doesn't support it).
    """
    if _demo_mode or _model is None:
        return None

    try:
        import tensorflow as tf

        # Load and preprocess
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((260, 260), Image.LANCZOS)
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        # Find the last Conv2D layer by traversing all layers (including nested)
        last_conv_layer_name = None

        def _find_last_conv(model):
            nonlocal last_conv_layer_name
            for layer in model.layers:
                if isinstance(layer, tf.keras.Model):
                    _find_last_conv(layer)
                elif isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer_name = layer.name

        _find_last_conv(_model)

        if last_conv_layer_name is None:
            return None

        # Find the base model (EfficientNet) to get its conv output
        base_model = None
        for layer in _model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break

        if base_model is None:
            return None

        # Build a sub-model from the base model that outputs the last conv layer
        last_conv_layer = base_model.get_layer(last_conv_layer_name)
        conv_output_model = tf.keras.Model(
            inputs=base_model.input,
            outputs=last_conv_layer.output,
        )

        # Forward pass through base model to get conv outputs
        img_tensor = tf.constant(img_batch)

        with tf.GradientTape() as tape:
            
            conv_outputs = conv_output_model(img_tensor)
            tape.watch(conv_outputs)

            # Now get full model predictions
            predictions = _model(img_tensor)
            predicted_class = tf.argmax(predictions[0])
            class_score = predictions[0, predicted_class]

        # Compute gradients of the predicted class w.r.t. conv feature maps
        grads = tape.gradient(class_score, conv_outputs)

        if grads is None:
            # Gradients couldn't flow - try alternative approach
            # Use the full model prediction directly
            with tf.GradientTape() as tape2:
                tape2.watch(img_tensor)
                predictions = _model(img_tensor)
                predicted_class = tf.argmax(predictions[0])
                class_score = predictions[0, predicted_class]
            grads = tape2.gradient(class_score, img_tensor)
            if grads is None:
                return None
            # Use input gradients as a simple saliency map
            saliency = tf.reduce_max(tf.abs(grads[0]), axis=-1)
            saliency = saliency / (tf.reduce_max(saliency) + 1e-8)
            cam = saliency.numpy()
        else:
            # Global average pool gradients -> channel importance weights
            weights = tf.reduce_mean(grads, axis=(1, 2))

            # Weighted combination of feature maps
            cam = tf.reduce_sum(conv_outputs[0] * weights[0], axis=-1)
            cam = tf.nn.relu(cam)
            cam_max = tf.reduce_max(cam)
            if cam_max > 0:
                cam = cam / cam_max
            cam = cam.numpy()

        # Resize heatmap to match image dimensions
        heatmap = Image.fromarray(np.uint8(cam * 255))
        heatmap = heatmap.resize((260, 260), Image.LANCZOS)
        heatmap_array = np.array(heatmap)

        # Apply JET colormap
        heatmap_colored = _jet_colormap(heatmap_array)
        heatmap_rgb = np.uint8(heatmap_colored * 255)

        # Blend with original image (40% heatmap, 60% original)
        original_array = np.array(img_resized, dtype=np.float32)
        overlay = (original_array * 0.6 + heatmap_rgb.astype(np.float32) * 0.4)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        # Save the overlay image
        result = Image.fromarray(overlay)
        result.save(save_path, quality=90)
        return save_path

    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("Grad-CAM generation failed: %s", e)
        return None

