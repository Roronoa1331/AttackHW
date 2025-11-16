# -*- coding: utf-8 -*-
"""
FGSM attack adapted to your saved Xception transfer model and folder layout.
Saves adversarial images in the same folder as originals (prefixed with adv_),
and writes fgsm_result.csv and attack_summary.txt into that folder.
Auto-detects preprocessing (Xception [-1,1] vs /255 [0,1]) and loss type (binary vs categorical).
"""

import os
import numpy as np
from PIL import Image
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess

# ---------- CONFIG ---------- (edit paths / epsilon as needed)
IMAGE_DIR = "./dataset/images"    
MODEL_CANDIDATES = [
    "./xception_transfer_model.h5",
    os.path.join(IMAGE_DIR, "xception_transfer_model.h5"),
    "./models/xception_transfer_model.h5"
]
EPSILON = 0.05  
CSV_OUT = os.path.join(IMAGE_DIR, "fgsm_result.csv")
SUMMARY_OUT = os.path.join(IMAGE_DIR, "attack_summary.txt")
PROBE_IMAGES = 20   
TARGET_SIZE = (299, 299) 
# ----------------------------

def find_model_path():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    for f in os.listdir("."):
        if f.endswith(".h5"):
            return os.path.join(".", f)
    raise FileNotFoundError("Could not find model. Checked: " + ", ".join(MODEL_CANDIDATES))

def list_images():
    if not os.path.exists(IMAGE_DIR):
        raise FileNotFoundError(f"Image dir not found: {IMAGE_DIR}")
    imgs = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if len(imgs) == 0:
        raise RuntimeError("No images found in " + IMAGE_DIR)
    return sorted(imgs)

def load_image_raw(path, target_size=TARGET_SIZE):
    img = Image.open(path).convert("RGB").resize(target_size, Image.BICUBIC)
    arr = np.array(img)   
    return arr

def preprocess_option_xception(arr):
    x = np.expand_dims(arr.astype("float32"), 0)
    return xception_preprocess(x)   

def preprocess_option_01(arr):
    x = np.expand_dims(arr.astype("float32") / 255.0, 0)  
    return x

def deprocess_from_option(x_preprocessed, mode):
    if mode == "xception":
        img = (x_preprocessed + 1.0) * 127.5
    else:
        img = x_preprocessed * 255.0
    img = np.clip(img, 0, 255).astype("uint8")
    return img[0]

@tf.function
def compute_gradients_binary(model, x, y):
    with tf.GradientTape() as tape:
        tape.watch(x)
        pred = model(x, training=False)
        loss = tf.keras.losses.binary_crossentropy(y, pred)
    grad = tape.gradient(loss, x)
    return grad

@tf.function
def compute_gradients_categorical(model, x, y):
    with tf.GradientTape() as tape:
        tape.watch(x)
        pred = model(x, training=False)
        loss = tf.keras.losses.categorical_crossentropy(y, pred)
    grad = tape.gradient(loss, x)
    return grad

def auto_detect_preprocess_and_loss(model, sample_paths):
    """
    Try both preprocessings on a sample of images and choose the one that produces
    non-zero gradients / some attack effect. Returns tuple (mode, loss_type)
      mode in {"xception", "01"}
      loss_type in {"binary", "categorical"}
    """
    print("Probing to detect preprocessing and loss type (this may take a few seconds)...")
    modes = ["xception", "01"]
    loss_types = ["binary", "categorical"]
    scores = {}
    for mode in modes:
        for loss_type in loss_types:
            grad_norms = []
            adv_changes = 0
            checked = 0
            for p in sample_paths:
                arr = load_image_raw(p)
                if mode == "xception":
                    x = tf.convert_to_tensor(preprocess_option_xception(arr), dtype=tf.float32)
                else:
                    x = tf.convert_to_tensor(preprocess_option_01(arr), dtype=tf.float32)
                pred = model(x, training=False).numpy()
                try:
                    if loss_type == "binary":
                        if model.output_shape[-1] != 1:
                            grad_norms.append(0.0)
                            checked += 1
                            continue
                        orig_class = int(pred[0][0] >= 0.5)
                        y = tf.convert_to_tensor(np.array([[orig_class]], dtype="float32"))
                        grad = compute_gradients_binary(model, x, y)
                    else:
                        if model.output_shape[-1] == 1:
                            grad_norms.append(0.0)
                            checked += 1
                            continue
                        orig_class = int(np.argmax(pred, axis=-1)[0])
                        numc = model.output_shape[-1]
                        onehot = np.zeros((1, numc), dtype="float32"); onehot[0, orig_class] = 1.0
                        y = tf.convert_to_tensor(onehot)
                        grad = compute_gradients_categorical(model, x, y)
                except Exception as e:
                    grad = None

                if grad is None:
                    grad_norms.append(0.0)
                else:
                    gn = float(tf.norm(grad).numpy())
                    grad_norms.append(gn)
                    signed = tf.sign(grad)
                    adv = x + (EPSILON * signed)
                    if mode == "xception":
                        adv = tf.clip_by_value(adv, -1.0, 1.0)
                    else:
                        adv = tf.clip_by_value(adv, 0.0, 1.0)
                    pred_adv = model(adv, training=False).numpy()
                    if loss_type == "binary":
                        adv_cls = int(pred_adv[0][0] >= 0.5)
                        orig_cls = int(pred[0][0] >= 0.5)
                        if adv_cls != orig_cls:
                            adv_changes += 1
                    else:
                        adv_cls = int(np.argmax(pred_adv, axis=-1)[0])
                        orig_cls = int(np.argmax(pred, axis=-1)[0])
                        if adv_cls != orig_cls:
                            adv_changes += 1
                checked += 1
                if checked >= PROBE_IMAGES:
                    break
            avg_grad = np.mean(grad_norms) if len(grad_norms) > 0 else 0.0
            scores[(mode, loss_type)] = (avg_grad, adv_changes)
            print(f"Probe mode={mode}, loss={loss_type}: avg_grad_norm={avg_grad:.6f}, adv_changes={adv_changes}/{checked}")
    best = None
    best_metric = (-1.0, -1.0)
    for k, v in scores.items():
        metric = (v[1], v[0])
        if metric > best_metric:
            best_metric = metric
            best = k
    print(f"Selected preprocessing mode={best[0]}, loss_type={best[1]} (adv_changes={best_metric[0]}, avg_grad={best_metric[1]:.6f})")
    return best[0], best[1]

def run_attack():
    model_path = find_model_path()
    print("Loading model from:", model_path)
    model = tf.keras.models.load_model(model_path)
    imgs = list_images()
    img_paths = [os.path.join(IMAGE_DIR, f) for f in imgs]
    sample_paths = img_paths[:min(len(img_paths), PROBE_IMAGES)]
    mode, loss_type = auto_detect_preprocess_and_loss(model, sample_paths)

    results = []
    total = 0
    success_count = 0

    for fname in imgs:
        total += 1
        path = os.path.join(IMAGE_DIR, fname)
        arr_raw = load_image_raw(path)

        if mode == "xception":
            x = preprocess_option_xception(arr_raw)
        else:
            x = preprocess_option_01(arr_raw)

        x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)

        try:
            if loss_type == "binary":
                pred = model(x_tensor, training=False).numpy()
                orig_prob = float(pred[0][0])
                orig_class = int(orig_prob >= 0.5)
                y = tf.convert_to_tensor(np.array([[orig_class]], dtype="float32"))
                grad = compute_gradients_binary(model, x_tensor, y)
            else:
                pred = model(x_tensor, training=False).numpy()
                orig_prob = float(np.max(pred))
                orig_class = int(np.argmax(pred, axis=-1)[0])
                numc = model.output_shape[-1]
                onehot = np.zeros((1, numc), dtype="float32"); onehot[0, orig_class] = 1.0
                y = tf.convert_to_tensor(onehot)
                grad = compute_gradients_categorical(model, x_tensor, y)
        except Exception as e:
            grad = None

        if grad is None:
            signed = tf.zeros_like(x_tensor)
        else:
            signed = tf.sign(grad)

        adv = x_tensor + EPSILON * signed
        if mode == "xception":
            adv = tf.clip_by_value(adv, -1.0, 1.0)
        else:
            adv = tf.clip_by_value(adv, 0.0, 1.0)

        adv_np = adv.numpy()
        pred_adv = model(adv, training=False).numpy()

        if loss_type == "binary":
            adv_prob = float(pred_adv[0][0])
            adv_class = int(adv_prob >= 0.5)
        else:
            adv_prob = float(np.max(pred_adv))
            adv_class = int(np.argmax(pred_adv, axis=-1)[0])

        success = int(adv_class != orig_class)
        if success:
            success_count += 1

        adv_img_uint8 = deprocess_from_option(adv_np, "xception" if mode == "xception" else "01")
        adv_save = os.path.join(IMAGE_DIR, f"adv_{fname}")
        try:
            Image.fromarray(adv_img_uint8).save(adv_save)
        except Exception as e:
            Image.fromarray(np.uint8(adv_img_uint8)).save(adv_save)

        results.append({
            "filename": fname,
            "orig_class": int(orig_class),
            "orig_prob": float(orig_prob),
            "adv_class": int(adv_class),
            "adv_prob": float(adv_prob),
            "success": int(success)
        })

        print(f"[{total}/{len(imgs)}] {fname} : {orig_class} ({orig_prob:.3f}) -> {adv_class} ({adv_prob:.3f})  {'SUCCESS' if success else 'FAIL'}")

    df = pd.DataFrame(results)
    df.to_csv(CSV_OUT, index=False)
    with open(SUMMARY_OUT, "w") as f:
        f.write("FGSM Attack Summary\n")
        f.write("===================\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Image folder: {IMAGE_DIR}\n")
        f.write(f"Epsilon: {EPSILON}\n")
        f.write(f"Preprocessing mode: {mode}\n")
        f.write(f"Loss type: {loss_type}\n")
        f.write(f"Total images: {len(imgs)}\n")
        f.write(f"Successful attacks: {success_count}\n")
        f.write(f"Success rate: {success_count/len(imgs):.4f}\n")

    print("\nFinished. CSV saved to:", CSV_OUT)
    print("Summary saved to:", SUMMARY_OUT)
    print(f"Total: {len(imgs)}, Successes: {success_count}, Rate: {success_count/len(imgs):.4f}")

if __name__ == "__main__":
    run_attack()
