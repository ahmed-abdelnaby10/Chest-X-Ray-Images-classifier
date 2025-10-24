import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")  # ensure keras uses TF backend

import json
from pathlib import Path
from typing import Tuple

import keras
from keras import layers
from keras.optimizers import Adam
from keras.metrics import AUC
import tensorflow as tf


# ======================
# Configuration
# ======================
DATA_DIR = Path("/content/dataset/chest_xray")   # has subdirs: train/val/test
OUT_DIR  = Path("/content/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH  = OUT_DIR / "best_efficientnet_b3_inference.keras"   # clean inference model (no aug)
LABELS_PATH = OUT_DIR / "labels.json"
HIST_PATH   = OUT_DIR / "training_history.json"

# EfficientNetB3 native input size is 300x300
IMG_SIZE: Tuple[int, int] = (300, 300)
BATCH_SIZE = 16
SEED = 1337

# Training schedule
EPOCHS_STAGE1 = 8      # train head with base frozen
EPOCHS_STAGE2 = 8      # fine-tune last N layers of base
PATIENCE      = 3      # EarlyStopping patience (on val_auc)

# Fixed class order you requested
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # -> 0 = NORMAL, 1 = PNEUMONIA (sigmoid predicts prob of index 1)

# (optional) class weights if you have imbalance
USE_CLASS_WEIGHTS = False
CLASS_WEIGHTS = {0: 1.0, 1: 1.0}


# ======================
# Data
# ======================
def make_datasets():
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
        label_mode="binary",
        class_names=CLASS_NAMES,  # lock mapping 0->NORMAL, 1->PNEUMONIA
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="binary",
        class_names=CLASS_NAMES,
    )
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR / "test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="binary",
        class_names=CLASS_NAMES,
    )

    # sanity check mapping
    assert train_ds.class_names == CLASS_NAMES, f"Unexpected class order: {train_ds.class_names}"
    print("Classes:", CLASS_NAMES)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
    val_ds   = val_ds.cache().prefetch(AUTOTUNE)
    test_ds  = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds


# ======================
# Models
# ======================
def build_classifier():
    """
    Returns the INFERENCE model (no augmentation inside).
    Sigmoid output = probability of class index 1 (PNEUMONIA).
    """
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="input_rgb")

    # EfficientNetB3 preprocessing
    preprocess = keras.applications.efficientnet.preprocess_input
    x = preprocess(inputs)

    base = keras.applications.EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SIZE + (3,),
        pooling=None,  # keep spatial; we'll do GAP
    )
    base.trainable = False  # stage 1: freeze base

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)  # slightly higher dropout for the larger model
    outputs = layers.Dense(1, activation="sigmoid", name="pred")(x)  # binary

    classifier = keras.Model(inputs, outputs, name="efficientnet_b3_classifier")
    return classifier, base


def build_training_wrapper(classifier):
    """
    Wraps the classifier with data augmentation for TRAINING ONLY.
    This wrapper is NOT saved; only the classifier is saved for inference.
    """
    aug = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="aug_input")
    x = aug(inputs)
    outputs = classifier(x)
    training_model = keras.Model(inputs, outputs, name="training_wrapper")
    return training_model


# ======================
# Train / Evaluate
# ======================
def compile_binary(model, lr: float):
    model.compile(
        optimizer=Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", AUC(name="auc")],
    )


def train(train_ds, val_ds):
    classifier, base = build_classifier()
    training_model = build_training_wrapper(classifier)

    ckpt_path = OUT_DIR / "tmp_best.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=PATIENCE, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(1, PATIENCE - 1), verbose=1
        ),
    ]

    # Stage 1: train head
    compile_binary(training_model, lr=1e-3)
    hist1 = training_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE1,
        callbacks=callbacks,
        class_weight=(CLASS_WEIGHTS if USE_CLASS_WEIGHTS else None),
        verbose=1,
    )

    # Stage 2: fine-tune top layers of base (keep BatchNorm frozen)
    N = 120  # EfficientNetB3 is deeper; unfreeze more top layers
    for layer in base.layers[-N:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    compile_binary(training_model, lr=1e-4)
    hist2 = training_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_STAGE2,
        callbacks=callbacks,
        class_weight=(CLASS_WEIGHTS if USE_CLASS_WEIGHTS else None),
        verbose=1,
    )

    # merge histories for saving
    history = {}
    for key in set(list(hist1.history.keys()) + list(hist2.history.keys())):
        history[key] = hist1.history.get(key, []) + hist2.history.get(key, [])

    return classifier, history


def evaluate_on_test(model, test_ds):
    # IMPORTANT: compile the classifier before evaluate()
    compile_binary(model, lr=1e-5)
    results = model.evaluate(test_ds, verbose=1)
    metrics = dict(zip(model.metrics_names, [float(x) for x in results]))
    print("Test metrics:", metrics)
    return metrics


# ======================
# Main
# ======================
def main():
    train_ds, val_ds, test_ds = make_datasets()

    # Save labels immediately (and use later in serving)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump({"class_names": CLASS_NAMES}, f, ensure_ascii=False)
    print(f"Saved labels to: {LABELS_PATH}")

    # Train
    classifier, history = train(train_ds, val_ds)

    # Save training history
    with open(HIST_PATH, "w") as f:
        json.dump(history, f)
    print(f"Saved training history to: {HIST_PATH}")

    # Evaluate the CLEAN classifier (no aug inside)
    print("\nEvaluating on test set with inference classifier...")
    _ = evaluate_on_test(classifier, test_ds)

    # Save inference model (loads cleanly in Keras 3 / TF 2.17 FastAPI)
    classifier.save(str(MODEL_PATH))
    print(f"Saved inference model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
