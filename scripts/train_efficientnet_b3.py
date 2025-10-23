
import os, json, math, itertools
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# Config
IMG_SIZE = 300
BATCH = 16
EPOCHS = 30
USE_FOCAL = True  # switch to False to use BCE + class weights
DATA_DIR = Path('data/raw/chest_xray')
MODEL_DIR = Path('models'); MODEL_DIR.mkdir(exist_ok=True, parents=True)
HIST_PATH = MODEL_DIR/'training_history.json'
BEST_PATH = MODEL_DIR/'best_model.keras'
CLASSES = ['NORMAL','PNEUMONIA']

# Mixed precision
from keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")

def make_datasets():
    def path_ds(split):
        ds_list = []
        for cls_idx, cls in enumerate(CLASSES):
            p = DATA_DIR/split/cls
            files = [str(x) for x in p.glob('*') if x.is_file()]
            ds = tf.data.Dataset.from_tensor_slices((files, [cls_idx]*len(files)))
            ds_list.append(ds)
        return ds_list

    def decode_and_resize(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        img = tf.cast(img, tf.float32) / 255.0
        return img, tf.cast(label, tf.int32)

    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.02, 0.02)
    ])

    def with_aug(img, label):
        return aug(img, training=True), label

    train = tf.data.Dataset.sample_from_datasets(path_ds('train'), stop_on_empty_dataset=True)
    val = tf.data.Dataset.sample_from_datasets(path_ds('val'), stop_on_empty_dataset=True)
    test = tf.data.Dataset.sample_from_datasets(path_ds('test'), stop_on_empty_dataset=True)

    train = train.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE).shuffle(2048).map(with_aug, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val = val.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    test = test.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    return train, val, test

def build_model():
    base = keras.applications.efficientnet.EfficientNetB3(
        include_top=False, weights='imagenet', input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    model = keras.Model(base.input, out)
    return model, base

def focal_loss(alpha=0.25, gamma=2.0):
    def _loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        # binary CE expects probs; y_pred is model sigmoid output
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_t = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
        fl = alpha_t * tf.pow(1.0 - p_t, gamma) * bce
        return tf.reduce_mean(fl)
    return _loss

def compile_model(model, lr=3e-4, use_focal=True):
    opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    loss = focal_loss() if use_focal else 'binary_crossentropy'
    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=[
            keras.metrics.AUC(name='auc'),
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
        ],
    )

def compute_class_weights(train_ds):
    # approximate from batches
    counts = {0:0,1:0}
    for _, y in train_ds.take(50):
        y = y.numpy()
        unique, cts = np.unique(y, return_counts=True)
        for u,c in zip(unique, cts):
            counts[int(u)] += int(c)
    total = counts[0]+counts[1]
    w0 = total/(2.0*counts[0]) if counts[0]>0 else 1.0
    w1 = total/(2.0*counts[1]) if counts[1]>0 else 1.0
    return {0:w0, 1:w1}

def plot_history(hist):
    import matplotlib.pyplot as plt
    fig1 = plt.figure()
    plt.plot(hist['loss'], label='loss')
    plt.plot(hist['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
    fig1.savefig('docs/screenshots/loss_curve.png', dpi=150)

    fig2 = plt.figure()
    plt.plot(hist['auc'], label='auc')
    plt.plot(hist['val_auc'], label='val_auc')
    plt.legend(); plt.title('AUC')
    fig2.savefig('docs/screenshots/auc_curve.png', dpi=150)

def evaluate_and_confusion(model, test_ds):
    y_true, y_pred = [], []
    for x, y in test_ds:
        p = model.predict(x, verbose=0).ravel()
        y_pred.extend((p>=0.5).astype(int).tolist())
        y_true.extend(y.numpy().tolist())
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    cm = confusion_matrix(y_true, y_pred)
    import seaborn as sns, matplotlib.pyplot as plt
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.tight_layout()
    plt.savefig('docs/screenshots/confusion_matrix.png', dpi=150)

if __name__ == "__main__":
    if not DATA_DIR.exists():
        raise SystemExit("Dataset not found. Please place Kaggle dataset under data/raw/chest_xray")

    train_ds, val_ds, test_ds = make_datasets()

    model, base = build_model()
    base.trainable = False
    compile_model(model, lr=3e-4)

    callbacks = [
        keras.callbacks.ModelCheckpoint(str(BEST_PATH), monitor='val_auc', mode='max', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
        keras.callbacks.CSVLogger('docs/screenshots/training_log.csv')
    ]

    class_weight = None
    if not USE_FOCAL:
        class_weight = compute_class_weights(train_ds)

    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weight)
    # save history
    with open(HIST_PATH, 'w') as f:
        json.dump(hist.history, f)
    plot_history(hist.history)

    # Fine-tune
    base.trainable = True
    # unfreeze last blocks (for B3, unfreeze last ~100 layers)
    for layer in base.layers[:-100]:
        layer.trainable = False
    compile_model(model, lr=1e-4)
    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weight)
    with open(HIST_PATH, 'w') as f:
        json.dump(hist2.history, f)
    plot_history(hist2.history)

    # Evaluate
    evaluate_and_confusion(model, test_ds)
    model.save(BEST_PATH)
    print("Saved best model to", BEST_PATH)
