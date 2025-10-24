import tensorflow as tf
import json
from pathlib import Path
from keras import layers

DATA_DIR = Path("/content/dataset/chest_xray")
MODELS_DIR = Path("/content/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "best_model.keras"
LABELS_PATH = MODELS_DIR / "labels.json"
HIST_PATH = MODELS_DIR /'training_history.json'

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 1337
EPOCHS = 16

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)

from sklearn.metrics import classification_report, confusion_matrix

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
    print(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    import seaborn as sns, matplotlib.pyplot as plt
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.tight_layout()
    plt.savefig('docs/screenshots/confusion_matrix.png', dpi=150)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ]
)

base = tf.keras.applications.MobileNetV2(
    include_top=False, # Exclude output layer of MobileNetV2 NN we will replace it with our layer (Dense(1, sigmoid))
    weights="imagenet", # Fetch saved weights trainned on ImageNet to save time
    input_shape=IMG_SIZE + (3,), # To add the RGB to images
)

base.trainable = False
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))

x = data_augmentation(inputs) # apply augmentation on input data
x = tf.keras.applications.mobilenet_v2.preprocess_input(x) # Do preprocessing on data same as in mobileNet to save accuracy
x = base(x, training=False) # don't train mobileNet NN
x = layers.GlobalAveragePooling2D()(x) # Do average pooling
x = layers.Dropout(0.2)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)  # binary

model = tf.keras.Model(inputs, outputs) # Define the model

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True)

]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

with open(HIST_PATH, 'w') as f:
      json.dump(history.history, f)
plot_history(history.history)

for layer in base.layers[-30:]:
    if not isinstance(layer, layers.BatchNormalization): # Skip BatchNormalization layers
        layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4), # Reduce LR to not harm the best weights we get
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=2,
    callbacks=callbacks,
)

with open(HIST_PATH, 'w') as f:
      json.dump(history.history, f)
plot_history(history.history)

evaluate_and_confusion(model, test_ds)

model.save(str(MODEL_PATH))
with open(LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump({"class_names": class_names}, f, ensure_ascii=False)

print("Saved model to:", MODEL_PATH)
print("Saved labels to:", LABELS_PATH)

