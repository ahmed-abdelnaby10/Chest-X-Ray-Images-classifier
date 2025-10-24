from pathlib import Path

import tensorflow as tf
DATA_DIR = Path("/content/dataset/chest_xray")

DATA_ROOT = Path(DATA_DIR)  # same DATA_DIR you used
TRAIN_DIR = DATA_ROOT / "train"

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=(224, 224),
    batch_size=16,
    shuffle=True
)

# Class names from the tf.data pipeline
class_names = getattr(train_ds, "class_names", sorted([p.name for p in TRAIN_DIR.iterdir() if p.is_dir()]))
print("Classes:", class_names)

# Count files per class (all common image extensions)
exts = {".jpg",".jpeg",".png",".bmp",".gif",".tif",".tiff",".webp"}
files_by_class = {c: [p for p in (TRAIN_DIR/c).rglob("*") if p.suffix.lower() in exts] for c in class_names}
counts = {c: len(v) for c, v in files_by_class.items()}
total = sum(counts.values())

print("Counts per class:", counts)
print("Total images:", total)

# Shapes/types flowing through the pipeline
print("Element spec:", train_ds.element_spec)

# One batch preview (X: images, y: integer labels)
for X, y in train_ds.take(1):
    print("Batch images shape:", X.shape, "dtype:", X.dtype)
    print("Batch labels shape:", y.shape, "unique labels in batch:", set(y.numpy().tolist()))

import matplotlib.pyplot as plt
import numpy as np

def show_grid(ds, rows=3, cols=4):
    plt.figure(figsize=(cols * 2.5, rows * 2.5))
    shown = 0

    for X, y in ds:
        batch_size = X.shape[0]
        for i in range(batch_size):
            ax = plt.subplot(rows, cols, shown + 1)
            img = X[i].numpy()
            # normalize if needed
            if img.max() > 1.5:
                img = img / 255.0
            plt.imshow(img)
            label = class_names[int(y[i].numpy())] if hasattr(ds, "class_names") else int(y[i].numpy())
            ax.set_title(str(label))
            ax.axis("off")
            shown += 1

            # stop once we fill the grid
            if shown >= rows * cols:
                plt.tight_layout()
                plt.show()
                return

show_grid(train_ds, rows=3, cols=4)

import matplotlib.pyplot as plt

labels = list(counts.keys())
vals = [counts[k] for k in labels]

plt.figure(figsize=(6,4))
plt.bar(labels, vals)
plt.title("Class Distribution (train)")
plt.ylabel("Images")
plt.xlabel("Class")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

from PIL import Image
import numpy as np

sizes = []        # (width, height)
ratios = []       # width/height
bad_files = []

for cls, paths in files_by_class.items():
    for p in paths:
        try:
            with Image.open(p) as im:
                w, h = im.size
                sizes.append((w, h))
                ratios.append(w / h if h else np.nan)
        except Exception as e:
            bad_files.append((str(p), str(e)))

sizes = np.array(sizes)
print("Scanned images:", len(sizes))
if len(sizes):
    print("Min size (w,h):", sizes.min(axis=0), "Max size (w,h):", sizes.max(axis=0))
    print("Median size (w,h):", np.median(sizes, axis=0))

print("Corrupted/unreadable files:", len(bad_files))
if bad_files[:5]:
    print("Examples:", bad_files[:5])

import matplotlib.pyplot as plt

if len(sizes):
    plt.figure(figsize=(6,4))
    plt.hist(sizes[:,0], bins=30)
    plt.title("Width distribution")
    plt.xlabel("Width (px)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6,4))
    plt.hist(sizes[:,1], bins=30)
    plt.title("Height distribution")
    plt.xlabel("Height (px)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6,4))
    plt.hist(ratios, bins=30)
    plt.title("Aspect ratio (W/H)")
    plt.xlabel("W/H")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

import tensorflow as tf
import numpy as np

# Ensure batching & prefetch exist (your dataset already has these by default)
norm_means = []
norm_sums = np.zeros(3, dtype=np.float64)
norm_sq_sums = np.zeros(3, dtype=np.float64)
n_pixels_total = 0

for X, y in train_ds:
    X = tf.cast(X, tf.float32).numpy()
    if X.max() > 1.5:  # scale to 0..1 if needed
        X = X / 255.0
    # reshape to (N*H*W, C)
    N, H, W, C = X.shape
    flat = X.reshape(-1, C)
    n_pixels_total += flat.shape[0]
    norm_sums += flat.sum(axis=0)
    norm_sq_sums += (flat**2).sum(axis=0)

means = norm_sums / n_pixels_total
vars_ = (norm_sq_sums / n_pixels_total) - (means**2)
stds = np.sqrt(np.maximum(vars_, 1e-12))

print("Per-channel mean (RGB):", means)
print("Per-channel std  (RGB):", stds)

import numpy as np

# Collect labels from the dataset
all_y = []
for _, y in train_ds.unbatch():
    all_y.append(int(y.numpy()))
all_y = np.array(all_y)

class_counts = np.bincount(all_y, minlength=len(class_names))
weights = {i: (len(all_y) / (len(class_names) * class_counts[i])) for i in range(len(class_names))}
print("Counts:", dict(zip(range(len(class_names)), class_counts.tolist())))
print("Class weights:", weights)

import csv

with open("/content/docs/train_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "count"])
    for c in class_names:
        w.writerow([c, counts.get(c, 0)])

print("Saved train_counts.csv")

