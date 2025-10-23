
import os, json, shutil, random
from pathlib import Path
from collections import Counter

RAW = Path('data/raw/chest_xray')
PROC = Path('data/processed')
PROC.mkdir(parents=True, exist_ok=True)

def ensure_val_split():
    # If dataset doesn't have val, we can create from train (stratified)
    train_dir = RAW/'train'
    val_dir = RAW/'val'
    if val_dir.exists():
        print("Validation folder exists, skipping creation.")
        return
    print("Creating validation split from train...")
    val_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    for cls in ['NORMAL','PNEUMONIA']:
        src = list((train_dir/cls).glob('*'))
        random.shuffle(src)
        take = int(0.15*len(src))
        (val_dir/cls).mkdir(parents=True, exist_ok=True)
        for p in src[:take]:
            shutil.move(str(p), str(val_dir/cls/p.name))
    print("Done.")

if __name__ == "__main__":
    if not RAW.exists():
        print("Please place Kaggle dataset under data/raw/chest_xray")
    else:
        ensure_val_split()
        print("Structure OK.")
