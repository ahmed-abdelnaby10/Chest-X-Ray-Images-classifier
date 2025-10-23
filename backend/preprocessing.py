
from typing import Tuple, Dict
import numpy as np
from PIL import Image
import io

IMG_SIZE = 300

def read_image_bytes_to_array(b: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(b)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img).astype('float32')/255.0
    return arr

def batch_stack(imgs):
    return np.stack(imgs, axis=0)
