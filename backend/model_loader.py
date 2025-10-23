
import os
import tensorflow as tf
from tensorflow import keras

def load_model(model_path: str):
    model = keras.models.load_model(model_path, compile=False)
    # compile for safety (metrics not needed in inference)
    model.compile()
    return model
