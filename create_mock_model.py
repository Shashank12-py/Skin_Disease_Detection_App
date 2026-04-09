"""
Mock Model Generator
====================
This script generates a "dummy" model in the required .h5 format.
It uses an untrained MobileNetV2 architecture with random weights.
Use this ONLY for testing the functionality, UI, and workflows of
your web application without having to wait hours for the real
dataset to download and train.
"""

import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# The exact 7 classes your web app expects
CLASS_LABELS = [
    "Actinic Keratoses",
    "Basal Cell Carcinoma",
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevi",
    "Vascular Lesions"
]

def create_mock_model():
    print("[INFO] Creating mock MobileNetV2 architecture...")
    
    # Load base model without pre-trained weights to be fast
    base_model = MobileNetV2(
        weights=None, 
        include_top=False, 
        input_shape=(224, 224, 3)
    )
    
    # Add classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(len(CLASS_LABELS), activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Save the model
    model_dir = "model"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "saved_model.h5")
    
    print(f"[INFO] Saving mock model to {model_path}...")
    model.save(model_path)
    print("[SUCCESS] Mock model created successfully!")
    print("You can now run `python app.py` and test the web app.")
    print("Note: Predictions will be completely random until you train the real model.")

if __name__ == "__main__":
    create_mock_model()
