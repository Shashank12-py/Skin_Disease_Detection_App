"""
Train Skin Disease Detection Model
==================================
This script downloads a subset of the HAM10000 dataset (or requires manual placement),
processes it, and trains a MobileNetV2 transfer learning model.

Requirements:
    pip install tensorflow pandas numpy scikit-learn pillow kaggle

Instructions:
    1. If you haven't set up the Kaggle API, download the dataset manually from:
       https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
    2. Extract it so that the 'HAM10000_images_part_1' and 'part_2' are in a folder named 'dataset/'.
    3. Run this script: python train.py
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split

# Config
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Data Preparation (Mocked/Simplified for script structure) ─────────────
# In a real scenario with the gigabytes of HAM10000 images downloaded, you
# would use an ImageDataGenerator on the extracted directories.
# For this script setup, we'll demonstrate using flow_from_directory assuming
# you sorted the extracted Kaggle images into subfolders by class.

DATASET_DIR = "dataset/images"

def setup_data_generators():
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found at: {DATASET_DIR}")
        print("Please download from Kaggle and organize images into subfolders by class name.")
        return None, None

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2 # 20% for validation
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, val_generator

# ── 2. Model Architecture ────────────────────────────────────────────────────
def build_model(num_classes):
    print("[INFO] Loading MobileNetV2 base model...")
    # Load MobileNetV2 pre-trained on ImageNet, without the top classification layer
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=(224, 224, 3)
    )
    
    # Freeze the base model to only train the new top layers
    base_model.trainable = False

    # Add custom head for our specific classes
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x) # Help prevent overfitting
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# ── 3. Training Loop ─────────────────────────────────────────────────────────
def main():
    print("[INFO] Starting Training Pipeline...")
    
    train_gen, val_gen = setup_data_generators()
    
    if not train_gen:
        print("[WARNING] Falling back to instructions only due to missing dataset.")
        return

    num_classes = len(train_gen.class_indices)
    print(f"[INFO] Found {num_classes} classes.")
    
    model = build_model(num_classes)
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "saved_model.h5"),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    print("[INFO] Beginning training. This will take a long time on a CPU...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop]
    )
    
    print(f"[INFO] Training complete. Best model saved to {MODEL_DIR}/saved_model.h5")

if __name__ == "__main__":
    main()
