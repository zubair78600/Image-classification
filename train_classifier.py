import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
import tensorflow.keras.optimizers as optimizers
import ssl

# Fix for SSL error on Mac
ssl._create_default_https_context = ssl._create_unverified_context

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.0001
DATA_DIR_APPAREL = '/Users/zubair/Documents/Classification/Apparel'
DATA_DIR_PRODUCT = '/Users/zubair/Documents/Classification/Product'
MODEL_SAVE_PATH = 'mobilenet_v2_classifier.keras'

def create_dataset():
    # We need to organize data into a structure ImageDataGenerator or image_dataset_from_directory expects.
    # Since the user has two separate folders "Apparel" and "Product", we can simply point to the parent directory 
    # if they were in a common parent. But they are in .../Classification/Apparel and .../Classification/Product.
    # So the parent is .../Classification.
    # However, .../Classification might contain other things.
    # Let's check if we can use flow_from_directory with classes.
    
    # Actually, proper way is to have a root directory and subdirectories as classes.
    # The parent '/Users/zubair/Documents/Classification' contains 'Apparel' and 'Product'.
    # It might contain other files too, but filter_classes can help or we just specify the classes.
    
    base_dir = '/Users/zubair/Documents/Classification'
    
    print(f"Loading data from {base_dir}...")
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        base_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary',
        class_names=['Apparel', 'Product'] # Explicitly specify to avoid picking up other folder trash
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        base_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary',
        class_names=['Apparel', 'Product']
    )
    
    # Prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds

def build_model():
    input_shape = IMG_SIZE + (3,)
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False # Transfer learning: freeze base
    
    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    inputs = Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.2)(x) # Add dropout for regularization
    outputs = Dense(1, activation='sigmoid')(x) 
    
    model = Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model, base_model

def main():
    try:
        train_ds, val_ds = create_dataset()
        model, base_model = build_model()
        
        print("\n--- Phase 1: Training Head (Frozen Base) ---")
        history = model.fit(train_ds, validation_data=val_ds, epochs=5)
        
        print("\n--- Phase 2: Fine-Tuning (Unfrozen Top Layers) ---")
        # Unfreeze the base_model
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        # MobileNetV2 has 155 layers. Let's tune the last 50.
        fine_tune_at = 100
        
        # Freeze all the layers before the `fine_tune_at` layer
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
            
        # Compile with a much lower learning rate
        model.compile(loss='binary_crossentropy',
                      optimizer=optimizers.Adam(learning_rate=1e-5), # Low LR is key for fine-tuning
                      metrics=['accuracy'])
                      
        # Train for more epochs
        FINE_TUNE_EPOCHS = 10
        total_epochs = EPOCHS + FINE_TUNE_EPOCHS
        
        history_fine = model.fit(train_ds,
                                 validation_data=val_ds,
                                 initial_epoch=history.epoch[-1],
                                 epochs=total_epochs)
        
        print(f"Saving model to {MODEL_SAVE_PATH}...")
        model.save(MODEL_SAVE_PATH)
        print("Done!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
