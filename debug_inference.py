import tensorflow as tf
import numpy as np
from PIL import Image
import os
import shutil

# Config
IMG_SIZE = (224, 224)
MODEL_PATH = '/Users/zubair/Documents/Classification/mobilenet_v2_classifier.keras'
APPAREL_IMG_FAIL = '/Users/zubair/Documents/Classification/Apparel/A353401-BLEUF-01.png'
PRODUCT_IMG_TEST = '/Users/zubair/Documents/Classification/Product/A125115-UNIQ-01.png'

# Regression Test Images
FAIL_1 = '/Users/zubair/Documents/Classification/Product/A353472-BLEUC-02.png'
FAIL_2 = '/Users/zubair/Documents/Classification/Product/A353472-BLEU1-01.png'
SUCCESS_1 = '/Users/zubair/Documents/Classification/Product/A353472-BEIGF-02.png'

def debug():
    # 1. Load Model
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # 2. Prepare dummy directory for dataset_from_directory
    os.makedirs('debug_data/Apparel', exist_ok=True)
    os.makedirs('debug_data/Product', exist_ok=True)
    
    # Copy sample images
    # shutil.copy(APPAREL_IMG_FAIL, 'debug_data/Apparel/sample.png')
    # shutil.copy(PRODUCT_IMG_TEST, 'debug_data/Product/sample.png')
    
    # Actually, we don't need to copy if we use absolute paths in predict_pil
    # But for dataset_from_directory we need files in folders.
    shutil.copy(APPAREL_IMG_FAIL, 'debug_data/Apparel/sample_fail.png')
    shutil.copy(PRODUCT_IMG_TEST, 'debug_data/Product/sample_test.png')
    
    # 3. Load via dataset_from_directory
    print("\n--- dataset_from_directory ---")
    ds = tf.keras.utils.image_dataset_from_directory(
        'debug_data',
        shuffle=False,
        image_size=IMG_SIZE,
        batch_size=2,
        label_mode='binary',
        class_names=['Apparel', 'Product']
    )
    
    # Get batch
    for images, labels in ds.take(1):
        print("Labels (0=Apparel, 1=Product):", labels.numpy())
        preds = model.predict(images)
        print("Predictions:", preds)
        print("Image (Batch) First Pixel:", images[0][0][0].numpy())
        print("Image (Batch) Min/Max:", np.min(images[0]), np.max(images[0]))

    # 4. Load via PIL (Inference logic)
    print("\n--- PIL Loading ---")
    
    def predict_pil(path):
        img = Image.open(path).convert('RGB')
        img = img.resize(IMG_SIZE)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        # Verify range
        print(f"PIL Image {os.path.basename(path)} Min/Max before model:", np.min(img_array), np.max(img_array))
        
        img_array = tf.expand_dims(img_array, 0)
        # Note: We removed the manual preprocess_input in the app, relying on the model layer
        
        pred = model.predict(img_array)
        print(f"Prediction for {os.path.basename(path)}:", pred[0][0])
        
    print(f"\n--- Testing Specific Failures ---")
    
    def analyze_image(path, name):
        print(f"\nAnalyzing {name} ({os.path.basename(path)}):")
        
        # Check raw PIL
        raw = Image.open(path)
        print(f"  Raw mode: {raw.mode}, Size: {raw.size}")
        
        # Method A: PIL Manual (as in sort_app.py)
        # sort_app uses: open -> convert('RGB') -> resize -> img_to_array
        img_pil = raw.convert('RGB').resize(IMG_SIZE, Image.BILINEAR) # Trying bilinear explicitly
        pil_arr = tf.keras.preprocessing.image.img_to_array(img_pil)
        print(f"  PIL (App Logic) Mean: {np.mean(pil_arr):.4f}, Std: {np.std(pil_arr):.4f}")
        
        # Prediction
        inp_pil = tf.expand_dims(pil_arr, 0)
        pred_pil = model.predict(inp_pil, verbose=0)[0][0]
        print(f"  PIL Prediction: {pred_pil:.6f}")
        
        # Method B: Keras load_img (Standard)
        # load_img uses PIL but handles resizing internally
        img_keras = tf.keras.preprocessing.image.load_img(path, target_size=IMG_SIZE, interpolation='bilinear')
        keras_arr = tf.keras.preprocessing.image.img_to_array(img_keras)
        print(f"  Keras load_img Mean: {np.mean(keras_arr):.4f}, Std: {np.std(keras_arr):.4f}")
        
        inp_keras = tf.expand_dims(keras_arr, 0)
        pred_keras = model.predict(inp_keras, verbose=0)[0][0]
        print(f"  Keras Prediction: {pred_keras:.6f}")
        
        return pil_arr

    # Predict via dataset_from_directory again for comparison context
    # We already printed the batch predictions above.
    # Note: dataset_from_directory outputted [0.045] for the second image (sample_fail.png).
    # We want to match that.
    
    print("\n--- Regression Check ---")
    analyze_image('/Users/zubair/Documents/Classification/Apparel/A360765-MULT-02.jpg', "Original Apparel Fail (User wants Apparel)")
    
    # Analyze the corners
    img_pil = Image.open(APPAREL_IMG_FAIL).convert('RGB').resize(IMG_SIZE)
    print("PIL Top-Left Pixel:", img_pil.getpixel((0,0)))
    
    # Experiment: Composite on White
    print("\n--- Experiment: Composite RGBA on White ---")
    raw = Image.open(APPAREL_IMG_FAIL).convert("RGBA")
    background = Image.new('RGB', raw.size, (255, 255, 255))
    background.paste(raw, mask=raw.split()[3]) # 3 is alpha
    img_composite = background.resize(IMG_SIZE)
    comp_arr = tf.keras.preprocessing.image.img_to_array(img_composite)
    
    inp_comp = tf.expand_dims(comp_arr, 0)
    # inp_comp = tf.keras.applications.mobilenet_v2.preprocess_input(inp_comp) # Layer inside model now
    pred_comp = model.predict(inp_comp, verbose=0)[0][0]
    print(f"Composite Prediction: {pred_comp:.6f}")

if __name__ == "__main__":
    debug()
