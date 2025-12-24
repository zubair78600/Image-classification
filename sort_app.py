import tkinter as tk
from tkinter import filedialog, messagebox
import os
import shutil
import tensorflow as tf
import numpy as np
from PIL import Image, ImageTk

# Configuration
IMG_SIZE = (224, 224)

# Configuration
IMG_SIZE = (224, 224)
MODEL_FILENAME = 'mobilenet_v2_classifier.keras'

# Configuration
IMG_SIZE = (224, 224)
MODEL_FILENAME = 'mobilenet_v2_classifier.keras'

import sys
import os

def get_model_path():
    """Found robustly the model file."""
    possible_paths = []
    
    # 1. Base Dir (Script Location or customized frozen path)
    if getattr(sys, 'frozen', False):
        exe_path = sys.executable
        if "Contents/MacOS" in exe_path:
            # Mac .app: We are in Contents/MacOS
            # Check 1: Inside Resources (Standard Mac way)
            possible_paths.append(os.path.join(os.path.dirname(exe_path), '../Resources', MODEL_FILENAME))
            # Check 2: Relative to .app Bundle (Sibling to .app)
            # MacOS -> Contents -> .app -> Container
            bundle_dir = os.path.abspath(os.path.join(os.path.dirname(exe_path), "../../..")) # .app folder
            container_dir = os.path.dirname(bundle_dir) # Parent of .app
            possible_paths.append(os.path.join(container_dir, 'model', MODEL_FILENAME))
            possible_paths.append(os.path.join(bundle_dir, 'model', MODEL_FILENAME))
        else:
            # Windows/Linux OneDir: Exe is in a folder (e.g. dist/App/)
            base_dir = os.path.dirname(exe_path)
            # Check 1: Inside 'model' folder next to exe
            possible_paths.append(os.path.join(base_dir, 'model', MODEL_FILENAME))
            # Check 2: Sibling to the App Folder (Distribution root)
            # dist/App/ImageClassifier.exe -> dist/model/file
            possible_paths.append(os.path.join(os.path.dirname(base_dir), 'model', MODEL_FILENAME))
    else:
        # Script run
        base_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths.append(os.path.join(base_dir, MODEL_FILENAME))
        possible_paths.append(os.path.join(base_dir, 'model', MODEL_FILENAME))

    # Check which one exists
    for p in possible_paths:
        if os.path.exists(p):
            return p
            
    # Default fallback (will be shown in error)
    return possible_paths[0] if possible_paths else MODEL_FILENAME

MODEL_PATH = get_model_path()

class SortApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Sorter - Apparel vs Product")
        self.root.geometry("600x400")
        
        self.input_dir = ""
        self.output_dir = ""
        self.model = None
        
        # Styles
        self.font_large = ("Helvetica", 16)
        self.font_medium = ("Helvetica", 12)
        
        # Layout
        self.create_widgets()
        
        # Auto-load model
        self.root.after(100, self.load_model)
        
    def create_widgets(self):
        # Title
        tk.Label(self.root, text="Pro Image Classificator", font=self.font_large).pack(pady=20)
        
        # Input Selection
        input_frame = tk.Frame(self.root)
        input_frame.pack(pady=10, fill='x', padx=20)
        
        tk.Button(input_frame, text="Select Input Folder", command=self.select_input, width=20).pack(side='left', padx=10)
        self.lbl_input = tk.Label(input_frame, text="No folder selected", fg="gray")
        self.lbl_input.pack(side='left')
        
        # Output Selection
        output_frame = tk.Frame(self.root)
        output_frame.pack(pady=10, fill='x', padx=20)
        
        tk.Button(output_frame, text="Select Output Folder", command=self.select_output, width=20).pack(side='left', padx=10)
        self.lbl_output = tk.Label(output_frame, text="No folder selected", fg="gray")
        self.lbl_output.pack(side='left')
        
        # Actions
        action_frame = tk.Frame(self.root)
        action_frame.pack(pady=30)
        
        # Removed explicit Load button
        
        self.btn_start = tk.Button(action_frame, text="Start Classifying", command=self.start_sorting, state='disabled')
        self.btn_start.pack(side='left', padx=10)
        
        # Log/Status
        self.status_text = tk.Text(self.root, height=10, width=60)
        self.status_text.pack(pady=10)
        
    def select_input(self):
        folder = filedialog.askdirectory()
        if folder:
            self.input_dir = folder
            self.lbl_input.config(text=folder, fg="black")
            self.check_ready()

    def select_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_dir = folder
            self.lbl_output.config(text=folder, fg="black")
            self.check_ready()
            
    def check_ready(self):
        if self.input_dir and self.output_dir and self.model:
            self.btn_start.config(state='normal')
            
    def log(self, message):
        self.status_text.insert(tk.END, message + "\n")
        self.status_text.see(tk.END)
        self.root.update()

    def load_model(self):
        try:
            if not os.path.exists(MODEL_PATH):
                self.log(f"Model not found at {MODEL_PATH}")
                messagebox.showerror("Error", f"Model file not found at {MODEL_PATH}\nPlease ensure 'mobilenet_v2_classifier.keras' is in the same folder.")
                return
            
            self.log("Loading model... please wait.")
            self.root.update() # Force update to show message
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.log("Model loaded successfully!")
            self.check_ready()
            
        except Exception as e:
            self.log(f"Error loading model: {e}")
            messagebox.showerror("Error", f"Failed to load model: {e}")

    def start_sorting(self):
        if not self.model:
            return
            
        self.log(f"Scanning {self.input_dir}...")
        
        # Create output subfolders
        path_apparel = os.path.join(self.output_dir, 'Apparel')
        path_product = os.path.join(self.output_dir, 'Product')
        os.makedirs(path_apparel, exist_ok=True)
        os.makedirs(path_product, exist_ok=True)
        
        files = [f for f in os.listdir(self.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        total = len(files)
        count_apparel = 0
        count_product = 0
        
        self.log(f"Found {total} images.")
        
        BATCH_SIZE = 32
        
        batch_images = []
        batch_filenames = []
        batch_paths = []
        
        for i, filename in enumerate(files):
            try:
                img_path = os.path.join(self.input_dir, filename)
                
                # Preprocess
                img = Image.open(img_path)
                
                # Handle Transparency
                if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                    alpha = img.convert('RGBA').split()[-1]
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=alpha)
                    img = bg
                else:
                    img = img.convert('RGB')
                    
                img = img.resize(IMG_SIZE)
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                # No expand_dims here, we will stack later
                
                batch_images.append(img_array)
                batch_filenames.append(filename)
                batch_paths.append(img_path)
                
                # Process Batch
                if len(batch_images) >= BATCH_SIZE or i == total - 1:
                    # Convert to batch tensor
                    if not batch_images: continue
                    
                    batch_stack = np.array(batch_images) 
                    # Note: no need for expand_dims on individual, np.array creates (N, 224, 224, 3)
                    
                    predictions = self.model.predict(batch_stack, verbose=0)
                    
                    for idx, pred in enumerate(predictions):
                        score = pred[0]
                        fname = batch_filenames[idx]
                        fpath = batch_paths[idx]
                        
                        # Decision Threshold
                        # New model is more confident. Resetting to standard 0.5.
                        THRESHOLD = 0.5
                        label = "Product" if score > THRESHOLD else "Apparel"
                        confidence = score if score > THRESHOLD else 1 - score
                        
                        if label == "Product":
                            count_product += 1
                        else:
                            count_apparel += 1
                        
                        # Move
                        dest_folder = path_product if label == "Product" else path_apparel
                        dest_path = os.path.join(dest_folder, fname)
                        shutil.move(fpath, dest_path)
                    
                    # Log Update (once per batch)
                    self.log(f"Processed {min(i + 1, total)}/{total} images...")
                    
                    # Reset batch
                    batch_images = []
                    batch_filenames = []
                    batch_paths = []
                
            except Exception as e:
                self.log(f"Failed to process {filename}: {e}")
                
        summary = f"Classification complete!\nTotal: {total}\nApparel: {count_apparel}\nProducts: {count_product}"
        self.log(summary)
        messagebox.showinfo("Summary", summary)

if __name__ == "__main__":
    root = tk.Tk()
    app = SortApp(root)
    root.mainloop()
