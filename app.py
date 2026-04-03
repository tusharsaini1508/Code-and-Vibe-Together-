import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import shutil
import threading

# -------------------------------
# GUI Application
# -------------------------------
class ImageClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Classifier Trainer")
        self.root.geometry("1100x700")

        # Data storage
        self.images = []          # each element: {'path': path, 'class': class_name, 'thumb': PhotoImage}
        self.classes = []         # list of unique class names
        self.selected_indices = set()   # indices of currently selected images

        # Model
        self.model = None
        self.class_indices = None
        self.img_size = (224, 224)   # MobileNetV2 input size

        # Build GUI
        self.create_widgets()
        self.update_class_list()
        self.update_image_display()

    # ---------------------------
    # GUI Layout
    # ---------------------------
    def create_widgets(self):
        # Top frame: buttons
        top_frame = tk.Frame(self.root)
        top_frame.pack(fill=tk.X, padx=5, pady=5)

        tk.Button(top_frame, text="Load Images", command=self.load_images).pack(side=tk.LEFT, padx=2)
        tk.Button(top_frame, text="Remove Selected", command=self.remove_selected).pack(side=tk.LEFT, padx=2)
        tk.Button(top_frame, text="Train Model", command=self.train_model_thread).pack(side=tk.LEFT, padx=2)
        tk.Button(top_frame, text="Save Model", command=self.save_model).pack(side=tk.LEFT, padx=2)
        tk.Button(top_frame, text="Test on Image", command=self.test_image).pack(side=tk.LEFT, padx=2)

        # Middle frame: class management (left) and image display (right)
        middle_frame = tk.Frame(self.root)
        middle_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left panel: Classes
        left_panel = tk.Frame(middle_frame, width=200)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="Classes", font=("Arial", 12, "bold")).pack()
        self.class_listbox = tk.Listbox(left_panel, height=10)
        self.class_listbox.pack(fill=tk.BOTH, expand=True, pady=5)
        self.class_listbox.bind('<<ListboxSelect>>', self.on_class_select)

        # Class controls
        class_ctl = tk.Frame(left_panel)
        class_ctl.pack(fill=tk.X, pady=5)
        self.new_class_entry = tk.Entry(class_ctl, width=12)
        self.new_class_entry.pack(side=tk.LEFT, padx=2)
        tk.Button(class_ctl, text="Add Class", command=self.add_class).pack(side=tk.LEFT, padx=2)
        tk.Button(class_ctl, text="Remove Class", command=self.remove_class).pack(side=tk.LEFT, padx=2)
        tk.Button(class_ctl, text="Assign to Class", command=self.assign_to_class).pack(side=tk.LEFT, padx=2)

        # Right panel: image grid
        right_panel = tk.Frame(middle_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        canvas_frame = tk.Frame(right_panel)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_frame)
        scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)
        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0,0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ---------------------------
    # Image Management
    # ---------------------------
    def load_images(self):
        files = filedialog.askopenfilenames(
            title="Select Images",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not files:
            return
        for f in files:
            # Avoid duplicates
            if any(img['path'] == f for img in self.images):
                continue
            # Create thumbnail
            pil_img = Image.open(f)
            pil_img.thumbnail((100, 100))
            thumb = ImageTk.PhotoImage(pil_img)
            self.images.append({
                'path': f,
                'class': None,
                'thumb': thumb,
                'pil': pil_img  # keep for display
            })
        self.update_image_display()
        self.status_var.set(f"Loaded {len(files)} images. Total images: {len(self.images)}")

    def update_image_display(self):
        # Clear scrollable frame
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

        if not self.images:
            tk.Label(self.scrollable_frame, text="No images loaded").pack()
            return

        # Display images in rows of 4
        row, col = 0, 0
        for idx, img_data in enumerate(self.images):
            frame = tk.Frame(self.scrollable_frame, bd=2, relief=tk.RAISED)
            frame.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            # Thumbnail
            lbl_img = tk.Label(frame, image=img_data['thumb'])
            lbl_img.pack()
            # Class label
            class_name = img_data['class'] if img_data['class'] else "No class"
            lbl_class = tk.Label(frame, text=class_name, fg="blue" if img_data['class'] else "red")
            lbl_class.pack()
            # Selection indicator
            var = tk.IntVar(value=1 if idx in self.selected_indices else 0)
            chk = tk.Checkbutton(frame, variable=var, command=lambda i=idx, v=var: self.toggle_selection(i, v))
            chk.pack()

            col += 1
            if col >= 4:
                col = 0
                row += 1
        # Configure grid weights
        for c in range(4):
            self.scrollable_frame.columnconfigure(c, weight=1)

    def toggle_selection(self, idx, var):
        if var.get():
            self.selected_indices.add(idx)
        else:
            self.selected_indices.discard(idx)

    def remove_selected(self):
        if not self.selected_indices:
            messagebox.showinfo("Info", "No images selected")
            return
        # Remove in reverse order to keep indices valid
        for idx in sorted(self.selected_indices, reverse=True):
            del self.images[idx]
        self.selected_indices.clear()
        self.update_image_display()
        self.status_var.set(f"Removed selected images. Total images: {len(self.images)}")

    # ---------------------------
    # Class Management
    # ---------------------------
    def update_class_list(self):
        self.class_listbox.delete(0, tk.END)
        for cls in self.classes:
            self.class_listbox.insert(tk.END, cls)

    def add_class(self):
        new_cls = self.new_class_entry.get().strip()
        if not new_cls:
            messagebox.showwarning("Warning", "Enter a class name")
            return
        if new_cls in self.classes:
            messagebox.showwarning("Warning", "Class already exists")
            return
        self.classes.append(new_cls)
        self.update_class_list()
        self.new_class_entry.delete(0, tk.END)

    def remove_class(self):
        selection = self.class_listbox.curselection()
        if not selection:
            return
        cls = self.class_listbox.get(selection[0])
        # Remove class from all images
        for img in self.images:
            if img['class'] == cls:
                img['class'] = None
        self.classes.remove(cls)
        self.update_class_list()
        self.update_image_display()
        messagebox.showinfo("Info", f"Class '{cls}' removed. Images reassigned to 'No class'.")

    def assign_to_class(self):
        if not self.selected_indices:
            messagebox.showinfo("Info", "Select images first")
            return
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showinfo("Info", "Select a class from the list")
            return
        cls = self.class_listbox.get(selection[0])
        for idx in self.selected_indices:
            self.images[idx]['class'] = cls
        self.update_image_display()
        self.status_var.set(f"Assigned {len(self.selected_indices)} images to class '{cls}'")

    def on_class_select(self, event):
        # Optional: filter images by class? Not implemented for simplicity
        pass

    # ---------------------------
    # Model Training (High Accuracy)
    # ---------------------------
    def prepare_dataset(self):
        # Filter images that have a class assigned
        data = [img for img in self.images if img['class'] is not None]
        if len(data) < 2:
            messagebox.showerror("Error", "Need at least 2 images with assigned classes.")
            return None, None
        unique_classes = list(set(img['class'] for img in data))
        if len(unique_classes) < 2:
            messagebox.showerror("Error", "Need at least 2 different classes.")
            return None, None

        # Map class names to integers
        class_to_idx = {cls: i for i, cls in enumerate(unique_classes)}
        X_paths = [img['path'] for img in data]
        y = [class_to_idx[img['class']] for img in data]

        # Train / validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_paths, y, test_size=0.2, stratify=y, random_state=42
        )
        return (X_train, y_train), (X_val, y_val), class_to_idx

    def build_model(self, num_classes):
        # Load pre-trained MobileNetV2 (without top layers)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(self.img_size[0], self.img_size[1], 3),
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False   # freeze initially

        inputs = keras.Input(shape=(self.img_size[0], self.img_size[1], 3))
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)

        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model, base_model

    def fine_tune_model(self, model, base_model, num_classes, train_gen, val_gen, epochs_fine=20):
        # Unfreeze the top layers of the base model
        base_model.trainable = True
        # Freeze all layers except the last 50
        for layer in base_model.layers[:-50]:
            layer.trainable = False

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # lower learning rate
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        # Early stopping
        early_stop = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs_fine,
            callbacks=[early_stop],
            verbose=1
        )
        return history

    def train_model_thread(self):
        # Run training in a separate thread to keep GUI responsive
        thread = threading.Thread(target=self.train_model)
        thread.daemon = True
        thread.start()

    def train_model(self):
        self.status_var.set("Preparing dataset...")
        self.root.update_idletasks()

        result = self.prepare_dataset()
        if result is None:
            return
        (X_train, y_train), (X_val, y_val), class_to_idx = result
        self.class_indices = class_to_idx

        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        val_datagen = ImageDataGenerator(rescale=1./255)

        # Custom generator that loads images from paths
        def flow_from_paths(paths, labels, datagen, batch_size=8):
            # Generator that yields batches
            num_samples = len(paths)
            while True:
                indices = np.random.permutation(num_samples)
                for start in range(0, num_samples, batch_size):
                    batch_indices = indices[start:start+batch_size]
                    batch_paths = [paths[i] for i in batch_indices]
                    batch_labels = [labels[i] for i in batch_indices]
                    batch_images = []
                    for p in batch_paths:
                        img = keras.preprocessing.image.load_img(p, target_size=self.img_size)
                        img_array = keras.preprocessing.image.img_to_array(img)
                        batch_images.append(img_array)
                    batch_images = np.array(batch_images)
                    # Apply augmentation
                    batch_images = datagen.flow(batch_images, batch_labels, batch_size=len(batch_images), shuffle=False).next()[0]
                    yield batch_images, np.array(batch_labels)

        # Create generators
        train_gen = flow_from_paths(X_train, y_train, train_datagen, batch_size=8)
        val_gen = flow_from_paths(X_val, y_val, val_datagen, batch_size=8)

        steps_per_epoch = max(1, len(X_train) // 8)
        validation_steps = max(1, len(X_val) // 8)

        # Build model
        num_classes = len(class_to_idx)
        self.status_var.set("Building model...")
        self.root.update_idletasks()
        self.model, base_model = self.build_model(num_classes)

        # First train only the new top layers
        self.status_var.set("Training top layers...")
        self.root.update_idletasks()
        history1 = self.model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_gen,
            validation_steps=validation_steps,
            epochs=20,
            verbose=1
        )
        acc1 = history1.history['val_accuracy'][-1]
        self.status_var.set(f"Top layers training done. Validation accuracy: {acc1:.4f}")

        # Fine-tune
        self.status_var.set("Fine-tuning model (this may take a while)...")
        self.root.update_idletasks()
        history2 = self.fine_tune_model(self.model, base_model, num_classes, train_gen, val_gen, epochs_fine=20)
        acc2 = history2.history['val_accuracy'][-1]
        self.status_var.set(f"Training completed! Final validation accuracy: {acc2:.4f}")
        messagebox.showinfo("Training Finished", f"Final validation accuracy: {acc2:.4f}")

    def save_model(self):
        if self.model is None:
            messagebox.showwarning("Warning", "No trained model to save.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".h5", filetypes=[("HDF5", "*.h5")])
        if file_path:
            self.model.save(file_path)
            # Also save class mapping
            import json
            map_path = os.path.splitext(file_path)[0] + "_classes.json"
            with open(map_path, 'w') as f:
                json.dump(self.class_indices, f)
            messagebox.showinfo("Success", f"Model saved to {file_path}\nClass mapping saved to {map_path}")

    def test_image(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Train a model first.")
            return
        file_path = filedialog.askopenfilename(title="Select image to test", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return
        # Load and preprocess
        img = keras.preprocessing.image.load_img(file_path, target_size=self.img_size)
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        pred = self.model.predict(img_array)
        class_idx = np.argmax(pred[0])
        # Reverse mapping
        inv_map = {v: k for k, v in self.class_indices.items()}
        predicted_class = inv_map[class_idx]
        confidence = pred[0][class_idx]
        messagebox.showinfo("Prediction", f"Predicted class: {predicted_class}\nConfidence: {confidence:.4f}")

# -------------------------------
# Run Application
# -------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClassifierApp(root)
    root.mainloop()
