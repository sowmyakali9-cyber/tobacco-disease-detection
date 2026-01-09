import os
import numpy as np
import cv2
import yaml
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
import random

class DataPreprocessor:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.image_size = tuple(self.config['image_size'])
        self.classes = self.config['classes']
        self.num_classes = len(self.classes)
        
    def load_data(self):
        """Load and preprocess image data"""
        images = []
        labels = []
        
        print(f"Loading data from: {self.config['data_path']}")
        
        for class_idx, class_name in self.classes.items():
            class_path = os.path.join(self.config['data_path'], class_name)
            
            if not os.path.exists(class_path):
                print(f"⚠ Warning: Directory {class_path} does not exist")
                continue
                
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
            
            if len(image_files) == 0:
                print(f"⚠ Warning: No images found in {class_path}")
                continue
                
            print(f"  Loading {len(image_files)} images from {class_name}")
            
            for img_name in image_files:
                img_path = os.path.join(class_path, img_name)
                
                try:
                    # Read image
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"  Could not read {img_name}")
                        continue
                    
                    # Resize
                    img = cv2.resize(img, self.image_size)
                    
                    # Convert to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Normalize
                    img = img / 255.0
                    
                    images.append(img)
                    labels.append(int(class_idx))
                    
                except Exception as e:
                    print(f"  Error processing {img_name}: {e}")
        
        if len(images) == 0:
            raise ValueError(f"No images found. Please add images to {self.config['data_path']}")
        
        print(f"✓ Successfully loaded {len(images)} images from {len(set(labels))} classes")
        return np.array(images), np.array(labels)
    
    def augment_image(self, img):
        """Apply augmentation to a single image"""
        augmented = img.copy()
        
        # Random rotation
        angle = random.uniform(-30, 30)
        height, width = img.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        augmented = cv2.warpAffine(augmented, rotation_matrix, (width, height))
        
        # Random flip
        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)
        
        # Random brightness
        brightness = random.uniform(0.8, 1.2)
        augmented = np.clip(augmented * brightness, 0, 1)
        
        # Random contrast
        contrast = random.uniform(0.8, 1.2)
        mean = np.mean(augmented)
        augmented = np.clip((augmented - mean) * contrast + mean, 0, 1)
        
        # Add slight blur
        if random.random() > 0.7:
            ksize = random.choice([3, 5])
            augmented = cv2.GaussianBlur(augmented, (ksize, ksize), 0)
        
        return augmented
    
    def augment_images(self, images, labels):
        """Augment images to handle class imbalance"""
        if not self.config.get('use_augmentation', True):
            return images, labels
        
        augmentation_factor = self.config.get('augmentation_factor', 2)
        
        augmented_images = []
        augmented_labels = []
        
        # Count samples per class
        class_counts = {}
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        max_count = max(class_counts.values())
        
        for class_idx in range(self.num_classes):
            class_images = images[labels == class_idx]
            current_count = len(class_images)
            
            if current_count == 0:
                continue
            
            # Add original images
            augmented_images.extend(class_images)
            augmented_labels.extend([class_idx] * current_count)
            
            # Calculate how many augmentations we need
            needed = max(0, max_count - current_count)
            if needed > 0:
                # Augment existing images
                for i in range(needed):
                    # Pick a random image from this class
                    idx = random.randint(0, len(class_images) - 1)
                    augmented_img = self.augment_image(class_images[idx])
                    augmented_images.append(augmented_img)
                    augmented_labels.append(class_idx)
        
        return np.array(augmented_images), np.array(augmented_labels)
    
    def prepare_datasets(self):
        """Prepare train, validation, and test datasets"""
        images, labels = self.load_data()
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Original dataset size: {len(images)}")
        
        # Balance dataset through augmentation
        if self.config.get('use_augmentation', True):
            images, labels = self.augment_images(images, labels)
            print(f"After augmentation: {len(images)}")
        
        # If we have very few samples, use different splitting
        if len(images) < 20:
            print("⚠ Very small dataset. Using 80% train, 20% validation")
            # Simple split
            split_idx = int(0.8 * len(images))
            X_train, X_val = images[:split_idx], images[split_idx:]
            y_train, y_val = labels[:split_idx], labels[split_idx:]
            X_test, y_test = X_val[:1], y_val[:1]
        else:
            # Split data
            X_temp, X_test, y_temp, y_test = train_test_split(
                images, labels, 
                test_size=self.config['test_split'],
                stratify=labels,
                random_state=42
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=self.config['validation_split'],
                stratify=y_temp,
                random_state=42
            )
        
        print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create one-hot encoded labels
        y_train = tf.keras.utils.to_categorical(y_train, self.num_classes)
        y_val = tf.keras.utils.to_categorical(y_val, self.num_classes)
        y_test = tf.keras.utils.to_categorical(y_test, self.num_classes)
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def create_data_generators(self, X_train, y_train, X_val, y_val):
        """Create TensorFlow data generators"""
        if self.config.get('use_augmentation', True):
            train_datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
                vertical_flip=True,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
        else:
            train_datagen = ImageDataGenerator()
        
        val_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=self.config['batch_size'],
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=self.config['batch_size'],
            shuffle=False
        )
        
        return train_generator, val_generator