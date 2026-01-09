import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, 
    ReduceLROnPlateau, TensorBoard
)
import yaml
import os
import datetime

class TobaccoDiseaseModel:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.image_size = tuple(self.config['image_size'])
        self.num_classes = self.config['num_classes']
        self.model_name = self.config['model_name']
        self.model = None
        
    def create_simple_model(self):
        """Create a simple CNN model that works well with small datasets"""
        print("Building simple CNN model...")
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(*self.image_size, 3)),
            
            # Data augmentation
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomFlip("horizontal"),
            
            # First conv block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second conv block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third conv block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def create_model(self):
        """Create the CNN model"""
        print(f"Building {self.model_name} model...")
        
        if self.model_name.startswith('efficientnet'):
            # Use transfer learning with EfficientNet
            if self.model_name == 'efficientnet_b0':
                base_model = applications.EfficientNetB0(
                    include_top=False,
                    weights='imagenet',
                    input_shape=(*self.image_size, 3),
                    pooling='avg'
                )
            elif self.model_name == 'efficientnet_b4':
                base_model = applications.EfficientNetB4(
                    include_top=False,
                    weights='imagenet',
                    input_shape=(*self.image_size, 3),
                    pooling='avg'
                )
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            
            # Freeze base model
            base_model.trainable = False
            
            model = keras.Sequential([
                # Input and preprocessing
                layers.Input(shape=(*self.image_size, 3)),
                layers.Rescaling(1./255),
                
                # Data augmentation
                layers.RandomRotation(0.1),
                layers.RandomZoom(0.1),
                layers.RandomFlip("horizontal"),
                
                # Base model
                base_model,
                
                # Additional layers
                layers.Dense(256, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                
                # Output layer
                layers.Dense(self.num_classes, activation='softmax')
            ])
            
        elif self.model_name == 'custom_cnn':
            # Custom deeper CNN
            model = keras.Sequential([
                layers.Input(shape=(*self.image_size, 3)),
                
                # Data augmentation
                layers.RandomRotation(0.15),
                layers.RandomZoom(0.15),
                layers.RandomFlip("horizontal"),
                layers.RandomFlip("vertical"),
                
                # Conv block 1
                layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Conv block 2
                layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Conv block 3
                layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Global pooling
                layers.GlobalAveragePooling2D(),
                
                # Dense layers
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                
                layers.Dense(256, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                
                # Output layer
                layers.Dense(self.num_classes, activation='softmax')
            ])
            
        else:  # simple_cnn (default)
            return self.create_simple_model()
        
        return model
    
    def compile_model(self):
        """Compile the model"""
        optimizer = keras.optimizers.Adam(
            learning_rate=self.config['learning_rate'],
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc', multi_label=True if self.num_classes > 2 else False)
            ]
        )
        
        print(f"✓ Model compiled with learning rate: {self.config['learning_rate']}")
    
    def get_callbacks(self):
        """Create training callbacks"""
        callbacks = []
        
        # Create directories if they don't exist
        os.makedirs(self.config['checkpoint_path'], exist_ok=True)
        
        # Model checkpoint
        checkpoint_path = os.path.join(
            self.config['checkpoint_path'],
            f'{self.model_name}_best_model.keras'
        )
        callbacks.append(
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1,
                save_weights_only=False
            )
        )
        
        # Early stopping
        callbacks.append(
            EarlyStopping(
                monitor='val_loss',
                patience=self.config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            )
        )
        
        # Reduce learning rate on plateau
        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        )
        
        # TensorBoard (optional)
        try:
            log_dir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
            callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1))
        except:
            pass  # TensorBoard is optional
        
        return callbacks
    
    def train(self, train_generator, val_generator, epochs=None):
        """Train the model"""
        if epochs is None:
            epochs = self.config['epochs']
        
        print(f"\nStarting training for {epochs} epochs...")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Training samples: {train_generator.n}")
        print(f"Validation samples: {val_generator.n}")
        
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=self.get_callbacks(),
            verbose=1,
            workers=4,
            use_multiprocessing=False
        )
        
        return history
    
    def save_model(self, path=None):
        """Save the trained model"""
        if path is None:
            model_dir = self.config['model_save_path']
            os.makedirs(model_dir, exist_ok=True)
            path = os.path.join(
                model_dir,
                f'{self.model_name}_final_model.keras'
            )
        
        self.model.save(path)
        print(f"✓ Model saved to {path}")
        
        # Also save as .h5 for compatibility
        h5_path = path.replace('.keras', '.h5')
        self.model.save(h5_path)
        print(f"✓ Model also saved as {h5_path}")
    
    def unfreeze_for_finetuning(self, unfreeze_layers=20):
        """Unfreeze some layers for fine-tuning"""
        if hasattr(self.model.layers, 'layers') and self.model_name.startswith('efficientnet'):
            # Unfreeze the top layers of the base model
            base_model = self.model.layers[3]  # Adjust index based on your model
            base_model.trainable = True
            
            # Freeze first layers, unfreeze last ones
            for layer in base_model.layers[:-unfreeze_layers]:
                layer.trainable = False
            for layer in base_model.layers[-unfreeze_layers:]:
                layer.trainable = True
            
            # Recompile with lower learning rate
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate'] / 10),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            print(f"✓ Unfrozen last {unfreeze_layers} layers for fine-tuning")