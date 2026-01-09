#!/usr/bin/env python3
import os
import sys
import yaml
import argparse
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('./src')

def main():
    parser = argparse.ArgumentParser(description='Train Tobacco Leaf Disease Classification Model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--epochs', type=int, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--simple', action='store_true', help='Use simple CNN model')
    args = parser.parse_args()
    
    # Check if config file exists
    if not os.path.exists(args.config):
        print(f"Error: Config file '{args.config}' not found!")
        print("Creating default config...")
        create_default_config(args.config)
    
    # Load configuration
    try:
        with open(args.config, 'r') as file:
            config = yaml.safe_load(file)
    except Exception as e:
        print(f"Error loading config: {e}")
        return
    
    # Update config with command line arguments
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    
    # Force simple model if requested
    if args.simple:
        config['model_name'] = 'simple_cnn'
    
    print("=" * 60)
    print("Tobacco Leaf Disease Classification Training")
    print("=" * 60)
    print(f"Model: {config['model_name']}")
    print(f"Image size: {config['image_size']}")
    print(f"Classes: {list(config['classes'].values())}")
    print("-" * 60)
    
    try:
        from data_preprocessing import DataPreprocessor
        from model_training import TobaccoDiseaseModel
        from model_evaluation import ModelEvaluator
        import tensorflow as tf
        
        # Step 1: Prepare data
        print("\n1. Preparing data...")
        preprocessor = DataPreprocessor(args.config)
        
        try:
            (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.prepare_datasets()
        except ValueError as e:
            print(f"Data loading error: {e}")
            print("\nCreating sample dataset for testing...")
            create_sample_dataset(config)
            (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.prepare_datasets()
        
        print(f"✓ Training samples: {len(X_train)}")
        print(f"✓ Validation samples: {len(X_val)}")
        print(f"✓ Test samples: {len(X_test)}")
        
        # Step 2: Create model
        print("\n2. Creating model...")
        model_builder = TobaccoDiseaseModel(args.config)
        
        # Use simple model for small datasets
        if len(X_train) < 100:
            print("Small dataset detected, using simple CNN model")
            model = model_builder.create_simple_model()
        else:
            model = model_builder.create_model()
        
        model_builder.model = model
        model_builder.compile_model()
        
        # Display model summary
        model.summary()
        
        # Step 3: Create data generators
        print("\n3. Creating data generators...")
        train_generator, val_generator = preprocessor.create_data_generators(
            X_train, y_train, X_val, y_val
        )
        
        # Step 4: Train model
        print("\n4. Training model...")
        history = model_builder.train(train_generator, val_generator)
        
        # Step 5: Save model
        print("\n5. Saving model...")
        model_builder.save_model()
        
        # Step 6: Evaluate model
        print("\n6. Evaluating model...")
        evaluator = ModelEvaluator(model, args.config)
        
        # Plot training history
        try:
            evaluator.plot_training_history(history)
        except:
            print("Could not plot training history")
        
        # Evaluate on test set
        try:
            evaluation_results = evaluator.evaluate(X_test, y_test)
            print(f"\n✓ Training completed successfully!")
            print(f"✓ Model saved to: {config['model_save_path']}")
            if 'accuracy' in evaluation_results:
                print(f"✓ Test Accuracy: {evaluation_results['accuracy']:.4f}")
        except:
            print("\n✓ Training completed!")
            print("Could not evaluate on test set (insufficient data)")
        
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()

def create_default_config(config_path):
    """Create a default configuration file"""
    default_config = {
        'model_name': 'simple_cnn',
        'image_size': [128, 128],
        'batch_size': 8,
        'epochs': 50,
        'learning_rate': 0.0005,
        'num_classes': 4,
        'data_path': './data/raw',
        'classes': {
            '0': 'bacterial_disease',
            '1': 'fungal_disease',
            '2': 'nutrient_disorders',
            '3': 'viral_diseases'
        },
        'use_augmentation': True,
        'validation_split': 0.2,
        'test_split': 0.1,
        'early_stopping_patience': 10,
        'augmentation_factor': 3,
        'model_save_path': './models/saved_models/',
        'checkpoint_path': './models/model_checkpoints/',
        'processed_data_path': './data/processed/'
    }
    
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as file:
        yaml.dump(default_config, file)
    print(f"Default config created at: {config_path}")

def create_sample_dataset(config):
    """Create sample dataset for testing"""
    import cv2
    import numpy as np
    import os
    
    print("Creating sample dataset...")
    
    for class_idx, class_name in config['classes'].items():
        class_dir = os.path.join(config['data_path'], class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Create 20 sample images for each class
        for i in range(20):
            # Create different patterns for each class
            img = np.zeros((128, 128, 3), dtype=np.uint8)
            
            if class_name == 'bacterial_disease':
                # Reddish spots pattern
                img[:, :] = [100, 50, 50]  # Dark red background
                for _ in range(50):
                    x, y = np.random.randint(0, 128, 2)
                    cv2.circle(img, (x, y), np.random.randint(1, 5), 
                              [255, 100, 100], -1)
            
            elif class_name == 'fungal_disease':
                # Yellowish patches pattern
                img[:, :] = [50, 100, 50]  # Greenish background
                for _ in range(30):
                    x, y = np.random.randint(0, 128, 2)
                    radius = np.random.randint(3, 10)
                    cv2.circle(img, (x, y), radius, 
                              [200, 200, 100], -1)
            
            elif class_name == 'nutrient_disorders':
                # Pale yellow pattern
                img[:, :] = [150, 150, 100]  # Yellowish background
                # Add vein-like structures
                for _ in range(10):
                    x1, y1 = np.random.randint(0, 128, 2)
                    x2, y2 = np.random.randint(0, 128, 2)
                    cv2.line(img, (x1, y1), (x2, y2), 
                            [100, 100, 50], 2)
            
            elif class_name == 'viral_diseases':
                # Mosaic pattern
                img[:, :] = [80, 80, 80]  # Gray background
                # Add mosaic pattern
                for x in range(0, 128, 16):
                    for y in range(0, 128, 16):
                        color = np.random.choice([50, 150])
                        img[x:x+16, y:y+16] = [color, color, color]
            
            # Add some noise for realism
            noise = np.random.randint(-20, 20, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Save image
            img_path = os.path.join(class_dir, f'sample_{i}.jpg')
            cv2.imwrite(img_path, img)
    
    print(f"✓ Created 20 sample images for each of {len(config['classes'])} classes")
    print(f"✓ Total images: {20 * len(config['classes'])}")

if __name__ == "__main__":
    main()