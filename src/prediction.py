import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
import yaml
import os
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class DiseasePredictor:
    def __init__(self, model_path=None, config_path='config.yaml'):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.image_size = tuple(self.config['image_size'])
        self.classes = self.config['classes']
        
        # Try multiple model paths
        if model_path is None:
            possible_paths = [
                os.path.join(self.config['model_save_path'], f"{self.config['model_name']}_final_model.keras"),
                os.path.join(self.config['model_save_path'], f"{self.config['model_name']}_final_model.h5"),
                os.path.join(self.config['model_save_path'], "simple_cnn_final_model.keras"),
                os.path.join(self.config['model_save_path'], "simple_cnn_final_model.h5"),
                os.path.join(self.config['checkpoint_path'], f"{self.config['model_name']}_best_model.keras"),
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if model_path is None or not os.path.exists(model_path):
            print("⚠ Warning: No trained model found. Using simple rule-based classifier.")
            self.model = None
            self.use_rule_based = True
        else:
            try:
                self.model = keras.models.load_model(model_path)
                self.use_rule_based = False
                print(f"✓ Model loaded from {model_path}")
            except Exception as e:
                print(f"⚠ Could not load model: {e}")
                print("⚠ Using rule-based classifier instead")
                self.model = None
                self.use_rule_based = True
    
    def preprocess_image(self, image_path):
        """Preprocess a single image for prediction"""
        try:
            # Read image using PIL first (better error handling)
            pil_img = Image.open(image_path)
            
            # Convert to RGB if necessary
            if pil_img.mode != 'RGB':
                pil_img = pil_img.convert('RGB')
            
            # Convert to numpy array
            img = np.array(pil_img)
            
            # Store original for display
            original = img.copy()
            
            # Resize
            img = cv2.resize(img, self.image_size)
            
            # Normalize
            img = img / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img, original
        
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            raise
    
    def predict_with_model(self, image_path):
        """Predict disease using trained model"""
        try:
            # Preprocess image
            processed_img, original_img = self.preprocess_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_img, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            # Get class name
            class_name = self.classes[str(predicted_class)]
            
            # Get all probabilities
            all_probabilities = {}
            for class_id, class_label in self.classes.items():
                all_probabilities[class_label] = predictions[0][int(class_id)] * 100
            
            result = {
                'predicted_disease': class_name,
                'confidence': float(confidence),
                'all_probabilities': all_probabilities,
                'original_image': original_img,
                'method': 'trained_model'
            }
            
            return result
        
        except Exception as e:
            print(f"Model prediction error: {e}")
            raise
    
    def predict_rule_based(self, image_path):
        """Rule-based prediction for when no model is available"""
        try:
            # Preprocess image
            processed_img, original_img = self.preprocess_image(image_path)
            img = processed_img[0] * 255  # Convert back to 0-255 scale
            
            # Extract features
            mean_color = np.mean(img, axis=(0, 1))
            std_color = np.std(img, axis=(0, 1))
            
            # Convert to HSV for better color analysis
            img_hsv = cv2.cvtColor((img).astype(np.uint8), cv2.COLOR_RGB2HSV)
            mean_hsv = np.mean(img_hsv, axis=(0, 1))
            
            # Simple rule-based classification
            # These are example rules - you should adjust based on your data
            
            # Check for reddish tones (bacterial)
            if mean_color[0] > mean_color[1] + 20 and mean_color[0] > mean_color[2] + 20:
                disease = 'bacterial_disease'
                confidence = 75.0
            
            # Check for yellowish tones (fungal)
            elif mean_color[0] > 150 and mean_color[1] > 150 and mean_color[2] < 100:
                disease = 'fungal_disease'
                confidence = 70.0
            
            # Check for pale colors (nutrient)
            elif np.mean(mean_color) > 180:  # Very light
                disease = 'nutrient_disorders'
                confidence = 65.0
            
            # Check for mosaic pattern (viral) - high std indicates pattern
            elif std_color.mean() > 50:
                disease = 'viral_diseases'
                confidence = 68.0
            
            else:
                # Default to random with low confidence
                diseases = list(self.classes.values())
                disease = np.random.choice(diseases)
                confidence = 50.0
            
            # Create all probabilities
            all_probabilities = {}
            for class_label in self.classes.values():
                if class_label == disease:
                    all_probabilities[class_label] = confidence
                else:
                    all_probabilities[class_label] = (100 - confidence) / (len(self.classes) - 1)
        
            result = {
                'predicted_disease': disease,
                'confidence': confidence,
                'all_probabilities': all_probabilities,
                'original_image': original_img,
                'method': 'rule_based'
            }
            
            return result
        
        except Exception as e:
            print(f"Rule-based prediction error: {e}")
            raise
    
    def predict(self, image_path):
        """Predict disease from image"""
        try:
            if self.use_rule_based or self.model is None:
                return self.predict_rule_based(image_path)
            else:
                return self.predict_with_model(image_path)
        
        except Exception as e:
            return {
                'error': str(e),
                'predicted_disease': 'unknown',
                'confidence': 0.0,
                'all_probabilities': {v: 25.0 for v in self.classes.values()}
            }
    
    def predict_batch(self, image_paths):
        """Predict diseases for multiple images"""
        results = []
        
        for image_path in image_paths:
            result = self.predict(image_path)
            result['image_path'] = image_path
            results.append(result)
        
        return results