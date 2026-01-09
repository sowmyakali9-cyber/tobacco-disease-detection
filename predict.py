#!/usr/bin/env python3
import argparse
import cv2
import matplotlib.pyplot as plt
from src.prediction import DiseasePredictor

def display_prediction(result, image_path=None):
    """Display prediction results"""
    if 'error' in result:
        print(f"Error: {result['error']}")
        return
    
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(f"\nPredicted Disease: {result['predicted_disease']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    
    print("\nAll Probabilities:")
    for disease, prob in result['all_probabilities'].items():
        print(f"  {disease}: {prob:.2f}%")
    
    # Display image with prediction
    if result['original_image'] is not None:
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(result['original_image'], cv2.COLOR_BGR2RGB))
        plt.title(f"Prediction: {result['predicted_disease']} ({result['confidence']:.2f}%)")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Predict Tobacco Leaf Disease')
    parser.add_argument('image_path', type=str, help='Path to tobacco leaf image')
    parser.add_argument('--model', type=str, help='Path to trained model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = DiseasePredictor(model_path=args.model, config_path=args.config)
    
    # Make prediction
    result = predictor.predict(args.image_path)
    
    # Display results
    display_prediction(result, args.image_path)

if __name__ == "__main__":
    main()