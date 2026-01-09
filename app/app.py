from flask import Flask, render_template, request, jsonify
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append('..')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Try to load the predictor
try:
    from src.prediction import DiseasePredictor
    
    # Try different config paths
    config_paths = ['../config.yaml', '../custom_config.yaml', 'config.yaml']
    config_path = None
    
    for path in config_paths:
        if os.path.exists(path):
            config_path = path
            break
    
    if config_path:
        predictor = DiseasePredictor(config_path=config_path)
        print(f"✓ Disease predictor loaded using config: {config_path}")
    else:
        predictor = DiseasePredictor()
        print("✓ Disease predictor loaded with default config")
    
    predictor_loaded = True
    
except Exception as e:
    print(f"⚠ Warning: Could not load predictor: {e}")
    print("⚠ Running in demo mode")
    predictor_loaded = False
    predictor = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if not file or not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Invalid file type. Please upload an image.'})
    
    try:
        # Save uploaded file
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        file.save(filepath)
        
        if predictor_loaded and predictor:
            try:
                # Make prediction
                result = predictor.predict(filepath)
                
                if 'error' in result:
                    return jsonify({
                        'success': False, 
                        'error': result['error'],
                        'image_url': f'/static/uploads/{filename}'
                    })
                
                response = {
                    'success': True,
                    'image_url': f'/static/uploads/{filename}',
                    'prediction': result['predicted_disease'],
                    'confidence': round(result['confidence'], 2),
                    'method': result.get('method', 'unknown'),
                    'all_predictions': result.get('all_probabilities', {})
                }
                
                return jsonify(response)
            
            except Exception as e:
                return jsonify({
                    'success': False, 
                    'error': f'Prediction error: {str(e)}',
                    'image_url': f'/static/uploads/{filename}'
                })
        else:
            # Demo mode - return simulated prediction
            import random
            diseases = ['bacterial_disease', 'fungal_disease', 'nutrient_disorders', 'viral_diseases']
            chosen_disease = random.choice(diseases)
            
            response = {
                'success': True,
                'image_url': f'/static/uploads/{filename}',
                'prediction': chosen_disease,
                'confidence': round(random.uniform(70, 90), 2),
                'method': 'demo_mode',
                'all_predictions': {d: 25.0 for d in diseases}
            }
            return jsonify(response)
    
    except Exception as e:
        return jsonify({'success': False, 'error': f'Server error: {str(e)}'})

@app.route('/upload_sample', methods=['POST'])
def upload_sample():
    """Upload sample images for training"""
    try:
        data = request.json
        disease_type = data.get('disease_type', 'unknown')
        
        # Create directory for this disease type
        disease_dir = os.path.join('../data/raw', disease_type)
        os.makedirs(disease_dir, exist_ok=True)
        
        # Save sample images (you would implement this based on your needs)
        # This is a placeholder for actual implementation
        
        return jsonify({
            'success': True,
            'message': f'Sample data prepared for {disease_type}',
            'directory': disease_dir
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/train_model', methods=['POST'])
def train_model():
    """Trigger model training from web interface"""
    try:
        import subprocess
        import threading
        
        def run_training():
            try:
                subprocess.run(['python', '../train.py', '--simple'], 
                             cwd='..', capture_output=True, text=True)
            except Exception as e:
                print(f"Training error: {e}")
        
        # Run training in background thread
        thread = threading.Thread(target=run_training)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'message': 'Training started in background. Check console for progress.'
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('../data/raw', exist_ok=True)
    os.makedirs('../models/saved_models', exist_ok=True)
    os.makedirs('../models/model_checkpoints', exist_ok=True)
    
    print("=" * 60)
    print("Tobacco Leaf Disease Detection System")
    print("=" * 60)
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Data folder: ../data/raw")
    print(f"Model folder: ../models/saved_models")
    print("-" * 60)
    print("Access the application at: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)