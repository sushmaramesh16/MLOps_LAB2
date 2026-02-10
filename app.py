from flask import Flask, request, jsonify
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os
import logging
from datetime import datetime

app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Train models on startup
def train_models():
    logger.info("Starting model training...")
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train RandomForest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    # Train GradientBoosting
    gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    
    # Calculate metrics for both models
    rf_metrics = {
        'accuracy': float(accuracy_score(y_test, rf_pred)),
        'precision': float(precision_score(y_test, rf_pred, average='weighted')),
        'recall': float(recall_score(y_test, rf_pred, average='weighted')),
        'f1_score': float(f1_score(y_test, rf_pred, average='weighted')),
        'confusion_matrix': confusion_matrix(y_test, rf_pred).tolist()
    }
    
    gb_metrics = {
        'accuracy': float(accuracy_score(y_test, gb_pred)),
        'precision': float(precision_score(y_test, gb_pred, average='weighted')),
        'recall': float(recall_score(y_test, gb_pred, average='weighted')),
        'f1_score': float(f1_score(y_test, gb_pred, average='weighted')),
        'confusion_matrix': confusion_matrix(y_test, gb_pred).tolist()
    }
    
    # Save both models
    joblib.dump(rf_model, 'rf_model.pkl')
    joblib.dump(gb_model, 'gb_model.pkl')
    
    best_model_name = 'GradientBoosting' if gb_metrics['accuracy'] > rf_metrics['accuracy'] else 'RandomForest'
    logger.info(f"Model training complete. Best model: {best_model_name}")
    
    return {
        'random_forest_metrics': rf_metrics,
        'gradient_boosting_metrics': gb_metrics,
        'best_model': best_model_name,
        'training_date': datetime.now().isoformat()
    }

# Train on startup
results = train_models()
best_model = joblib.load('gb_model.pkl' if results['best_model'] == 'GradientBoosting' else 'rf_model.pkl')

@app.route('/')
def home():
    return jsonify({
        'message': 'Iris Classifier API - Modified by Sushma',
        'version': '2.0',
        'training_results': results,
        'endpoints': {
            '/': 'API information',
            '/predict': 'POST - Single prediction',
            '/predict/batch': 'POST - Batch predictions',
            '/metrics': 'GET - Detailed model metrics',
            '/health': 'GET - Health check'
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if not data:
            logger.warning("No JSON data provided")
            return jsonify({'error': 'No JSON data provided'}), 400
        
        features = data.get('features', [])
        
        # Validate input
        if not isinstance(features, list):
            return jsonify({'error': 'Features must be a list'}), 400
        
        if len(features) != 4:
            return jsonify({
                'error': f'Expected 4 features, got {len(features)}',
                'expected_format': '[sepal_length, sepal_width, petal_length, petal_width]'
            }), 400
        
        # Validate all features are numbers
        try:
            features = [float(f) for f in features]
        except (ValueError, TypeError):
            return jsonify({'error': 'All features must be numeric values'}), 400
        
        prediction = best_model.predict([features])[0]
        probability = best_model.predict_proba([features])[0]
        iris = load_iris()
        
        logger.info(f"Prediction made: {iris.target_names[prediction]} with confidence {max(probability):.2f}")
        
        return jsonify({
            'prediction': int(prediction),
            'class_name': iris.target_names[prediction],
            'confidence': float(max(probability)),
            'probabilities': {
                iris.target_names[i]: float(prob) 
                for i, prob in enumerate(probability)
            },
            'model_used': results['best_model']
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    try:
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'JSON body must contain "samples" array'}), 400
        
        samples = data['samples']
        
        if not isinstance(samples, list):
            return jsonify({'error': 'Samples must be a list'}), 400
        
        if len(samples) == 0:
            return jsonify({'error': 'Samples list cannot be empty'}), 400
        
        if len(samples) > 100:
            return jsonify({'error': 'Maximum 100 samples per batch'}), 400
        
        # Validate all samples
        for i, sample in enumerate(samples):
            if not isinstance(sample, list) or len(sample) != 4:
                return jsonify({
                    'error': f'Sample {i} invalid',
                    'expected_format': 'Each sample must be [sepal_length, sepal_width, petal_length, petal_width]'
                }), 400
        
        predictions = best_model.predict(samples)
        probabilities = best_model.predict_proba(samples)
        iris = load_iris()
        
        results_list = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            results_list.append({
                'sample_index': i,
                'prediction': int(pred),
                'class_name': iris.target_names[pred],
                'confidence': float(max(probs)),
                'probabilities': {
                    iris.target_names[j]: float(prob) 
                    for j, prob in enumerate(probs)
                }
            })
        
        logger.info(f"Batch prediction made for {len(samples)} samples")
        
        return jsonify({
            'total_samples': len(samples),
            'predictions': results_list,
            'model_used': results['best_model']
        })
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/metrics')
def metrics():
    return jsonify({
        'training_metrics': results,
        'model_comparison': {
            'winner': results['best_model'],
            'random_forest_accuracy': results['random_forest_metrics']['accuracy'],
            'gradient_boosting_accuracy': results['gradient_boosting_metrics']['accuracy']
        }
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': best_model is not None
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)