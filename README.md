# Docker Labs - Iris Classifier API
**Modified by Sushma for MLOps Assignment**

## Modifications from Original Lab

### 1. **Model Enhancement**
- Original: Single RandomForest classifier
- **My Version**: 
  - Comparison between RandomForest and GradientBoosting
  - Automatically selects best performing model
  - **NEW:** Comprehensive metrics (accuracy, precision, recall, F1, confusion matrix)

### 2. **API Development**
- Original: CLI-only script
- **My Version**: 
  - RESTful Flask API with multiple endpoints
  - **NEW:** Single and batch prediction endpoints
  - **NEW:** Confidence scores and probability distributions
  - **NEW:** Dedicated metrics endpoint
  - Health check endpoint for container monitoring

### 3. **Error Handling & Validation**
- Original: Minimal error handling
- **My Version**:
  - **NEW:** Comprehensive input validation
  - **NEW:** Detailed error messages
  - **NEW:** Logging for all predictions and errors

### 4. **Docker Optimization**
- Original: Basic Dockerfile
- **My Version**: 
  - Optimized single-stage build with health checks
  - Added `.dockerignore` for build optimization
  - **NEW:** Docker volumes for model persistence

### 5. **Deployment Simplification**
- Original: Manual docker commands
- **My Version**: docker-compose for one-command deployment

## Quick Start
```bash
# Build and run
docker-compose up --build

# Test the API
curl http://localhost:5001
```

## API Endpoints

### 1. **GET /** - API Information
```bash
curl http://localhost:5001
```

### 2. **POST /predict** - Single Prediction
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

Response:
```json
{
  "class_name": "setosa",
  "confidence": 1.0,
  "model_used": "RandomForest",
  "prediction": 0,
  "probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

### 3. **POST /predict/batch** - Batch Predictions
```bash
curl -X POST http://localhost:5001/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      [5.1, 3.5, 1.4, 0.2],
      [6.7, 3.0, 5.2, 2.3],
      [5.8, 2.7, 4.1, 1.0]
    ]
  }'
```

### 4. **GET /metrics** - Model Performance Metrics
```bash
curl http://localhost:5001/metrics
```

### 5. **GET /health** - Health Check
```bash
curl http://localhost:5001/health
```

## Feature Comparison

| Feature | Original | Modified |
|---------|----------|----------|
| Models | 1 (RandomForest) | 2 (RF + GradientBoosting) |
| API | None | Flask REST API |
| Endpoints | 0 | 5 |
| Predictions | Single only | Single + Batch (up to 100) |
| Metrics | Accuracy only | Accuracy, Precision, Recall, F1, Confusion Matrix |
| Confidence Scores | No | Yes |
| Input Validation | Minimal | Comprehensive |
| Error Handling | Basic | Detailed with logging |
| Health Check | None | Included |
| Model Persistence | None | Docker volumes |
| Logging | None | Full request/prediction logging |

## Technical Stack
- Python 3.9 (Slim for optimized footprint)
- Flask for REST API
- Scikit-learn for ML models
- Docker with health checks and volumes
- Docker Compose for orchestration
- Comprehensive logging system

## Error Handling Examples

Invalid input:
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5]}'
```

Response:
```json
{
  "error": "Expected 4 features, got 2",
  "expected_format": "[sepal_length, sepal_width, petal_length, petal_width]"
}
```