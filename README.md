# MediPredict AI - Disease Prediction System

A professional medical AI system for predicting Diabetes, Hypertension, and Obesity using machine learning models.

**Developer:** Gaurav Gupta

## Deployment Files

### Essential Files for Render Deployment:
- `app.py` - Main Flask application
- `requirements.txt` - Python dependencies
- `runtime.txt` - Python version specification
- `Procfile` - Process file for deployment
- `gunicorn.conf.py` - Gunicorn configuration
- `models/` - ML model files (*.pkl)
- `templates/` - HTML templates
- `static/` - Static assets (images, CSS, JS)

### API Endpoints:
- `GET /` - Main web interface
- `POST /predict` - Disease prediction API
- `GET /health` - Health check
- `GET /models` - Available models info
- `POST /test` - Debug endpoint

### Usage:
1. Install dependencies: `pip install -r requirements.txt`
2. Run locally: `python app.py`
3. Test API: `python test_api.py`

### API Request Format:
```json
{
    "disease": "diabetes|hypertension|obesity",
    "features": {
        // Disease-specific feature values
    }
}
```

## Deploy to Render:
1. Connect your GitHub repository
2. Select "Web Service"
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `gunicorn app:app`

Built with Flask, scikit-learn, and Bootstrap.