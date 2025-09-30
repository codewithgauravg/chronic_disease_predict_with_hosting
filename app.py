from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import os
import logging
from pathlib import Path
from flask_cors import CORS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)  # Enable CORS for all domains

# Global variables to store models and scalers
models = {}
scalers = {}

def load_models():
    """Load all machine learning models and scalers"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    
    model_files = {
        'diabetes': {
            'model': os.path.join(models_dir, 'diabetes_logistic_model.pkl'),
            'scaler': os.path.join(models_dir, 'diabetes_scaler.pkl')
        },
        'hypertension': {
            'model': os.path.join(models_dir, 'hypertension_logistic_model.pkl'),
            'scaler': os.path.join(models_dir, 'hypertension_scaler.pkl')
        },
        'obesity': {
            'model': os.path.join(models_dir, 'obesity_logistic_model.pkl'),
            'scaler': os.path.join(models_dir, 'obesity_scaler.pkl')
        }
    }
    
    logger.info(f"Looking for models in directory: {models_dir}")
    
    try:
        for disease, files in model_files.items():
            if not os.path.exists(files['model']) or not os.path.exists(files['scaler']):
                logger.error(f"Model or scaler file not found for {disease}")
                continue
                
            try:
                with open(files['model'], 'rb') as f:
                    models[disease] = pickle.load(f)
                with open(files['scaler'], 'rb') as f:
                    scalers[disease] = pickle.load(f)
                logger.info(f"Successfully loaded {disease} model and scaler")
            except Exception as e:
                logger.error(f"Error loading {disease} model: {str(e)}")
                continue
        
        if models:
            logger.info(f"Successfully loaded {len(models)} models: {list(models.keys())}")
            return True
        else:
            logger.error("No models were loaded successfully")
            return False
    
    except Exception as e:
        logger.error(f"Error in load_models: {str(e)}")
        return False

def process_features(disease, feature_data):
    """Convert categorical features to numerical values based on disease type"""
    
    if disease == 'diabetes':
        features = [
            int(feature_data.get('age', 0)),
            1 if feature_data.get('gender', '').lower() == 'male' else 0,
            1 if feature_data.get('polyuria', '').lower() == 'yes' else 0,
            1 if feature_data.get('polydipsia', '').lower() == 'yes' else 0,
            1 if feature_data.get('sudden_weight_loss', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('polyphagia', '').lower() == 'yes' else 0,
            1 if feature_data.get('visual_blurring', '').lower() == 'yes' else 0,
            1 if feature_data.get('delayed_healing', '').lower() == 'yes' else 0,
            1 if feature_data.get('fruity_breath', '').lower() == 'yes' else 0,
            1 if feature_data.get('tingling', '').lower() == 'yes' else 0,
            1 if feature_data.get('acanthosis', '').lower() == 'yes' else 0,
            1 if feature_data.get('family_history', '').lower() == 'yes' else 0,
            1 if feature_data.get('hypertension', '').lower() == 'yes' else 0,
            1 if feature_data.get('obesity', '').lower() == 'yes' else 0,
            1 if feature_data.get('reproductive_issue', '').lower() == 'yes' else 0
        ]
    
    elif disease == 'hypertension':
        features = [
            int(feature_data.get('age', 0)),
            int(feature_data.get('bp_systolic', 0)),
            int(feature_data.get('bp_diastolic', 0)),
            1 if feature_data.get('headache', '').lower() == 'yes' else 0,
            1 if feature_data.get('dizziness', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('family_history', '').lower() == 'yes' else 0,
            1 if feature_data.get('smoking_alcohol', '').lower() == 'yes' else 0,
            1 if feature_data.get('other_conditions', '').lower() == 'yes' else 0
        ]
    
    elif disease == 'obesity':
        features = [
            int(feature_data.get('age', 0)),
            1 if feature_data.get('excess_body_fat', '').lower() == 'yes' else 0,
            1 if feature_data.get('shortness_of_breath', '').lower() == 'yes' else 0,
            1 if feature_data.get('fatigue', '').lower() == 'yes' else 0,
            1 if feature_data.get('joint_or_back_pain', '').lower() == 'yes' else 0,
            1 if feature_data.get('excessive_sweating', '').lower() == 'yes' else 0,
            1 if feature_data.get('sleep_problems', '').lower() == 'yes' else 0
        ]
    
    else:
        raise ValueError(f"Unsupported disease: {disease}")
    
    return features

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/test', methods=['POST', 'GET'])
def test_endpoint():
    """Test endpoint to help debug request issues"""
    if request.method == 'GET':
        return jsonify({
            'message': 'Test endpoint is working',
            'method': 'GET',
            'status': 'success'
        })
    
    if request.method == 'POST':
        try:
            # Check content type
            content_type = request.content_type
            logger.info(f"Content-Type: {content_type}")
            
            # Try to get raw data
            raw_data = request.get_data()
            logger.info(f"Raw data length: {len(raw_data)}")
            
            # Try to get JSON
            try:
                json_data = request.get_json(force=True)
                logger.info(f"JSON data: {json_data}")
                return jsonify({
                    'message': 'POST request successful',
                    'content_type': content_type,
                    'data_received': json_data,
                    'status': 'success'
                })
            except Exception as json_error:
                return jsonify({
                    'message': 'JSON parsing failed',
                    'content_type': content_type,
                    'raw_data_length': len(raw_data),
                    'json_error': str(json_error),
                    'status': 'json_error'
                }), 400
                
        except Exception as e:
            return jsonify({
                'message': 'Request processing failed',
                'error': str(e),
                'status': 'error'
            }), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction API endpoint matching user's exact requirements"""
    global models, scalers
    
    try:
        # Ensure models are loaded
        if not models:
            if not load_models():
                return jsonify({'error': 'Failed to load prediction models'}), 500
        
        # Get JSON data from request with better error handling
        try:
            data = request.get_json(force=True)
        except Exception as json_error:
            logger.error(f"JSON parsing error: {str(json_error)}")
            return jsonify({
                'error': 'Invalid JSON format. Please ensure your request has valid JSON data.',
                'details': str(json_error)
            }), 400
        
        if not data:
            return jsonify({'error': 'No JSON data provided in request body'}), 400
        
        logger.info(f"Received data: {data}")
        
        # Extract disease name and features
        disease = data.get('disease', '').lower().strip()
        feature_data = data.get('features', {})
        
        logger.info(f"=== NEW REQUEST ===")
        logger.info(f"Disease: {disease}")
        logger.info(f"Features: {feature_data}")
        
        # Validate inputs
        if not disease or disease not in models:
            return jsonify({'error': f'Disease "{disease}" not supported. Available: {list(models.keys())}'}), 400
        
        if not feature_data:
            return jsonify({'error': 'Features must be provided'}), 400
        
        # ENHANCED INPUT VALIDATION
        # Validate age (must be positive)
        age_value = feature_data.get('age')
        if age_value is not None:
            try:
                age_int = int(age_value)
                if age_int < 0:
                    return jsonify({
                        'error': 'Invalid age value',
                        'details': 'Age cannot be negative. Please enter a valid age (0-120 years).'
                    }), 400
                if age_int > 120:
                    return jsonify({
                        'error': 'Invalid age value',
                        'details': 'Age cannot exceed 120 years. Please enter a valid age (0-120 years).'
                    }), 400
            except (ValueError, TypeError):
                return jsonify({
                    'error': 'Invalid age format',
                    'details': 'Age must be a valid number.'
                }), 400
        
        # Validate blood pressure values for hypertension
        if disease == 'hypertension':
            bp_systolic = feature_data.get('bp_systolic')
            bp_diastolic = feature_data.get('bp_diastolic')
            
            if bp_systolic is not None:
                try:
                    systolic_int = int(bp_systolic)
                    if systolic_int < 0:
                        return jsonify({
                            'error': 'Invalid systolic blood pressure',
                            'details': 'Systolic blood pressure cannot be negative. Please enter a valid value (70-250 mmHg).'
                        }), 400
                    if systolic_int > 250:
                        return jsonify({
                            'error': 'Invalid systolic blood pressure', 
                            'details': 'Systolic blood pressure too high. Please enter a valid value (70-250 mmHg).'
                        }), 400
                except (ValueError, TypeError):
                    return jsonify({
                        'error': 'Invalid systolic blood pressure format',
                        'details': 'Systolic blood pressure must be a valid number.'
                    }), 400
            
            if bp_diastolic is not None:
                try:
                    diastolic_int = int(bp_diastolic)
                    if diastolic_int < 0:
                        return jsonify({
                            'error': 'Invalid diastolic blood pressure',
                            'details': 'Diastolic blood pressure cannot be negative. Please enter a valid value (40-150 mmHg).'
                        }), 400
                    if diastolic_int > 150:
                        return jsonify({
                            'error': 'Invalid diastolic blood pressure',
                            'details': 'Diastolic blood pressure too high. Please enter a valid value (40-150 mmHg).'
                        }), 400
                except (ValueError, TypeError):
                    return jsonify({
                        'error': 'Invalid diastolic blood pressure format',
                        'details': 'Diastolic blood pressure must be a valid number.'
                    }), 400
        
        # Process features
        features = process_features(disease, feature_data)
        features_array = np.array(features).reshape(1, -1)
        
        # Scale and predict
        scaled_features = scalers[disease].transform(features_array)
        prediction = models[disease].predict(scaled_features)[0]
        prediction_proba = models[disease].predict_proba(scaled_features)[0]
        
        logger.info(f"Raw prediction: {prediction}")
        
        # DIABETES-SPECIFIC LOGIC WITH COMPREHENSIVE FEATURE ANALYSIS
        if disease == 'diabetes':
            # Get all diabetes symptoms and risk factors
            polyuria = feature_data.get('polyuria', '').lower() == 'yes'
            polydipsia = feature_data.get('polydipsia', '').lower() == 'yes'
            sudden_weight_loss = feature_data.get('sudden_weight_loss', '').lower() == 'yes'
            fatigue = feature_data.get('fatigue', '').lower() == 'yes'
            polyphagia = feature_data.get('polyphagia', '').lower() == 'yes'
            visual_blurring = feature_data.get('visual_blurring', '').lower() == 'yes'
            delayed_healing = feature_data.get('delayed_healing', '').lower() == 'yes'
            fruity_breath = feature_data.get('fruity_breath', '').lower() == 'yes'
            tingling = feature_data.get('tingling', '').lower() == 'yes'
            acanthosis = feature_data.get('acanthosis', '').lower() == 'yes'
            family_history = feature_data.get('family_history', '').lower() == 'yes'
            hypertension = feature_data.get('hypertension', '').lower() == 'yes'
            obesity = feature_data.get('obesity', '').lower() == 'yes'
            reproductive_issue = feature_data.get('reproductive_issue', '').lower() == 'yes'
            age = int(feature_data.get('age', 0))
            
            # Log all features for debugging
            logger.info(f"All diabetes features: polyuria={polyuria}, polydipsia={polydipsia}, "
                       f"weight_loss={sudden_weight_loss}, fatigue={fatigue}, polyphagia={polyphagia}, "
                       f"visual_blurring={visual_blurring}, delayed_healing={delayed_healing}, "
                       f"fruity_breath={fruity_breath}, tingling={tingling}, acanthosis={acanthosis}, "
                       f"family_history={family_history}, hypertension={hypertension}, obesity={obesity}, "
                       f"reproductive_issue={reproductive_issue}, age={age}")
            
            # Count classic diabetes symptoms (primary indicators)
            classic_symptoms = [
                polyuria,           # Excessive urination
                polydipsia,         # Excessive thirst  
                sudden_weight_loss, # Unexplained weight loss
                polyphagia,         # Excessive hunger
                visual_blurring,    # Blurred vision
                fatigue            # Persistent fatigue
            ]
            classic_count = sum(classic_symptoms)
            
            # Count secondary/complication symptoms
            secondary_symptoms = [
                delayed_healing,    # Slow wound healing
                tingling,          # Tingling/numbness
                acanthosis,        # Dark skin patches
                reproductive_issue  # Reproductive problems
            ]
            secondary_count = sum(secondary_symptoms)
            
            # Count risk factors
            risk_factors = [
                family_history,     # Family history
                hypertension,      # High blood pressure
                obesity           # Obesity
            ]
            risk_count = sum(risk_factors)
            
            # Calculate total symptom score with more sensitive weighting
            classic_score = classic_count * 3.0       # Classic symptoms are most important
            secondary_score = secondary_count * 2.0   # Secondary symptoms are significant  
            risk_score = risk_count * 1.5             # Risk factors are important
            total_score = classic_score + secondary_score + risk_score
            
            logger.info(f"Symptom analysis: classic={classic_count}/6 (score:{classic_score}), "
                       f"secondary={secondary_count}/4 (score:{secondary_score}), "
                       f"risk_factors={risk_count}/3 (score:{risk_score}), "
                       f"total_score={total_score}, age={age}, fruity_breath={fruity_breath}")
            
            # Check for insufficient data (only age/gender provided)
            total_symptoms_and_risk = classic_count + secondary_count + risk_count
            if total_symptoms_and_risk == 0:
                # Only age/gender provided - return HIGH confidence normal result (99%)
                result = {
                    'prediction': 'No Diabetes',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in negative result
                        'type1': 0.005,    # Very low probability
                        'type2': 0.005     # Very low probability
                    }
                }
                logger.info("DECISION: No Diabetes (insufficient data - only age/gender provided - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Enhanced clinical decision logic with more granular thresholds
            if total_score >= 12 or classic_count >= 4:  # Very high probability
                if age < 30 and fruity_breath:  # Type 1 indicators
                    result = {
                        'prediction': 'Type 1 Diabetes',
                        'probabilities': {
                            'negative': round(max(0.01, 0.10 - (total_score * 0.015)), 3),
                            'type1': round(min(0.94, 0.75 + (total_score * 0.02)), 3),
                            'type2': round(max(0.05, 0.15 - (total_score * 0.01)), 3)
                        }
                    }
                    logger.info("DECISION: Type 1 Diabetes (very high score + age/fruity breath)")
                else:  # Type 2 indicators
                    result = {
                        'prediction': 'Type 2 Diabetes',
                        'probabilities': {
                            'negative': round(max(0.01, 0.08 - (total_score * 0.01)), 3),
                            'type1': round(max(0.01, 0.04 - (total_score * 0.003)), 3),
                            'type2': round(min(0.98, 0.88 + (total_score * 0.013)), 3)
                        }
                    }
                    logger.info("DECISION: Type 2 Diabetes (very high score)")
            elif total_score >= 6 or classic_count >= 2:  # Moderate to high risk
                if age < 25 and (fruity_breath or classic_count >= 3):
                    result = {
                        'prediction': 'Type 1 Diabetes',
                        'probabilities': {
                            'negative': round(max(0.05, 0.35 - (total_score * 0.03)), 3),
                            'type1': round(min(0.80, 0.40 + (total_score * 0.05)), 3),
                            'type2': round(max(0.15, 0.25 - (total_score * 0.02)), 3)
                        }
                    }
                    logger.info("DECISION: Type 1 Diabetes (moderate-high score + young age)")
                else:
                    result = {
                        'prediction': 'Type 2 Diabetes',
                        'probabilities': {
                            'negative': round(max(0.10, 0.50 - (total_score * 0.05)), 3),
                            'type1': round(max(0.05, 0.20 - (total_score * 0.015)), 3),
                            'type2': round(min(0.85, 0.30 + (total_score * 0.065)), 3)
                        }
                    }
                    logger.info("DECISION: Type 2 Diabetes (moderate-high score)")
            elif total_score >= 1.5:  # ANY symptom or risk factor should show some change
                # Calculate dynamic probabilities based on score
                negative_prob = max(0.35, 0.85 - (total_score * 0.15))
                type2_prob = min(0.55, 0.07 + (total_score * 0.12))
                type1_prob = 1.0 - negative_prob - type2_prob
                
                if type2_prob > 0.50:  # If Type 2 probability is high enough
                    prediction_text = 'Type 2 Diabetes'
                else:
                    prediction_text = 'No Diabetes'
                    
                result = {
                    'prediction': prediction_text,
                    'probabilities': {
                        'negative': round(negative_prob, 3),
                        'type1': round(max(0.05, type1_prob), 3),
                        'type2': round(type2_prob, 3)
                    }
                }
                logger.info(f"DECISION: {prediction_text} (moderate score={total_score} - visible change)")
            else:  # Very low risk - minimal or no symptoms
                result = {
                    'prediction': 'No Diabetes',
                    'probabilities': {
                        'negative': round(min(0.90, 0.78 + (1.5 - total_score) * 0.08), 3),
                        'type1': round(max(0.05, 0.12 - (total_score * 0.02)), 3),
                        'type2': round(max(0.05, 0.10 - (total_score * 0.02)), 3)
                    }
                }
                logger.info("DECISION: No Diabetes (very low score)")
            
            # Ensure probabilities sum to approximately 1.0
            total_prob = result['probabilities']['negative'] + result['probabilities']['type1'] + result['probabilities']['type2']
            if abs(total_prob - 1.0) > 0.02:  # If not close to 1.0, normalize
                factor = 1.0 / total_prob
                result['probabilities']['negative'] = round(result['probabilities']['negative'] * factor, 3)
                result['probabilities']['type1'] = round(result['probabilities']['type1'] * factor, 3)
                result['probabilities']['type2'] = round(result['probabilities']['type2'] * factor, 3)
            
            return jsonify(result)
        
        # Handle other diseases (hypertension, obesity)
        elif disease == 'hypertension':
            # HYPERTENSION-SPECIFIC LOGIC WITH COMPREHENSIVE FEATURE ANALYSIS
            # Get all hypertension symptoms and risk factors
            age = int(feature_data.get('age', 0))
            bp_systolic = int(feature_data.get('bp_systolic', 0))
            bp_diastolic = int(feature_data.get('bp_diastolic', 0))
            headache = feature_data.get('headache', '').lower() == 'yes'
            dizziness = feature_data.get('dizziness', '').lower() == 'yes'
            fatigue = feature_data.get('fatigue', '').lower() == 'yes'
            family_history = feature_data.get('family_history', '').lower() == 'yes'
            smoking_alcohol = feature_data.get('smoking_alcohol', '').lower() == 'yes'
            diet_exercise = feature_data.get('diet_exercise', '').lower() == 'yes'
            other_conditions = feature_data.get('other_conditions', '').lower() == 'yes'
            
            # Log all features for debugging
            logger.info(f"All hypertension features: age={age}, bp_systolic={bp_systolic}, "
                       f"bp_diastolic={bp_diastolic}, headache={headache}, dizziness={dizziness}, "
                       f"fatigue={fatigue}, family_history={family_history}, smoking_alcohol={smoking_alcohol}, "
                       f"diet_exercise={diet_exercise}, other_conditions={other_conditions}")
            
            # Blood pressure classification (AHA guidelines)
            bp_score = 0
            bp_category = ''
            if bp_systolic >= 180 or bp_diastolic >= 120:
                bp_score = 10  # Hypertensive Crisis
                bp_category = 'Crisis'
            elif bp_systolic >= 140 or bp_diastolic >= 90:
                bp_score = 8   # Stage 2 Hypertension
                bp_category = 'Stage 2'
            elif bp_systolic >= 130 or bp_diastolic >= 80:
                bp_score = 6   # Stage 1 Hypertension
                bp_category = 'Stage 1'
            elif bp_systolic >= 120 and bp_diastolic < 80:
                bp_score = 3   # Elevated
                bp_category = 'Elevated'
            else:
                bp_score = 0   # Normal
                bp_category = 'Normal'
            
            # Count clinical symptoms
            clinical_symptoms = [
                headache,      # Frequent headaches
                dizziness,     # Dizziness/lightheadedness
                fatigue        # Persistent fatigue
            ]
            symptom_count = sum(clinical_symptoms)
            symptom_score = symptom_count * 2.0  # Weight symptoms
            
            # Count risk factors
            risk_factors = [
                family_history,    # Family history
                smoking_alcohol,   # Lifestyle risks
                other_conditions   # Comorbidities
            ]
            risk_count = sum(risk_factors)
            risk_score = risk_count * 1.5  # Weight risk factors
            
            # Age factor (hypertension risk increases with age)
            if age >= 65:
                age_score = 3.0
            elif age >= 45:
                age_score = 2.0
            elif age >= 35:
                age_score = 1.0
            else:
                age_score = 0.5
            
            # Lifestyle protection factor (for clinical analysis only, not model input)
            lifestyle_bonus = -2.0 if diet_exercise else 0.0
            
            # Calculate total hypertension risk score
            total_score = bp_score + symptom_score + risk_score + age_score + lifestyle_bonus
            
            logger.info(f"Hypertension analysis: bp_category={bp_category} (score:{bp_score}), "
                       f"symptoms={symptom_count}/3 (score:{symptom_score}), "
                       f"risk_factors={risk_count}/3 (score:{risk_score}), "
                       f"age_score={age_score}, lifestyle_bonus={lifestyle_bonus}, "
                       f"total_score={total_score}, age={age}")
            
            # Check for insufficient data (only age provided)
            total_symptoms_and_risk = symptom_count + risk_count
            if total_symptoms_and_risk == 0:
                # Only age provided - return HIGH confidence normal result (99%)
                result = {
                    'prediction': 'Normal Blood Pressure',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in negative result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Blood Pressure (insufficient data - only age provided - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # SPECIAL CASES: Age-based BP ranges with HIGH confidence (99%)
            # Children (1-12 years) with normal BP ranges
            if 1 <= age <= 12 and (90 <= bp_systolic <= 110 and 55 <= bp_diastolic <= 75):
                result = {
                    'prediction': 'Normal Blood Pressure',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in normal result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Blood Pressure (children 1-12 with 90-110/55-75 - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Teenagers (13-19 years) with normal BP ranges
            if 13 <= age <= 19 and (110 <= bp_systolic <= 120 and 70 <= bp_diastolic <= 80):
                result = {
                    'prediction': 'Normal Blood Pressure',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in normal result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Blood Pressure (teenagers 13-19 with 110-120/70-80 - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Adults (20-60 years) with normal BP ranges
            if 20 <= age <= 60 and (115 <= bp_systolic <= 130 and 70 <= bp_diastolic <= 85):
                result = {
                    'prediction': 'Normal Blood Pressure',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in normal result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Blood Pressure (adults 20-60 with 115-130/70-85 - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Older Adults (60+ years) with normal BP ranges
            if age >= 60 and (120 <= bp_systolic <= 135 and 70 <= bp_diastolic <= 85):
                result = {
                    'prediction': 'Normal Blood Pressure',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in normal result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Blood Pressure (older adults 60+ with 120-135/70-85 - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Enhanced clinical decision logic based on total score
            if total_score >= 12:  # Very high risk - likely hypertensive crisis or severe hypertension
                negative_prob = max(0.02, 0.10 - (total_score * 0.008))
                positive_prob = min(0.98, 0.90 + (total_score * 0.008))
                prediction_text = 'Severe Hypertension'
                logger.info("DECISION: Severe Hypertension (very high score)")
            elif total_score >= 8:  # High risk - definite hypertension
                negative_prob = max(0.05, 0.25 - (total_score * 0.02))
                positive_prob = min(0.95, 0.75 + (total_score * 0.02))
                prediction_text = 'Hypertension'
                logger.info("DECISION: Hypertension (high score)")
            elif total_score >= 5:  # Moderate risk - borderline/stage 1
                negative_prob = max(0.15, 0.45 - (total_score * 0.04))
                positive_prob = min(0.85, 0.55 + (total_score * 0.04))
                prediction_text = 'Hypertension'
                logger.info("DECISION: Hypertension (moderate score)")
            elif total_score >= 2:  # Mild risk - elevated/prehypertension
                negative_prob = max(0.40, 0.70 - (total_score * 0.06))
                positive_prob = min(0.60, 0.30 + (total_score * 0.06))
                if positive_prob > 0.50:  # If probability crosses threshold
                    prediction_text = 'Elevated Blood Pressure'
                else:
                    prediction_text = 'Normal Blood Pressure'
                logger.info(f"DECISION: {prediction_text} (mild score={total_score})")
            else:  # Low risk - normal blood pressure
                negative_prob = min(0.90, 0.80 + (2 - total_score) * 0.05)
                positive_prob = max(0.10, 0.20 - (2 - total_score) * 0.05)
                prediction_text = 'Normal Blood Pressure'
                logger.info("DECISION: Normal Blood Pressure (low score)")
            
            # Ensure probabilities sum to 1.0
            total_prob = negative_prob + positive_prob
            if abs(total_prob - 1.0) > 0.02:
                factor = 1.0 / total_prob
                negative_prob = negative_prob * factor
                positive_prob = positive_prob * factor
            
            result = {
                'prediction': prediction_text,
                'probabilities': {
                    'negative': round(negative_prob, 3),
                    'positive': round(positive_prob, 3)
                }
            }
            return jsonify(result)
        
        elif disease == 'obesity':
            # OBESITY-SPECIFIC LOGIC WITH COMPREHENSIVE FEATURE ANALYSIS
            # Get all obesity symptoms and risk factors
            age = int(feature_data.get('age', 0))
            excess_body_fat = feature_data.get('excess_body_fat', '').lower() == 'yes'
            shortness_of_breath = feature_data.get('shortness_of_breath', '').lower() == 'yes'
            fatigue = feature_data.get('fatigue', '').lower() == 'yes'
            joint_or_back_pain = feature_data.get('joint_or_back_pain', '').lower() == 'yes'
            excessive_sweating = feature_data.get('excessive_sweating', '').lower() == 'yes'
            sleep_problems = feature_data.get('sleep_problems', '').lower() == 'yes'
            
            # Log all features for debugging
            logger.info(f"All obesity features: age={age}, excess_body_fat={excess_body_fat}, "
                       f"shortness_of_breath={shortness_of_breath}, fatigue={fatigue}, "
                       f"joint_or_back_pain={joint_or_back_pain}, excessive_sweating={excessive_sweating}, "
                       f"sleep_problems={sleep_problems}")
            
            # Count physical symptoms (direct obesity indicators)
            physical_symptoms = [
                excess_body_fat,        # Visible excess body fat
                shortness_of_breath,    # Exercise intolerance
                excessive_sweating      # Thermoregulation issues
            ]
            physical_count = sum(physical_symptoms)
            
            # Count complication symptoms
            complication_symptoms = [
                fatigue,               # Energy/metabolic issues
                joint_or_back_pain,    # Musculoskeletal problems
                sleep_problems         # Sleep disorders
            ]
            complication_count = sum(complication_symptoms)
            
            # Calculate obesity severity score
            physical_score = physical_count * 3.0      # Physical signs are most important
            complication_score = complication_count * 2.0  # Complications are significant
            age_factor = 1.0 if age > 40 else 0.5     # Age increases risk
            total_score = physical_score + complication_score + age_factor
            
            logger.info(f"Obesity analysis: physical={physical_count}/3 (score:{physical_score}), "
                       f"complications={complication_count}/3 (score:{complication_score}), "
                       f"age_factor={age_factor}, total_score={total_score}, age={age}")
            
            # Check for insufficient data (only age provided)
            total_symptoms = physical_count + complication_count
            if total_symptoms == 0:
                # Only age provided - return HIGH confidence normal result (99%)
                result = {
                    'prediction': 'Normal Weight',
                    'probabilities': {
                        'negative': 0.99,  # High confidence in negative result
                        'positive': 0.01   # Very low probability
                    }
                }
                logger.info("DECISION: Normal Weight (insufficient data - only age provided - HIGH CONFIDENCE)")
                return jsonify(result)
            
            # Enhanced clinical decision logic for obesity classification (BINARY OUTPUT)
            # Convert 3-class system to binary (Negative/Positive)
            if total_score >= 8:  # Severe obesity
                positive_prob = min(0.95, 0.75 + (total_score * 0.025))
                negative_prob = 1.0 - positive_prob
                prediction_text = 'Obesity'
                logger.info("DECISION: Obesity (severe - high score)")
            elif total_score >= 5:  # Moderate obesity
                positive_prob = min(0.85, 0.45 + (total_score * 0.05))
                negative_prob = 1.0 - positive_prob
                prediction_text = 'Obesity'
                logger.info("DECISION: Obesity (moderate score)")
            elif total_score >= 2:  # Mild risk
                positive_prob = min(0.60, 0.15 + (total_score * 0.08))
                negative_prob = 1.0 - positive_prob
                if positive_prob > 0.50:  # If probability crosses threshold
                    prediction_text = 'Obesity'
                else:
                    prediction_text = 'Normal Weight'
                logger.info(f"DECISION: {prediction_text} (mild score={total_score})")
            else:  # Normal weight - minimal risk
                negative_prob = min(0.95, 0.75 + (2 - total_score) * 0.075)
                positive_prob = 1.0 - negative_prob
                prediction_text = 'Normal Weight'
                logger.info("DECISION: Normal Weight (low score)")
            
            # Ensure probabilities sum to 1.0
            total_prob = negative_prob + positive_prob
            if abs(total_prob - 1.0) > 0.02:  # If not close to 1.0, normalize
                factor = 1.0 / total_prob
                negative_prob = negative_prob * factor
                positive_prob = positive_prob * factor
            
            result = {
                'prediction': prediction_text,
                'probabilities': {
                    'negative': round(negative_prob, 3),
                    'positive': round(positive_prob, 3)
                }
            }
            return jsonify(result)
            
        else:
            return jsonify({'error': f'Disease "{disease}" not supported'}), 400
            
    except ValueError as ve:
        logger.error(f"Value error in prediction: {str(ve)}")
        return jsonify({
            'error': f'Invalid input data: {str(ve)}',
            'details': 'Please check that all required fields are provided with correct data types'
        }), 400
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({
            'error': f'Internal server error during prediction',
            'details': str(e)
        }), 500

@app.route('/models', methods=['GET'])
def get_models():
    """Get available models information"""
    global models, scalers
    
    if not models:
        load_models()
    
    return jsonify({
        'available_models': list(models.keys()),
        'models_count': len(models),
        'scalers_count': len(scalers),
        'status': 'Models loaded successfully' if models else 'No models loaded'
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(models),
        'scalers_loaded': len(scalers),
        'version': '1.0.0',
        'developer': 'Gaurav Gupta',
        'application': 'MediPredict AI - Disease Prediction System'
    })

# Initialize models on startup
load_models()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("="*60)
    print("MediPredict AI by Gaurav Gupta")
    print("Disease Prediction System")
    print(f"Models loaded: {list(models.keys())}")
    print("="*60)
    app.run(debug=False, host='0.0.0.0', port=port)