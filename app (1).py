import os
import pickle
import logging
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants (Must match training script)
MAX_SEQUENCE_LENGTH = 100
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Global variables
detector = None

# =====================
# Scam Detector Class
# =====================
class ScamDetector:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.encoders = None
        self.feature_names = None
        
        # Define paths
        self.model_path = os.path.join(BASE_DIR, 'scam_detection_model.pth')
        self.tokenizer_path = os.path.join(BASE_DIR, 'tokenizer.pkl')
        self.encoders_path = os.path.join(BASE_DIR, 'label_encoders.pkl')
        self.features_path = os.path.join(BASE_DIR, 'feature_names.pkl')

        self.load_artifacts()

    def load_artifacts(self):
        """Load model, tokenizer, and encoders"""
        try:
            # 1. Load Keras Model with Custom Objects
            if os.path.exists(self.model_path):
                custom_objects = {
                    "Precision": tf.keras.metrics.Precision,
                    "Recall": tf.keras.metrics.Recall,
                    "AUC": tf.keras.metrics.AUC,
                }
                self.model = tf.keras.models.load_model(self.model_path, custom_objects=custom_objects)
                logger.info(f"Model loaded from {self.model_path}")
            else:
                raise FileNotFoundError(f"Model not found at {self.model_path}")

            # 2. Load Tokenizer
            if os.path.exists(self.tokenizer_path):
                with open(self.tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)
                logger.info("Tokenizer loaded")
            else:
                raise FileNotFoundError("Tokenizer not found")

            # 3. Load Encoders
            if os.path.exists(self.encoders_path):
                with open(self.encoders_path, 'rb') as f:
                    self.encoders = pickle.load(f)
            
            # 4. Load Feature Names
            if os.path.exists(self.features_path):
                with open(self.features_path, 'rb') as f:
                    self.feature_names = pickle.load(f)

        except Exception as e:
            logger.error(f"Error loading artifacts: {e}")
            raise

    def preprocess_text(self, text):
        """Clean text (Logic must match training script)"""
        if isinstance(text, str):
            text = text.lower()
            text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
            text = re.sub(r'\b[\w\.]+@(ok|oksbi|okhdfc|okicici|ybl|axl|ibl|paytm)\b', ' UPI ', text)
            text = re.sub(r'\+\d{2}-\d{5}-\d{5}', ' PHONE ', text)
            text = re.sub(r'\d{10}', ' PHONE ', text)
            text = re.sub(r'[^\w\s]', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        return ""

    def prepare_features(self, message_data: Dict):
        """Prepare inputs for the model (Text + Numerical)"""
        text = message_data.get('text_content', '')
        cleaned_text = self.preprocess_text(text)

        # 1. Text Vectorization
        seq = self.tokenizer.texts_to_sequences([cleaned_text])
        text_padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post')

        # 2. Numerical Feature Extraction
        features = []
        
        # Calculate stats
        word_count = len(text.split())
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        digit_ratio = sum(1 for c in text if c.isdigit()) / len(text) if len(text) > 0 else 0
        
        # Basic counts (Must match order in training extract_text_features)
        features.append(len(text)) # char_count
        features.append(word_count)
        features.append(text.count('!')) # exclamation
        features.append(text.count('?')) # question
        features.append(caps_ratio)
        features.append(digit_ratio)

        # Keywords (Must match training list exactly)
        keywords = ['urgent', 'jaldi', 'now', 'immediately', 'emergency', 
                   'verify', 'update', 'block', 'freeze', 'payment',
                   'otp', 'qr', 'scan', 'share', 'click', 'install',
                   'malware', 'security', 'threat', 'overdue', 'penalty']
        
        for kw in keywords:
            features.append(int(kw in text.lower()))

        # Manual Flags
        features.append(int(message_data.get('has_url', False)))
        features.append(int(message_data.get('has_upi', False)))
        features.append(int(message_data.get('has_otp', False)))
        features.append(int(message_data.get('has_qr', False)))
        features.append(int(message_data.get('has_phone', False)))
        features.append(int(message_data.get('has_threat', False)))
        features.append(int(message_data.get('has_urgency', False)))

        # Encodings
        lang = message_data.get('language', 'English')
        plat = message_data.get('platform', 'SMS')
        
        try:
            lang_enc = self.encoders['language_encoder'].transform([lang])[0]
        except: lang_enc = 0
        
        try:
            plat_enc = self.encoders['platform_encoder'].transform([plat])[0]
        except: plat_enc = 0

        features.append(lang_enc)
        features.append(plat_enc)

        # Convert to numpy array
        numerical_array = np.array([features]).astype('float32')

        return text_padded, numerical_array

    def predict(self, message_data: Dict):
        try:
            # Prepare inputs
            text_input, num_input = self.prepare_features(message_data)
            
            # Predict (Model expects list of inputs: [text, numerical])
            # 
            prediction_proba = self.model.predict([text_input, num_input], verbose=0)[0][0]
            is_scam = bool(prediction_proba > 0.5)

            # Generate warning flags for UI
            flags = []
            if prediction_proba > 0.5:
                if message_data.get('has_url'): flags.append("Suspicious Link")
                if message_data.get('has_urgency'): flags.append("Urgency Detected")
                if "block" in message_data.get('text_content', '').lower(): flags.append("Threatening Language")

            return {
                'is_scam': is_scam,
                'scam_probability': float(prediction_proba),
                'legitimate_probability': float(1 - prediction_proba),
                'confidence': float(prediction_proba if is_scam else 1 - prediction_proba),
                'warning_flags': flags
            }
        except Exception as e:
            logger.error(f"Prediction logic error: {e}")
            raise

# =====================
# Pydantic Models
# =====================

class MessageRequest(BaseModel):
    text_content: str = Field(..., example="URGENT: Your account will be blocked.")
    has_url: Optional[bool] = False
    has_upi: Optional[bool] = False
    has_otp: Optional[bool] = False
    has_qr: Optional[bool] = False
    has_phone: Optional[bool] = False
    has_threat: Optional[bool] = False
    has_urgency: Optional[bool] = False
    language: Optional[str] = "English"
    platform: Optional[str] = "SMS"

class PredictionResult(BaseModel):
    is_scam: bool
    scam_probability: float
    legitimate_probability: float
    confidence: float
    warning_flags: List[str]

# =====================
# Lifecycle & App
# =====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    try:
        logger.info("Initializing ScamDetector...")
        detector = ScamDetector()
        logger.info("ScamDetector ready.")
    except Exception as e:
        logger.critical(f"Failed to load model: {e}")
        detector = None
    yield
    logger.info("Shutting down...")

app = FastAPI(lifespan=lifespan)

# =====================
# Endpoints
# =====================

@app.post("/predict", response_model=PredictionResult)
async def predict_message(request: MessageRequest):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    try:
        result = detector.predict(request.dict())
        return result
    except Exception as e:
        logger.error(f"Endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"message": exc.detail})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)