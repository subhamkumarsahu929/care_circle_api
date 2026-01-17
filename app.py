import os
import logging
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MAX_SEQUENCE_LENGTH = 128
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Global variables
detector = None

# =====================
# Model Architecture
# =====================

class BertScamShield(nn.Module):
    def __init__(self, bert_model_name='bert-base-uncased', vocab_size=119547):
        super(BertScamShield, self).__init__()
        # Use custom config to match vocab_size from checkpoint
        config = BertConfig.from_pretrained(bert_model_name)
        config.vocab_size = vocab_size
        self.bert = BertModel(config)
        
        # Classification Heads (Matched to state_dict shapes)
        self.out_scam = nn.Linear(768, 1)    # torch.Size([1, 768])
        self.out_type = nn.Linear(768, 17)   # torch.Size([17, 768])
        self.out_flags = nn.Linear(768, 11)  # torch.Size([11, 768])

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        
        scam_logits = self.out_scam(pooled_output)
        type_logits = self.out_type(pooled_output)
        flag_logits = self.out_flags(pooled_output)
        
        return scam_logits, type_logits, flag_logits

# =====================
# Scam Detector Class
# =====================
class ScamDetector:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model_path = os.path.join(BASE_DIR, 'scam_shield_model.pth')
        self.tokenizer_name = 'bert-base-uncased'

        # Extended label mappings to match dimensions
        self.scam_types = [f"Scam Type {i}" for i in range(17)]
        self.warning_flags = [f"Flag {i}" for i in range(11)]

        self.load_artifacts()

    def load_artifacts(self):
        try:
            logger.info(f"Loading BERT tokenizer: {self.tokenizer_name}")
            # Note: The model has a custom vocab size. We use the standard tokenizer 
            # and it will handle the tokens, but the embeddings layer in the model 
            # is what specifically matches the 119547 dimension.
            self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_name)

            logger.info(f"Initializing BertScamShield architecture...")
            self.model = BertScamShield(self.tokenizer_name, vocab_size=119547)
            
            if os.path.exists(self.model_path):
                logger.info(f"Loading weights from {self.model_path}")
                state_dict = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()
                logger.info("Model loaded successfully.")
            else:
                raise FileNotFoundError(f"Model file not found at {self.model_path}")

        except Exception as e:
            logger.error(f"Error loading artifacts: {e}")
            raise

    def predict(self, text_content: str):
        try:
            inputs = self.tokenizer(
                text_content,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=MAX_SEQUENCE_LENGTH
            ).to(self.device)

            with torch.no_grad():
                scam_logits, type_logits, flag_logits = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )

            scam_prob = torch.sigmoid(scam_logits).item()
            is_scam = scam_prob > 0.5
            
            type_idx = torch.argmax(type_logits, dim=1).item()
            predicted_type = self.scam_types[type_idx] if is_scam else "None"
            
            flag_probs = torch.sigmoid(flag_logits)[0]
            detected_flags = [
                self.warning_flags[i] 
                for i, prob in enumerate(flag_probs) 
                if prob > 0.5
            ]

            return {
                'is_scam': is_scam,
                'scam_probability': float(scam_prob),
                'legitimate_probability': float(1 - scam_prob),
                'confidence': float(scam_prob if is_scam else 1 - scam_prob),
                'scam_type': predicted_type,
                'warning_flags': detected_flags,
                'message': "SCAM DETECTED" if is_scam else "LEGITIMATE MESSAGE"
            }
        except Exception as e:
            logger.error(f"Prediction logic error: {e}")
            raise

# =====================
# Pydantic Models
# =====================

class MessageRequest(BaseModel):
    text_content: str = Field(..., example="URGENT: Your account will be blocked.")

class PredictionResult(BaseModel):
    is_scam: bool
    scam_probability: float
    legitimate_probability: float
    confidence: float
    scam_type: str
    warning_flags: List[str]
    message: str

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

@app.get("/")
async def root():
    return {"status": "Scam Shield API is running", "model": "BERT-MTL-119k"}

@app.post("/predict", response_model=PredictionResult)
async def predict_message(request: MessageRequest):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    try:
        result = detector.predict(request.text_content)
        return result
    except Exception as e:
        logger.error(f"Endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")

if __name__ == "__main__":
    import uvicorn
    # Using port 8001 to avoid existing conflicts
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=False)
