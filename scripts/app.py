from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch.nn.functional as F
import os

app = FastAPI(
    title="Support Ticket Classifier",
    description="NLP classifier for categorizing support tickets into Billing, Technical, or Other categories",
    version="1.0.0"
)

# Global variables for model and tokenizer
model = None
tokenizer = None
label_map = {0: "Billing", 1: "Technical", 2: "Other"}

# Input schema
class TicketInput(BaseModel):
    text: str
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Payment failed during checkout"
            }
        }

# Response schema
class PredictionResponse(BaseModel):
    label: str
    confidence: dict

@app.on_event("startup")
async def load_model():
    """Load model and tokenizer on startup"""
    global model, tokenizer
    
    model_path = "./model"
    if not os.path.exists(model_path):
        raise RuntimeError("Model not found. Please train the model first by running train.py")
    
    try:
        print("Loading model and tokenizer...")
        tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        model = DistilBertForSequenceClassification.from_pretrained(model_path)
        model.eval()
        print("Model loaded successfully!")
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Support Ticket Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict - POST endpoint for ticket classification",
            "health": "/health - GET endpoint for health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None and tokenizer is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(ticket: TicketInput):
    """
    Predict the category of a support ticket
    
    - **text**: The support ticket text to classify
    
    Returns the predicted label and confidence scores for each category.
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    if not ticket.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # Tokenize input
        inputs = tokenizer(
            ticket.text,
            return_tensors="pt",
            max_length=128,
            padding="max_length",
            truncation=True,
        )
        
        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze().tolist()
        
        # Map probabilities to labels
        predicted_label = label_map[probs.index(max(probs))]
        confidence = {label_map[i]: round(prob, 3) for i, prob in enumerate(probs)}
        
        return PredictionResponse(
            label=predicted_label,
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
