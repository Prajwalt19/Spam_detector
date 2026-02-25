from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.classifier import SpamClassifier

# 1. Initialize the FastAPI app
app = FastAPI(
    title="Spam Detection ",
    description="An NLP-powered API to detect spam emails with high precision.",
    version="1.0.0"
)

# 2. Load the classifier (This happens once when the server starts)
try:
    classifier = SpamClassifier()
except FileNotFoundError:
    raise RuntimeError("Model files not found. Please run src/train.py first.")

# 3. Define the Request Schema (Data Validation)
class EmailRequest(BaseModel):
    content: str

# 4. Create the Prediction Endpoint
@app.post("/predict")
async def predict_spam(request: EmailRequest):
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Email content cannot be empty.")
    
    # Perform inference
    result = classifier.predict(request.content)
    
    return {
        "success": True,
        "prediction": result["label"],
        "confidence": result["confidence"],
        "message_preview": request.content[:50] + "..."
    }

# 5. Health Check (Standard Industry Practice)
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}