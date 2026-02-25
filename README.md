# Spam Detector

A machine learning project for classifying email/message text as **spam** or **ham** (not spam).

The project includes:
- A training pipeline to build and save the model
- A FastAPI backend for prediction
- A Streamlit frontend for interactive testing

## Project Highlights
- **Text preprocessing** using regex cleanup, stopword removal, and stemming
- **TF-IDF feature extraction** with `TfidfVectorizer`
- **Multinomial Naive Bayes** classifier for spam detection
- **REST API** endpoint for real-time inference
- **Simple UI** for manual testing

## Tech Stack
- Python
- FastAPI + Uvicorn
- Streamlit
- Pandas
- scikit-learn
- NLTK
- Joblib (used for model persistence)

## Project Structure
```text
spam-detector/
  data/
    spam.csv
  models/
    spam_model.pkl
    vectorizer.pkl
  src/
    app.py          # FastAPI app
    classifier.py   # Model loading + prediction logic
    frontend.py     # Streamlit UI
    processor.py    # Text cleaning/preprocessing
    train.py        # Training pipeline
  tests/
    test_main.py
  requirements.txt
  README.md
```

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Train the Model
Run:
```bash
python -m src.train
```

This will:
- Load `data/spam.csv`
- Train the model
- Save artifacts to `models/`
  - `spam_model.pkl`
  - `vectorizer.pkl`

## Run the API
Start FastAPI:
```bash
uvicorn src.app:app --reload
```

API docs:
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## Run the Frontend
In a separate terminal:
```bash
streamlit run src/frontend.py
```

By default, the UI sends prediction requests to:
`http://127.0.0.1:8000/predict`

## API Reference
### `POST /predict`
Request body:
```json
{
  "content": "WINNER! You have won a prize. Click here now!"
}
```

Sample response:
```json
{
  "success": true,
  "prediction": "spam",
  "confidence": "97.31%",
  "message_preview": "WINNER! You have won a prize. Click here now!..."
}
```

### `GET /health`
Sample response:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Running Tests
If `pytest` is installed:
```bash
python -m pytest -q
```