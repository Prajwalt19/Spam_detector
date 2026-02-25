import joblib
from pathlib import Path
from src.processor import EmailProcessor

class SpamClassifier:
    def __init__(self, model_path=None, vectorizer_path=None):
        project_root = Path(__file__).resolve().parents[1]
        default_model_path = project_root / 'models' / 'spam_model.pkl'
        default_vectorizer_path = project_root / 'models' / 'vectorizer.pkl'
        model_path = model_path or default_model_path
        vectorizer_path = vectorizer_path or default_vectorizer_path

        # Load the saved model and vectorizer
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.processor = EmailProcessor()

    def predict(self, email_content: str):
        # 1. Clean the input exactly how we cleaned the training data
        cleaned_text = self.processor.clean_text(email_content)
        
        # 2. Transform the text using the loaded vectorizer
        vectorized_text = self.vectorizer.transform([cleaned_text])
        
        # 3. Make prediction
        prediction = self.model.predict(vectorized_text)[0]
        
        # 4. Get probability (optional, but industry-standard for confidence scores)
        probabilities = self.model.predict_proba(vectorized_text)[0]
        confidence = max(probabilities)

        return {
            "label": str(prediction),
            "confidence": f"{confidence:.2%}"
        }
