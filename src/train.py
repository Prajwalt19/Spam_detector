import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from src.processor import EmailProcessor

def train_model(data_path: str):
    project_root = Path(__file__).resolve().parents[1]
    models_dir = project_root / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    data_file = Path(data_path)
    if not data_file.is_absolute():
        data_file = project_root / data_file

    # 1. Load dataset with proper encoding
    df = pd.read_csv(data_file, encoding='latin-1')

    # 2. Dynamic Column Mapping (Industry Grade approach)
    # This checks which headers exist and renames them to 'label' and 'text'
    column_mapping = {
        'v1': 'label', 'Category': 'label',
        'v2': 'text', 'Message': 'text'
    }
    df = df.rename(columns=column_mapping)
    
    # 3. Keep only necessary columns and drop rows with missing values
    df = df[['label', 'text']].dropna()
    
    print(f"Dataset loaded. Found {len(df)} rows.")
    
    # 4. Preprocessing
    processor = EmailProcessor()
    print("Cleaning text data...")
    df['cleaned_text'] = df['text'].apply(processor.clean_text)
    
    # 5. Feature Extraction
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['cleaned_text'])
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Training
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # 7. Evaluation
    y_pred = model.predict(X_test)
    print("\n--- Model Performance Report ---")
    print(classification_report(y_test, y_pred))
    
    # 8. Save Assets
    joblib.dump(model, models_dir / 'spam_model.pkl')
    joblib.dump(tfidf, models_dir / 'vectorizer.pkl')
    print("\nSuccess! Files saved in 'models/' directory.")

if __name__ == "__main__":
    # This points to the data folder we created earlier
    train_model('data/spam.csv')
