import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

class EmailProcessor:
    def __init__(self):
        self._ensure_stopwords()
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    @staticmethod
    def _ensure_stopwords() -> None:
        try:
            stopwords.words('english')
        except LookupError:
            nltk.download('stopwords', quiet=True)

    def clean_text(self, text: str) -> str:
        # 1. Lowercase
        text = text.lower()
        # 2. Remove HTML tags (common in emails)
        text = re.sub(r'<.*?>', '', text)
        # 3. Remove URLs and Emails
        text = re.sub(r'http\S+|www\S+|[\w\.-]+@[\w\.-]+', '', text)
        # 4. Remove special characters and numbers
        text = re.sub(r'[^a-z\s]', '', text)
        # 5. Remove Stopwords and Stemming
        words = text.split()
        cleaned = [self.stemmer.stem(w) for w in words if w not in self.stop_words]
        
        return " ".join(cleaned)
