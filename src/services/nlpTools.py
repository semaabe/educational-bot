import re
import asyncio
import nltk
import spacy
import json
import ssl
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from concurrent.futures import ThreadPoolExecutor
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

class TextProcessor:
    def __init__(self):
        # Load spaCy language model
        self.nlp = spacy.load("en_core_web_sm")
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    # --------- Preprocessing Functions --------- #
    def preprocess_text(self, text):
        # Tokenization. Only words are needed, so sentences are not split first,
        # which would require NLTK's punkt_tab data.
        tokens = word_tokenize(text, preserve_line=True)

        # Remove Noise
        cleaned_tokens = [re.sub(r'[^\w\s]', '', token) for token in tokens]

        # Remove empty strings
        cleaned_tokens = [token for token in cleaned_tokens if token]

        # Other preprocessing steps
        cleaned_tokens = [token.lower() for token in cleaned_tokens]
        cleaned_tokens = [token for token in cleaned_tokens if token not in self.stop_words]
        cleaned_tokens = [self.lemmatizer.lemmatize(token) for token in cleaned_tokens]

        return cleaned_tokens

    async def async_preprocess_text(self, text):
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as pool:
            result = await loop.run_in_executor(pool, self.preprocess_text, text)
        
        result = [token for token in result if 3 <= len(token) <= 20]
        cleaned_text = ' '.join(result)
        return cleaned_text

    async def preprocess_documents(self, documents):
        cleaned_documents = []
        for doc in documents:
            cleaned_doc = await self.async_preprocess_text(doc)
            cleaned_documents.append(cleaned_doc)
        return cleaned_documents

    # ---------- Extracting Metadata ---------- #
    def extract_metadata(self, text):
        doc = self.nlp(text)
        meta_data = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        
        # Filter out undesired labels
        filtered_meta_data = [
            meta for meta in meta_data 
            if meta['label'] not in ["CARDINAL", "DATE", "TIME", "QUANTITY"]
        ]
        
        if not filtered_meta_data:  # Check if filtered metadata is empty
            return None
        
        meta_data_json = json.dumps(filtered_meta_data)
        print(f"Metadata: {meta_data_json}")
        
        return meta_data_json

    async def async_extract_metadata(self, text):
        return await asyncio.to_thread(self.extract_metadata, text)

    # ---------- Extracting Keywords ---------- #
    def extract_keywords(self, documents, top_n=10):
        vectorizer = TfidfVectorizer(max_df=0.85, stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform(documents)
        except ValueError:
            # Raised when there are too few messages, or only stop words
            return []
        feature_names = vectorizer.get_feature_names_out()
        tfidf_scores = tfidf_matrix.sum(axis=0).A1
        tfidf_scores = zip(feature_names, tfidf_scores)
        sorted_scores = sorted(tfidf_scores, key=lambda x: x[1], reverse=True)
        keywords = [word for word, score in sorted_scores[:top_n]]
        return keywords

    async def async_extract_keywords(self, documents, top_n=10):
        return await asyncio.to_thread(self.extract_keywords, documents, top_n)

    # ---------- Extracting Key Phrases ---------- #
    def extract_key_phrases(self, text):
        doc = self.nlp(text)
        key_phrases = [
            chunk.text for chunk in doc.noun_chunks 
            if 3 <= len(chunk.text) <= 20
        ]
        key_phrases = [phrase for phrase in key_phrases if len(phrase) >= 1]
        return key_phrases

    async def async_extract_key_phrases(self, text):
        return await asyncio.to_thread(self.extract_key_phrases, text)
        
    # ---------- Processing Messages ---------- #
    async def process_messages(self, contents):
        # Preprocess the messages
        cleaned_documents = await self.preprocess_documents(contents)

        # Extract key phrases
        key_phrases_tasks = [self.async_extract_key_phrases(doc) for doc in contents]
        key_phrases = await asyncio.gather(*key_phrases_tasks)
        key_phrases = [phrases for phrases in key_phrases if phrases]

        # Extract metadata
        metadata_tasks = [self.async_extract_metadata(doc) for doc in contents]
        metadata = await asyncio.gather(*metadata_tasks)
        metadata = [meta for meta in metadata if meta]

        # Extract keywords
        keywords = await self.async_extract_keywords(cleaned_documents)

        return cleaned_documents, key_phrases, metadata, keywords
