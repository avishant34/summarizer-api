cat << 'EOF' > main.py
import os
import requests
import nltk
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from nltk.corpus import stopwords
import string

nltk_data_dir = os.path.join(os.getcwd(), "nltk_data")
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)
nltk.download('stopwords', download_dir=nltk_data_dir, quiet=True)
nltk.download('punkt', download_dir=nltk_data_dir, quiet=True)

app = FastAPI()
HUGGINGFACE_API_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"

class TextRequest(BaseModel):
    text: str
    max_length: int = 60
    min_length: int = 25

def extract_hashtags(text, num_tags=5):
    try:
        words = nltk.word_tokenize(text.lower())
        stop_words = set(stopwords.words('english'))
        clean_words = [w for w in words if w not in stop_words and w not in string.punctuation and len(w) > 2]
        word_freq = nltk.FreqDist(clean_words)
        return [f"#{tag.capitalize()}" for tag in word_freq.most_common(num_tags)]
    except:
        return ["#AI", "#Content"]

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/api/v1/summarize")
async def summarize_text(request: TextRequest):
    payload = {"inputs": request.text, "parameters": {"max_length": request.max_length, "min_length": request.min_length}}
    response = requests.post(HUGGINGFACE_API_URL, json=payload)
    summary_text = response.json()[0]['summary_text'] if response.status_code == 200 else "Server Busy"
    return {"success": True, "summary": summary_text, "hashtags": extract_hashtags(request.text)}
EOF
