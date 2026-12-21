import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from model.preprocess import clean_for_model

MODEL_DIR = os.path.join(os.path.dirname(__file__), "distilbert_news")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


def inference(text):
    text = clean_for_model(text)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1)[0]

    scores = {}
    for i in range(len(probs)):
        scores[model.config.id2label[i]] = float(probs[i])

    best_label = max(scores, key=scores.get)
    return {"label": best_label, "confidence": scores[best_label], "scores": scores}