import numpy
import pickle
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from summa.summarizer import summarize
from train import clean_text

nltk.download("punkt")
nltk.download("stopwords")

model = load_model("my_model.h5")

with open("tokenizer_pickle.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LENGTH = 20

def predict_sentiments(text):
    text_clean = clean_text(text)
    sequence = tokenizer.texts_to_sequences([text_clean])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH)
    predict = model.predict(padded)[0][0]
    label = "positive" if predict > 0.5 else "negative"
    return (label, predict)

print(predict_sentiments(input("Input: ")))
