import numpy
import pandas

import nltk
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout

from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download("punkt")
nltk.download("stopwords")

data = pandas.read_csv('stuff.csv')

# next is text cleaning: remove stop-words, lowercase, remove punctuation marks
stopwords = set(stopwords.words("english"))

def clean_text(text):
    new_text = text.lower()
    new_text = re.sub(r"[^a-z\s]", "", new_text)

    tokens = word_tokenize(new_text)
    tokens = [w for w in tokens if w not in stopwords]

    return "".join(tokens)

data["clean_text"] = data["text"].apply(clean_text)

label_encoder = LabelEncoder()

data["encoded_label"] = label_encoder.fit_transform(data["label"])

tokenizer = Tokenizer()

tokenizer.fit_on_texts(data["clean_text"])
sequences = tokenizer.texts_to_sequences(data["clean_text"])

max_length = 30

X = pad_sequences(sequences, maxlen=max_length)
y = data["encoded_label"].values

X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

sentences = [w.split() for w in data["clean_text"]]
emmitted_dim = 100
vocab_size = len(tokenizer.word_index) + 1

word_to_vector = Word2Vec(sentences, vector_size=emmitted_dim, min_count=1)

emmitted_matrix = numpy.zeros((vocab_size, emmitted_dim))

for word, index in tokenizer.word_index.items():
    if word in word_to_vector.wv:
        emmitted_matrix[index] = word_to_vector.wv[word]

# build LSTM model

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=emmitted_dim, input_length=max_length, weights=[emmitted_matrix]),
    LSTM(128),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer='adam', loss="binary_crossentropy", metrics=["accuracy"])

model.summary()
model.fit(X_train, y_train, epochs=10, verbose=1, validation_data=(x_test, y_test))

model.save("my_model.h5")

with open("tokenizer_pickle.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model and Tokenizer successfully saved.")


