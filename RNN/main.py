import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense,SimpleRNN,Embedding
from keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb


word_index= imdb.get_word_index()


revere_word_index= {value:key for key,value in word_index.items()}

model= load_model("simple_rnn_model.h5")


def decode_review (encoded_review):
    return ' '.join([revere_word_index.get(i-3,'?') for i in encoded_review])


def preprocess_text (text):
    words = text.lower().split()
    encode_review =[word_index.get(i,2)+3 for i in words]
    pad_review = sequence.pad_sequences([encode_review],maxlen=500)
    return pad_review


def predict_sentiment(review):
    preprocess_input= preprocess_text(review)
    prediction=  model.predict(preprocess_input)
    sentiment= 'Positive Sentiment'   if prediction[0][0] > 0.5 else 'Negative Sentiment'
    return sentiment, prediction[0][0]


import streamlit as st

user_input= st.text_input("Enter a review")
if st.button("Predict"):
    processed_review= preprocess_text(user_input)
    prediction= model.predict(processed_review)
    sentiment= 'Positive Sentiment'   if prediction[0][0] > 0.5 else 'Negative Sentiment'
    st.write(sentiment)
    st.write(f'prediction score : {prediction[0][0]}')
else:
    st.write("Enter a review")