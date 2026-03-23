import streamlit as st
import pickle
import numpy as np
import shap
import matplotlib.pyplot as plt

with open("model.pkl", "rb") as file:
    model = pickle.load(file)
with open("X_train.pkl", "rb") as f:
    X_train = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    le2 = pickle.load(f)
with open("X_test.pkl", "rb") as f:
    X_test = pickle.load(f)

st.title("Prédiction genre film")
st.write("Veuillez selectionner les différentes caractéristiques du film")

votes = st.number_input("Nombre de votes")
rating = st.slider("Note IMDB", min_value=0.0, max_value=10.0, step=0.1)
gross = st.number_input("Box office (Gross)")

if st.button("Lancer"):
    features = np.array([[votes, rating, gross]])
    prediction = model.predict(features)
    genre = le2.inverse_transform(prediction)[0]
    st.success(f"Genre prédit : {genre}")

X_train_transformed = model.named_steps['transform'].transform(X_train)
X_test_transformed = model.named_steps['transform'].transform(X_test)

explainer = shap.Explainer(model.named_steps['nb'].predict_proba, X_train_transformed)
shap_values = explainer(X_test_transformed)

fig, ax = plt.subplots()
shap.summary_plot(shap_values[:, :, 0], X_test_transformed, feature_names=['No_of_Votes', 'IMDB_Rating', 'Gross'], show=False)
st.pyplot(fig)