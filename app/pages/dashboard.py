import streamlit as st

import app.model as model

st.title("🧠 Freudz")
st.caption("L'inconscient de vos avis, révélé — évaluation du modèle, mots qui trahissent le sentiment, et visualisation interactive.")
st.info("*« Parfois, un avis n'est qu'un avis. »* — attribué à Freud (probablement pas à propos d'un avis client)")

trained = model.get_trained_model()

col1, col2 = st.columns(2)
with col1:
    st.subheader("Model Evaluation")
    st.metric("Test Accuracy", f"{trained['test_accuracy'] * 100:.2f}%")
    st.write(f"**Hyperparameters:** T = {model.OPTIMAL_T}, L = {model.OPTIMAL_L}")
    st.subheader("Most Explanatory Words")
    st.write(", ".join(trained['explanatory_words'][:10]))

with col2:
    st.subheader("Word Cloud")
    st.image(model.get_wordcloud_image(), use_container_width=True)

st.subheader("Toy Data Classification Visualization")
toy_algo = st.selectbox(
    "Select Algorithm for Toy Data Graph",
    ["Pegasos", "Perceptron", "Average Perceptron"],
)
st.plotly_chart(model.build_toy_plot(toy_algo), use_container_width=True)
