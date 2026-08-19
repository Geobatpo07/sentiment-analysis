import numpy as np
import streamlit as st

import app.model as model
import src.datastore as datastore
import src.guardrails as guardrails
import src.project as p1

st.title("🛋️ Le divan numérique")
st.caption("Allongez-vous (façon de parler) et confiez votre avis à Freudz : le modèle entraîné y décèle un sentiment positif ou négatif.")

trained = model.get_trained_model()

text = st.text_area("Qu'avez-vous sur le cœur ?", key="analyze_text")

if st.button("Analyser"):
    is_valid, reason = guardrails.validate_submission_text(text)
    if not is_valid:
        error = "Le texte est vide." if reason == "empty" else "Le texte est trop long (5000 caractères max)."
        st.error(error)
        st.session_state.pop("prediction", None)
    else:
        vec = p1.extract_bow_feature_vectors([text], trained['dictionary'])
        predicted_sentiment = int(p1.classify(vec, trained['theta'], trained['theta_0'])[0])
        score = float(np.dot(trained['theta'], vec[0]) + trained['theta_0'])
        st.session_state["prediction"] = {
            "text": text,
            "predicted_sentiment": predicted_sentiment,
            "score": score,
        }

prediction = st.session_state.get("prediction")
if prediction:
    st.subheader("Le diagnostic")
    st.write(f"**Sentiment prédit :** {model.SENTIMENT_LABELS[prediction['predicted_sentiment']]}")
    st.write(
        f"**Score du modèle :** {prediction['score']:.3f}  \n"
        "*(positif = plus le score est élevé, négatif = plus il est bas ; "
        "ce n'est pas une probabilité calibrée)*"
    )

    choice = st.radio(
        "Sentiment réel (corrigez si le modèle s'est trompé)",
        options=[1, -1],
        format_func=lambda v: model.SENTIMENT_LABELS[v],
        index=0 if prediction["predicted_sentiment"] == 1 else 1,
    )

    if st.button("Confirmer et enregistrer"):
        con = model.get_connection()
        datastore.insert_feedback(con, prediction["text"], choice, prediction["predicted_sentiment"])
        st.success(
            f"Merci ! Votre avis a été enregistré ({model.SENTIMENT_LABELS[choice]}) "
            "pour aider à améliorer le modèle plus tard."
        )
        del st.session_state["prediction"]
