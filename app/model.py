"""Shared, cached access to the DuckDB connection and the trained model.
Streamlit reruns the current page's script on every interaction, so the
expensive setup (data loading, vocabulary, training, wordcloud) lives here
behind st.cache_resource instead of at module import time like the old
Flask app did."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

import src.datastore as datastore
import src.project as p1
import src.utils as utils

OPTIMAL_T = 25
OPTIMAL_L = 0.01

SENTIMENT_LABELS = {1: "Positif", -1: "Négatif"}


@st.cache_resource
def get_connection():
    if not datastore.DB_PATH.exists():
        st.error(
            f"{datastore.DB_PATH} introuvable. Lancez `python migrate_to_duckdb.py` "
            "d'abord pour construire la base DuckDB depuis data/*.tsv."
        )
        st.stop()
    con = datastore.get_connection()
    datastore.init_schema(con)
    return con


@st.cache_resource
def get_trained_model():
    con = get_connection()

    train_data = datastore.load_reviews(con, 'train')
    val_data = datastore.load_reviews(con, 'val')
    test_data = datastore.load_reviews(con, 'test')

    train_texts, train_labels = zip(*((s['text'], s['sentiment']) for s in train_data))
    val_texts, val_labels = zip(*((s['text'], s['sentiment']) for s in val_data))
    test_texts, test_labels = zip(*((s['text'], s['sentiment']) for s in test_data))

    dictionary = datastore.get_or_build_vocabulary(con, train_texts)

    train_bow = p1.extract_bow_feature_vectors(train_texts, dictionary).astype(np.float32)
    val_bow = p1.extract_bow_feature_vectors(val_texts, dictionary).astype(np.float32)
    test_bow = p1.extract_bow_feature_vectors(test_texts, dictionary).astype(np.float32)

    theta, theta_0 = p1.pegasos(train_bow, train_labels, OPTIMAL_T, OPTIMAL_L)
    test_predictions = p1.classify(test_bow, theta, theta_0)
    test_accuracy = round(p1.accuracy(test_predictions, test_labels), 2)

    wordlist = [word for (idx, word) in sorted(zip(dictionary.values(), dictionary.keys()))]
    explanatory_words = utils.most_explanatory_word(theta.copy(), wordlist)

    return {
        'dictionary': dictionary,
        'theta': theta,
        'theta_0': theta_0,
        'train_bow': train_bow,
        'train_labels': train_labels,
        'val_bow': val_bow,
        'val_labels': val_labels,
        'test_accuracy': test_accuracy,
        'explanatory_words': explanatory_words,
        'wordlist': wordlist,
    }


@st.cache_resource
def get_wordcloud_image():
    model = get_trained_model()
    freq_vector = np.asarray(np.sum(model['train_bow'], axis=0)).flatten()
    freq_dict = {word: int(freq_vector[i]) for i, word in enumerate(model['wordlist'])}

    wc = WordCloud(width=800, height=400, background_color='white')
    wc.generate_from_frequencies(freq_dict)
    return wc.to_image()


def build_toy_plot(algo="Pegasos"):
    con = get_connection()
    toy_features, toy_labels = datastore.load_toy_data(con)

    T_toy = 10
    if algo == "Pegasos":
        thetas = p1.pegasos(toy_features, toy_labels, T_toy, 0.2)
    elif algo == "Perceptron":
        thetas = p1.perceptron(toy_features, toy_labels, T_toy)
    else:
        thetas = p1.average_perceptron(toy_features, toy_labels, T_toy)

    fig = go.Figure()
    colors = ['blue' if label == 1 else 'red' for label in toy_labels]
    fig.add_trace(go.Scatter(
        x=toy_features[:, 0], y=toy_features[:, 1],
        mode='markers', marker=dict(color=colors), name='Data Points',
    ))

    x_min, x_max = float(toy_features[:, 0].min()), float(toy_features[:, 0].max())
    x_vals = np.linspace(x_min, x_max, 100)
    if abs(thetas[0][1]) > 1e-6:
        y_vals = -(thetas[0][0] * x_vals + thetas[1]) / thetas[0][1]
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', name='Decision Boundary'))
    else:
        fig.add_annotation(text="Decision boundary undefined", showarrow=False)

    fig.update_layout(
        title=f"Toy Data Classification ({algo})",
        xaxis_title="Feature 1", yaxis_title="Feature 2", template="plotly_white",
    )
    return fig


def build_tuning_plot(algo_name, param_name, param_vals, train_acc, val_acc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=param_vals, y=train_acc, mode="markers+lines", name="Train Accuracy"))
    fig.add_trace(go.Scatter(x=param_vals, y=val_acc, mode="markers+lines", name="Validation Accuracy"))
    fig.update_layout(
        title=f"{algo_name} Tuning ({param_name})",
        xaxis_title=param_name, yaxis_title="Accuracy (%)", template="plotly_white",
    )
    return fig
