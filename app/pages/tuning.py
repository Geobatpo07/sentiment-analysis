import numpy as np
import streamlit as st

import app.model as model
import src.utils as utils

st.title("🔬 L'inconscient du modèle")
st.caption("Explorez comment chaque algorithme se comporte selon ses hyperparamètres.")

trained = model.get_trained_model()
data = (trained['train_bow'], trained['train_labels'], trained['val_bow'], trained['val_labels'])
Ts = [1, 5, 10, 15, 25, 50]
Ls = [0.001, 0.01, 0.1, 1, 10]

algo = st.selectbox("Choose an algorithm", ["Perceptron", "Average Perceptron", "Pegasos"])

if st.button("Run Selected Algorithm"):
    with st.spinner(f"Tuning {algo}..."):
        if algo == "Perceptron":
            tune_results = utils.tune_perceptron(Ts, *data)
            best_param = Ts[np.argmax(tune_results[1])]
            results = {"Perceptron": {"param": "T", "best_param": best_param,
                                       "plot": model.build_tuning_plot("Perceptron", "T", Ts, *tune_results)}}
        elif algo == "Average Perceptron":
            tune_results = utils.tune_avg_perceptron(Ts, *data)
            best_param = Ts[np.argmax(tune_results[1])]
            results = {"Average Perceptron": {"param": "T", "best_param": best_param,
                                               "plot": model.build_tuning_plot("Average Perceptron", "T", Ts, *tune_results)}}
        else:
            fix_L = 0.01
            tune_results_T = utils.tune_pegasos_T(fix_L, Ts, *data)
            best_T = Ts[np.argmax(tune_results_T[1])]
            tune_results_L = utils.tune_pegasos_L(best_T, Ls, *data)
            best_L = Ls[np.argmax(tune_results_L[1])]
            results = {
                "Pegasos (Tuning T)": {"param": "T", "best_param": best_T,
                                        "plot": model.build_tuning_plot("Pegasos", "T", Ts, *tune_results_T)},
                "Pegasos (Tuning L)": {"param": "L", "best_param": best_L,
                                        "plot": model.build_tuning_plot("Pegasos", "L", Ls, *tune_results_L)},
            }

    st.subheader("Hyperparameter Tuning Results")
    for name, result in results.items():
        st.markdown(f"### {name}")
        st.write(f"**Tuned Parameter:** {result['param']}  \n**Best Value:** {result['best_param']}")
        st.plotly_chart(result['plot'], use_container_width=True)
