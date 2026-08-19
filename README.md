# 🧠 Freudz

*Nommée en clin d'œil à Sigmund Freud : là où il interprétait les rêves, Freudz interprète vos avis.*

Ce projet implémente une application de classification de sentiment utilisant des algorithmes d'apprentissage automatique (Perceptron, Average Perceptron, Pegasos) avec une représentation *bag-of-words*. L'application permet d'analyser le sentiment d'avis (positif ou négatif) et fournit une interface web conviviale grâce à Streamlit.

## Table des Matières

- [Fonctionnalités](#fonctionnalités)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
    - [Exécution en Console](#exécution-en-console)
    - [Interface Web avec Streamlit](#interface-web-avec-streamlit)
- [Tests](#tests)
- [Contribuer](#contribuer)
- [Licence](#licence)

## Fonctionnalités

- **Chargement et prétraitement des données :**  
  Chargement des fichiers TSV contenant les avis et extraction des caractéristiques via une représentation *bag-of-words* (avec ou sans binarisation).

- **Implémentation de plusieurs algorithmes :**  
  Perceptron, Average Perceptron et Pegasos pour la classification de sentiment.

- **Tuning d'hyperparamètres :**  
  Évaluation et sélection des meilleurs hyperparamètres via des courbes de précision sur les ensembles d'entraînement et de validation.

- **Interprétabilité du modèle :**  
  Extraction des mots les plus explicatifs (ceux ayant les plus forts poids dans le modèle).

- **Interface Web :**  
  Interface web conviviale développée avec Streamlit.

## Prérequis

- Python 3.6 ou supérieur
- Les packages listés dans `requirements.txt` (ex. : `numpy`, `matplotlib`, `streamlit`, `duckdb`, etc.)

## Installation

1. **Cloner le dépôt :**
  ```bash
   git clone https://github.com/Geobatpo07/sentiment-analysis.git
   cd sentiment-analysis
 ```
   
2. **Créer un environnement virtuel :**
  ```bash
    python3 -m venv env
    source env/bin/activate  # Sur Windows: env\Scripts\activate
  ```

3. **Installer les dépendances :**
  ```bash
    pip install -r requirements.txt
  ```

4. **Construire la base DuckDB à partir des données :**
  ```bash
    python migrate_to_duckdb.py
  ```
  Ce script charge les fichiers `data/*.tsv` et `data/*.txt` dans
  `data/sentiment.duckdb` (avis, toy data, stopwords) et construit le
  vocabulaire bag-of-words persistant. Des garde-fous rejettent les mots
  aberrants (trop longs, caractères répétés, trop rares ou trop fréquents)
  dans une table de quarantaine (`rejected_words`) plutôt que de les
  intégrer au vocabulaire. À relancer si les fichiers sources changent.

## Utilisation
#### Exécution en Console:
```bash
  python main.py
```

#### Interface Web avec Streamlit
```bash
  streamlit run app/streamlit_app.py
```

## Tests
```bash
  pytest tests/
```

## Contribuer

Les contributions sont les bienvenues ! 

Pour contribuer :

1. Forkez le dépôt.
2. Créez une branche pour votre fonctionnalité (`git checkout -b feature/ma-fonctionnalite`).
3. Commitez vos changements (`git commit -m "Description de ma fonctionnalité"`).
4. Poussez la branche (`git push origin feature/ma-fonctionnalite`).
5. Ouvrez une Pull Request.

## Licence

Ce projet est distribué sous licence MIT. Consultez le fichier `LICENSE` pour plus d'informations.