"""DuckDB-backed storage for reviews, toy data, stopwords and the persisted
bag-of-words vocabulary. Replaces ad-hoc flat-file reads in main.py and
app/flask_app.py so training data and the vocabulary built from it survive
across runs instead of being reloaded/rebuilt from scratch every time."""
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np

import src.guardrails as guardrails
import src.project as p1

DB_PATH = Path(__file__).resolve().parent.parent / 'data' / 'sentiment.duckdb'

_SCHEMA = """
CREATE SEQUENCE IF NOT EXISTS reviews_id_seq START 1;
CREATE TABLE IF NOT EXISTS reviews (
    id BIGINT PRIMARY KEY DEFAULT nextval('reviews_id_seq'),
    split VARCHAR,
    sentiment INTEGER,
    product_id VARCHAR,
    user_id VARCHAR,
    summary VARCHAR,
    text VARCHAR,
    helpful_y INTEGER,
    helpful_n INTEGER
);
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS predicted_sentiment INTEGER;

CREATE SEQUENCE IF NOT EXISTS toy_data_id_seq START 1;
CREATE TABLE IF NOT EXISTS toy_data (
    id BIGINT PRIMARY KEY DEFAULT nextval('toy_data_id_seq'),
    label INTEGER,
    x DOUBLE,
    y DOUBLE
);

CREATE TABLE IF NOT EXISTS stopwords (
    word VARCHAR PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS vocabulary (
    word VARCHAR PRIMARY KEY,
    idx INTEGER,
    doc_frequency INTEGER,
    updated_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rejected_words (
    word VARCHAR,
    reason VARCHAR,
    doc_frequency INTEGER,
    rejected_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS order_cache (
    n_samples INTEGER,
    position INTEGER,
    sample_index INTEGER
);
"""


def get_connection(db_path=None):
    db_path = Path(db_path) if db_path else DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_schema(con):
    con.execute(_SCHEMA)


def insert_reviews(con, rows, split):
    con.execute("DELETE FROM reviews WHERE split = ?", [split])
    if not rows:
        return
    values = []
    for row in rows:
        sentiment = row.get('sentiment')
        sentiment = int(sentiment) if sentiment not in (None, '') else None
        helpful_y = row.get('helpfulY')
        helpful_y = int(helpful_y) if helpful_y not in (None, '') else None
        helpful_n = row.get('helpfulN')
        helpful_n = int(helpful_n) if helpful_n not in (None, '') else None
        values.append((
            split,
            sentiment,
            row.get('productId', ''),
            row.get('userId', ''),
            row.get('summary', ''),
            row['text'],
            helpful_y,
            helpful_n,
        ))
    con.executemany(
        """INSERT INTO reviews
           (split, sentiment, product_id, user_id, summary, text, helpful_y, helpful_n)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        values,
    )


def insert_feedback(con, text, sentiment, predicted_sentiment):
    """Stores a single user-confirmed prediction under split='feedback' for
    future retraining. Not automatically folded into the 'train' split."""
    con.execute(
        """INSERT INTO reviews (split, sentiment, product_id, user_id, summary, text,
                                 helpful_y, helpful_n, predicted_sentiment)
           VALUES ('feedback', ?, '', '', '', ?, NULL, NULL, ?)""",
        [sentiment, text, predicted_sentiment],
    )
    # Flushes the WAL immediately: the Flask dev server can be killed
    # abruptly between requests, and an un-checkpointed write left only in
    # the WAL can fail to replay on the next connection.
    con.execute("CHECKPOINT")


def load_reviews(con, split, extras=False):
    if extras:
        rows = con.execute(
            """SELECT sentiment, product_id, user_id, summary, text, helpful_y, helpful_n
               FROM reviews WHERE split = ? ORDER BY id""",
            [split],
        ).fetchall()
        return [
            {
                'sentiment': sentiment,
                'productId': product_id,
                'userId': user_id,
                'summary': summary,
                'text': text,
                'helpfulY': helpful_y,
                'helpfulN': helpful_n,
            }
            for sentiment, product_id, user_id, summary, text, helpful_y, helpful_n in rows
        ]

    rows = con.execute(
        "SELECT sentiment, text FROM reviews WHERE split = ? ORDER BY id", [split]
    ).fetchall()
    return [{'sentiment': sentiment, 'text': text} for sentiment, text in rows]


def insert_toy_data(con, features, labels):
    con.execute("DELETE FROM toy_data")
    values = [(int(label), float(x), float(y)) for label, (x, y) in zip(labels, features)]
    con.executemany("INSERT INTO toy_data (label, x, y) VALUES (?, ?, ?)", values)


def load_toy_data(con):
    rows = con.execute("SELECT label, x, y FROM toy_data ORDER BY id").fetchall()
    labels = np.array([r[0] for r in rows], dtype=np.float64)
    features = np.array([[r[1], r[2]] for r in rows], dtype=np.float64)
    return features, labels


def insert_stopwords(con, words):
    con.execute("DELETE FROM stopwords")
    con.executemany("INSERT INTO stopwords (word) VALUES (?)", [(w,) for w in sorted(set(words))])


def load_stopwords(con):
    rows = con.execute("SELECT word FROM stopwords").fetchall()
    return {r[0] for r in rows}


def insert_order_cache(con, n_samples, order):
    con.execute("DELETE FROM order_cache WHERE n_samples = ?", [n_samples])
    values = [(n_samples, position, sample_index) for position, sample_index in enumerate(order)]
    con.executemany(
        "INSERT INTO order_cache (n_samples, position, sample_index) VALUES (?, ?, ?)", values
    )


def load_vocabulary(con):
    rows = con.execute("SELECT word, idx FROM vocabulary ORDER BY idx").fetchall()
    return {word: idx for word, idx in rows}


def get_or_build_vocabulary(con, texts, remove_stopword=True, config=None, force_rebuild=False):
    if not force_rebuild:
        existing = load_vocabulary(con)
        if existing:
            return existing

    stopwords = load_stopwords(con) if remove_stopword else set()
    doc_frequencies = guardrails.compute_document_frequencies(texts, p1.extract_words)
    accepted, rejected = guardrails.filter_vocabulary(
        doc_frequencies, total_docs=len(texts), stopwords=stopwords, config=config
    )

    now = datetime.now(timezone.utc)
    con.execute("DELETE FROM vocabulary")
    con.executemany(
        "INSERT INTO vocabulary (word, idx, doc_frequency, updated_at) VALUES (?, ?, ?, ?)",
        [(word, idx, doc_frequencies[word], now) for word, idx in accepted.items()],
    )

    con.execute("DELETE FROM rejected_words")
    con.executemany(
        "INSERT INTO rejected_words (word, reason, doc_frequency, rejected_at) VALUES (?, ?, ?, ?)",
        [(word, reason, doc_frequency, now) for word, reason, doc_frequency in rejected],
    )

    return accepted
