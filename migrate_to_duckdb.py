"""Idempotent migration of the flat-file data (data/*.tsv, data/*.txt) into
data/sentiment.duckdb. Safe to re-run: every table is fully replaced from
the source files on each run.

Usage:
    python migrate_to_duckdb.py
"""
from pathlib import Path

import src.datastore as datastore
import src.utils as utils

DATA_DIR = Path(__file__).resolve().parent / 'data'

REVIEW_SPLITS = {
    'train': 'reviews_train.tsv',
    'val': 'reviews_val.tsv',
    'test': 'reviews_test.tsv',
    'submit': 'reviews_submit.tsv',
}

ORDER_CACHE_FILES = ['200.txt', '4000.txt']


def load_order_cache_file(path):
    with open(path, encoding='utf-8') as f:
        line = f.readline()
    return [int(x) for x in line.strip().split(',') if x.strip()]


def main():
    con = datastore.get_connection()
    datastore.init_schema(con)

    print("Migrating reviews...")
    split_counts = {}
    train_texts = None
    for split, filename in REVIEW_SPLITS.items():
        rows = utils.load_data(str(DATA_DIR / filename), extras=True)
        rows = [row for row in rows if row.get('text', '').strip()]
        datastore.insert_reviews(con, rows, split)
        split_counts[split] = len(rows)
        if split == 'train':
            train_texts = [row['text'] for row in rows]

    print("Migrating toy data...")
    toy_features, toy_labels = utils.load_toy_data(str(DATA_DIR / 'toy_data.tsv'))
    datastore.insert_toy_data(con, toy_features, toy_labels)

    print("Migrating stopwords...")
    with open(DATA_DIR / 'stopwords.txt', encoding='utf-8') as f:
        stopwords = [line.strip().lower() for line in f if line.strip()]
    datastore.insert_stopwords(con, stopwords)

    print("Migrating order cache...")
    order_cache_counts = {}
    for filename in ORDER_CACHE_FILES:
        path = DATA_DIR / filename
        if not path.exists():
            continue
        n_samples = int(path.stem)
        order = load_order_cache_file(path)
        datastore.insert_order_cache(con, n_samples, order)
        order_cache_counts[n_samples] = len(order)

    print("Building vocabulary (with guardrails)...")
    vocabulary = datastore.get_or_build_vocabulary(con, train_texts, force_rebuild=True)
    rejected_by_reason = con.execute(
        "SELECT reason, count(*) FROM rejected_words GROUP BY reason ORDER BY reason"
    ).fetchall()

    print("\n--- Migration summary ---")
    for split, count in split_counts.items():
        print(f"  reviews[{split}]: {count} rows")
    print(f"  toy_data: {len(toy_labels)} rows")
    print(f"  stopwords: {len(stopwords)} words")
    print(f"  order_cache: {order_cache_counts}")
    print(f"  vocabulary: {len(vocabulary)} accepted words")
    print("  rejected words by reason:")
    for reason, count in rejected_by_reason:
        print(f"    {reason}: {count}")
    print(f"\nDatabase written to {datastore.DB_PATH}")

    con.close()


if __name__ == '__main__':
    main()
