"""
Supervised Fraud Classifier
Learns from past fraud labels, then is compared with the unsupervised detector on newer transactions
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraud_detector import TransactionAnomalyDetector, evaluate, load_data

FEATURES = [
    'log_amount', 'is_refund', 'hour', 'day_of_week', 'is_online', 'is_chip', 'is_foreign',
    'had_error', 'bad_credentials', 'new_merchant', 'new_city', 'new_store_type',
    'past_transactions', 'amount_deviation', 'amount_vs_store_type',
    'hours_since_last', 'transactions_last_24h', 'mcc'
]


def build_features(df):
    """One row of features per transaction. Expects df sorted by time.

    Every history feature uses only earlier transactions on the same card, never later
    ones, because later ones would not exist yet when a real purchase is being checked.
    """
    f = pd.DataFrame(index=df.index)
    amount = df['amt'].clip(lower=0)
    time = df['trans_date_trans_time']
    errors = df['errors'].fillna('').astype(str)
    state = df['state'].fillna('').astype(str)

    # The transaction itself
    f['log_amount'] = np.log1p(amount)
    f['is_refund'] = df['amt'] < 0
    f['hour'] = time.dt.hour + time.dt.minute / 60
    f['day_of_week'] = time.dt.dayofweek
    f['is_online'] = df['channel'] == 'Online Transaction'
    f['is_chip'] = df['channel'] == 'Chip Transaction'
    f['is_foreign'] = state.str.len() > 2  # US states are two letters, other countries are full names
    f['had_error'] = errors != ''
    f['bad_credentials'] = errors.str.contains('Bad')  # wrong PIN, CVV, card number, expiry or zip

    # Is this the first time the card has been used here?
    f['new_merchant'] = df.groupby(['cc_num', 'merchant']).cumcount() == 0
    f['new_city'] = df.groupby(['cc_num', 'city']).cumcount() == 0
    f['new_store_type'] = df.groupby(['cc_num', 'mcc']).cumcount() == 0

    # How does the amount compare with the card's past spending?
    card = df['cc_num']
    past = df.groupby('cc_num').cumcount()
    seen = past.where(past > 0)
    past_mean = (amount.groupby(card).cumsum() - amount) / seen
    past_square = ((amount ** 2).groupby(card).cumsum() - amount ** 2) / seen
    past_std = np.sqrt((past_square - past_mean ** 2).clip(lower=0)).clip(lower=1)
    f['past_transactions'] = past
    f['amount_deviation'] = (amount - past_mean) / past_std

    store_keys = [card, df['mcc']]
    store_count = df.groupby(['cc_num', 'mcc']).cumcount()
    store_mean = (amount.groupby(store_keys).cumsum() - amount) / store_count.where(store_count > 0)
    f['amount_vs_store_type'] = np.log1p(amount) - np.log1p(store_mean.clip(lower=0))

    # How quickly is the card being used?
    f['hours_since_last'] = time.groupby(card).diff().dt.total_seconds() / 3600
    seconds = time.to_numpy().astype('datetime64[s]').astype(np.int64)
    recent = np.zeros(len(df))
    for positions in df.groupby('cc_num').indices.values():
        t = seconds[positions]
        recent[positions] = np.arange(len(t)) - np.searchsorted(t, t - 24 * 3600)
    f['transactions_last_24h'] = recent

    f['mcc'] = df['mcc']
    return f[FEATURES].astype(float)


class FraudClassifier:
    def __init__(self, legit_per_fraud=None, seed=42):
        self.legit_per_fraud = legit_per_fraud
        self.seed = seed
        self.threshold = 0.5

    def _encode(self, features):
        # Store types are labels, not quantities. Types never seen in training become missing.
        X = features.copy()
        X['mcc'] = X['mcc'].map(self.mcc_codes)
        return X.to_numpy(dtype=float)

    def fit(self, features, is_fraud):
        y = np.asarray(is_fraud, dtype=bool)
        if not y.any() or y.all():
            raise ValueError("Training needs both fraud and legitimate transactions")
        common = features['mcc'].value_counts().index[:250]
        self.mcc_codes = {mcc: i for i, mcc in enumerate(common)}
        rows = np.arange(len(y))
        if self.legit_per_fraud:
            # Keep every fraud but only some legitimate transactions, so fraud isn't drowned out
            legit = rows[~y]
            keep = min(len(legit), self.legit_per_fraud * int(y.sum()))
            chosen = np.random.default_rng(self.seed).choice(legit, size=keep, replace=False)
            rows = np.sort(np.concatenate([rows[y], chosen]))
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=5.0, early_stopping=False, random_state=self.seed,
            categorical_features=[FEATURES.index('mcc')]
        )
        self.model.fit(self._encode(features.iloc[rows]), y[rows])
        return self

    def score(self, features):
        return self.model.predict_proba(self._encode(features))[:, 1]

    def set_threshold(self, features, is_fraud):
        # Picks the cutoff with the best balance of precision and recall (F1)
        precision, recall, thresholds = precision_recall_curve(is_fraud, self.score(features))
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        self.threshold = float(thresholds[np.argmax(f1[:-1])])


def train_classifier(features, is_fraud, validation_share=0.2):
    """Trains on the oldest part, then picks settings and the cutoff on the newer part."""
    cut = int(len(features) * (1 - validation_share))
    X_fit, X_val = features.iloc[:cut], features.iloc[cut:]
    y_fit, y_val = is_fraud.iloc[:cut], is_fraud.iloc[cut:]
    if not y_val.any():
        raise ValueError("No fraud in the validation period. Use more users.")
    best, best_quality = None, -1
    for ratio in (None, 100, 20):
        candidate = FraudClassifier(legit_per_fraud=ratio).fit(X_fit, y_fit)
        quality = average_precision_score(y_val, candidate.score(X_val))
        print(f"  legit per fraud = {ratio or 'all'}: validation average precision {quality:.3f}")
        if quality > best_quality:
            best, best_quality = candidate, quality
    best.set_threshold(X_val, y_val)
    return best


def feature_importance(classifier, features, is_fraud, seed=0, max_legit=50000):
    """How much average precision drops when one feature is shuffled."""
    rng = np.random.default_rng(seed)
    y = np.asarray(is_fraud, dtype=bool)
    legit = np.flatnonzero(~y)
    rows = np.concatenate([np.flatnonzero(y), rng.choice(legit, min(len(legit), max_legit), replace=False)])
    X, y = features.iloc[rows].reset_index(drop=True), y[rows]
    base = average_precision_score(y, classifier.score(X))
    drops = {}
    for name in FEATURES:
        shuffled = X.copy()
        shuffled[name] = rng.permutation(X[name].to_numpy())
        drops[name] = base - average_precision_score(y, classifier.score(shuffled))
    return pd.Series(drops).sort_values(ascending=False)


def report(name, flagged, is_fraud):
    m = evaluate(pd.DataFrame({'is_anomaly': np.asarray(flagged), 'is_fraud': np.asarray(is_fraud)}))
    print(f"\n{name}")
    print(f"  Fraud caught (recall):             {m['caught']} of {m['fraud']} ({m['recall']:.1%})")
    print(f"  Flags that were fraud (precision): {m['caught']} of {m['flagged']} ({m['precision']:.1%})")
    print(f"  Legitimate flagged by mistake:     {m['false_alarms']} ({m['false_alarm_rate']:.2%})")
    return m


def main():
    parser = argparse.ArgumentParser(description="Train a fraud classifier and compare it with the anomaly detector")
    parser.add_argument('--users', type=int, default=200, help="number of users to sample (1-2000)")
    parser.add_argument('--csv', help="path to the transactions CSV; downloads it if left out")
    args = parser.parse_args()
    if not 1 <= args.users <= 2000:
        parser.error("--users must be between 1 and 2000")

    print("Loading data...")
    df = load_data(num_users=args.users, csv_path=args.csv)
    split = int(len(df) * 0.7)
    y = df['is_fraud']
    y_test = y.iloc[split:]

    print("Building features...")
    features = build_features(df)
    print("Training classifier...")
    classifier = train_classifier(features.iloc[:split], y.iloc[:split])
    scores = classifier.score(features.iloc[split:])

    print("\nRunning the anomaly detector on the same transactions (this is the slow part)...")
    detector = TransactionAnomalyDetector(contamination=0.02)
    detector.train(df.iloc[:split])
    flagged_v1 = detector.process_stream(df.iloc[split:])['is_anomaly'].to_numpy(dtype=bool)

    print("\n" + "=" * 60)
    print(f"RESULTS: {args.users} users, {split:,} older transactions for training,")
    print(f"{len(y_test):,} newer transactions for testing")
    print("=" * 60)
    report("Anomaly detector (never sees fraud labels)", flagged_v1, y_test)
    report("Classifier (learns from fraud labels)", scores >= classifier.threshold, y_test)
    # Same number of flags for both, so neither wins just by flagging more
    same_count = np.zeros(len(scores), dtype=bool)
    same_count[np.argsort(-scores, kind='stable')[:flagged_v1.sum()]] = True
    report(f"Classifier, limited to the same {flagged_v1.sum()} flags", same_count, y_test)
    if y_test.any():
        print(f"\nClassifier average precision: {average_precision_score(y_test, scores):.3f}"
              f" (random guessing: {y_test.mean():.4f})")
        print("\nMost useful features (drop in average precision when shuffled):")
        for name, drop in feature_importance(classifier, features.iloc[split:], y_test).head(6).items():
            print(f"  {name:<24}{drop:.3f}")


if __name__ == "__main__":
    main()
