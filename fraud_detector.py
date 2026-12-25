"""
Sequential Transaction Fraud Detector
Uses Isolation Forest and then goes through Decision Tree for Final verdict
"""

import argparse
import os

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from collections import defaultdict


class TransactionAnomalyDetector:
    def __init__(self, contamination=0.01, lookback_window=100):
        self.contamination = contamination
        self.lookback_window = lookback_window

        #Unsupervised Isolation Forest: Searches for outlier data points
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            n_jobs=-1
        )
        self.scaler = StandardScaler()

        #Creates User Profiles to store Spending Habits
        self.user_profiles = defaultdict(lambda: {
            'transaction_history': [],
            'avg_amount': 0,
            'std_amount': 1,
            'transaction_count': 0,
            'last_transaction_time': None
        })
        self.is_trained = False

    def extract_features(self, transaction):
        features = {}

        #Temporal Features: Cos and sin useful for hours and days
        trans_time = pd.to_datetime(transaction['trans_date_trans_time'])
        features['hour'] = trans_time.hour
        features['hour_sin'] = np.sin(2 * np.pi * trans_time.hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * trans_time.hour / 24)
        features['dow_sin'] = np.sin(2 * np.pi * trans_time.dayofweek / 7)
        features['dow_cos'] = np.cos(2 * np.pi * trans_time.dayofweek / 7)

        # Amount Features
        amount = float(transaction['amt'])
        features['amount'] = amount
        # Refunds are negative, and log1p is undefined at or below -1
        features['log_amount'] = np.log1p(max(amount, 0))

        # Context/Risk Features
        # Online purchases are higher risk because the card is not physically present
        features['merchant_risk'] = 1 if transaction['channel'] == 'Online Transaction' else 0

        # User Profile Features
        user_id = transaction['cc_num']
        profile = self.user_profiles[user_id]
        # Calculates Z-Score. Needs two past transactions to have a meaningful spread.
        # The $1 floor stops tiny changes from looking extreme for steady spenders.
        if profile['transaction_count'] > 1:
            features['amount_deviation'] = (amount - profile['avg_amount']) / max(profile['std_amount'], 1.0)
        else:
            features['amount_deviation'] = 0

        # A first transaction has nothing before it, so it can't count as rapid
        if profile['last_transaction_time'] is not None:
            features['hours_since_last'] = (trans_time - profile['last_transaction_time']).total_seconds() / 3600
        else:
            features['hours_since_last'] = float('inf')

        return features

    @staticmethod
    def _to_vector(features):
        # The features the Isolation Forest sees, in a fixed order
        return [
            features['hour_sin'], features['hour_cos'],
            features['log_amount'], features['merchant_risk'],
            features['amount_deviation']
        ]

    def _model_confidence(self, feature_matrix):
        # Converts raw model output into a score between 0.0 (Safe) and 1.0 (Unusual)
        if not self.is_trained:
            return np.zeros(len(feature_matrix))
        raw_scores = self.isolation_forest.decision_function(self.scaler.transform(feature_matrix))
        return 1 / (1 + np.exp(20 * raw_scores))

    def update_user_profile(self, transaction, features):
        user_id = transaction['cc_num']
        profile = self.user_profiles[user_id]

        profile['transaction_history'].append(features['amount'])
        if len(profile['transaction_history']) > self.lookback_window:
            profile['transaction_history'].pop(0)

        # Recalculation of User Statistics
        vals = profile['transaction_history']
        profile['avg_amount'] = np.mean(vals)
        profile['std_amount'] = np.std(vals) if len(vals) > 1 else 1
        profile['transaction_count'] += 1
        profile['last_transaction_time'] = pd.to_datetime(transaction['trans_date_trans_time'])

    def train(self, transactions_df):
        print(f"Training Isolation Forest on {len(transactions_df)} records...")
        # Views Historical data to figure out what normal transactions are

        feature_matrix = []
        for _, row in transactions_df.iterrows():
            feats = self.extract_features(row)
            #Building User Profile History
            self.update_user_profile(row, feats)
            feature_matrix.append(self._to_vector(feats))

        X = np.array(feature_matrix)
        X_scaled = self.scaler.fit_transform(X)
        self.isolation_forest.fit(X_scaled)
        self.is_trained = True
        print("Training complete.")

    def _apply_decision_tree_logic(self, if_score, features):
        # Part 2: The Verdict - Uses decision tress based on isolation forest models confidence calculation
        # Only will go through if confidence is above 0.50 unless it breaches hard $20,000 limit
        reason = []
        risk_level = "LOW"
        is_anomaly = False

        # High Model Confidence
        if if_score > 0.75:

            if features['amount'] > 1000:
                risk_level = "CRITICAL"
                reason.append("High Model Confidence + Amount > $1k")
                is_anomaly = True

            elif features['amount_deviation'] > 3:
                risk_level = "CRITICAL"
                reason.append("High Model Confidence + Unusual Spending for User")
                is_anomaly = True

            elif features['merchant_risk'] == 1:
                risk_level = "HIGH"
                reason.append("High Model Confidence + Online Purchase")
                is_anomaly = True

            else:
                risk_level = "MEDIUM"
                reason.append("Possible Spam - High Model Confidence")
                is_anomaly = True

        elif if_score > 0.50:

            if features['hours_since_last'] < 0.1 and features['amount'] > 100:
                risk_level = "HIGH"
                reason.append("Rapid Velocity Transaction")
                is_anomaly = True

            elif (features['hour'] < 5) and (features['amount'] > 500):
                risk_level = "MEDIUM"
                reason.append("High Value Late Night")
                is_anomaly = True

            else:
                risk_level = "LOW"

        else:
            if features['amount'] > 20000:
                risk_level = "CRITICAL"
                reason.append("Hard Rule: Amount > $20k")
                is_anomaly = True

            else:
                risk_level = "LOW"

        return is_anomaly, risk_level, ", ".join(reason)

    def _build_result(self, transaction, features, confidence):
        # Decision Tree Stage
        is_anomaly, risk_level, reason = self._apply_decision_tree_logic(confidence, features)
        return {
            'amount': features['amount'],
            'model_confidence': round(float(confidence), 4),
            'risk_level': risk_level,
            'is_anomaly': is_anomaly,
            'reason': reason,
            'is_fraud': transaction.get('is_fraud')
        }

    def score_transaction(self, transaction):
        features = self.extract_features(transaction)
        confidence = self._model_confidence(np.array([self._to_vector(features)]))[0]
        # Updates Profile for next transaction
        self.update_user_profile(transaction, features)
        return self._build_result(transaction, features, confidence)

    def process_stream(self, stream_df):
        """Scores every transaction in time order. Returns one row per transaction."""
        print(f"\nProcessing stream of {len(stream_df)} transactions...")
        if stream_df.empty:
            return pd.DataFrame()
        # Features only use transactions that came before, so they are built one at a time.
        # The model then scores them together, which is much faster than one call per row.
        rows, all_features = [], []
        for _, row in stream_df.iterrows():
            features = self.extract_features(row)
            self.update_user_profile(row, features)
            rows.append(row)
            all_features.append(features)

        confidences = self._model_confidence(np.array([self._to_vector(f) for f in all_features]))
        return pd.DataFrame([
            self._build_result(row, feats, conf)
            for row, feats, conf in zip(rows, all_features, confidences)
        ])


def evaluate(results):
    """Compares the verdicts with the real fraud labels."""
    flagged = results['is_anomaly'].astype(bool)
    fraud = results['is_fraud'].astype(bool)
    caught = int((flagged & fraud).sum())
    false_alarms = int((flagged & ~fraud).sum())
    return {
        'transactions': len(results),
        'fraud': int(fraud.sum()),
        'flagged': int(flagged.sum()),
        'caught': caught,
        'false_alarms': false_alarms,
        'precision': caught / flagged.sum() if flagged.any() else 0.0,
        'recall': caught / fraud.sum() if fraud.any() else 0.0,
        'false_alarm_rate': false_alarms / (~fraud).sum() if (~fraud).any() else 0.0
    }


def prepare_data(df):
    """Converts the Kaggle columns into the format the detector uses, sorted by time."""
    df = df.copy()
    df['trans_date_trans_time'] = pd.to_datetime(
        df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-' +
        df['Day'].astype(str) + ' ' + df['Time'].astype(str)
    )
    #Cleans Amount column removing $ and converting to float
    df['amt'] = df['Amount'].astype(str).str.replace('$', '', regex=False).astype(float)
    #Card is only a per-user index (0, 1, 2...), so User is needed to identify a card
    df['cc_num'] = df['User'].astype(str) + '-' + df['Card'].astype(str)
    df['is_fraud'] = df['Is Fraud?'] == 'Yes'
    df = df.rename(columns={'Use Chip': 'channel', 'Merchant Name': 'merchant', 'Merchant City': 'city',
                            'Merchant State': 'state', 'MCC': 'mcc', 'Errors?': 'errors'})
    return df.sort_values('trans_date_trans_time', kind='stable').reset_index(drop=True)


def load_data(num_users=20, csv_path=None, seed=42):
    """Loads the full history of randomly chosen users, downloading from Kaggle if needed."""
    if csv_path is None:
        import kagglehub
        path = kagglehub.dataset_download("ealtman2019/credit-card-transactions")
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv') and 'transactions' in f]
        if not csv_files:
            raise FileNotFoundError("No transactions CSV found in the Kaggle download")
        csv_path = os.path.join(path, csv_files[0])

    #The file is sorted by user, so taking the first rows would only cover one or two people.
    #Reading in chunks avoids holding all 24 million rows in memory.
    columns = ['User', 'Card', 'Year', 'Month', 'Day', 'Time', 'Amount', 'Use Chip', 'Merchant Name',
               'Merchant City', 'Merchant State', 'MCC', 'Errors?', 'Is Fraud?']
    users = np.random.default_rng(seed).choice(2000, size=num_users, replace=False)
    chunks = pd.read_csv(csv_path, usecols=columns, chunksize=1_000_000)
    df = pd.concat([chunk[chunk['User'].isin(users)] for chunk in chunks])
    return prepare_data(df)


def main():
    parser = argparse.ArgumentParser(description="Flag unusual credit card transactions")
    parser.add_argument('--users', type=int, default=20, help="number of users to sample (1-2000)")
    parser.add_argument('--csv', help="path to the transactions CSV; downloads it if left out")
    args = parser.parse_args()
    if not 1 <= args.users <= 2000:
        parser.error("--users must be between 1 and 2000")

    df = load_data(num_users=args.users, csv_path=args.csv)

    #Oldest 70% of data is history to train model
    split = int(len(df) * 0.7)
    detector = TransactionAnomalyDetector(contamination=0.02)
    detector.train(df.iloc[:split])
    results = detector.process_stream(df.iloc[split:])

    flagged = results[results['is_anomaly']]
    print("\n" + "=" * 50)
    print(f"ANOMALY REPORT ({len(flagged)} detected)")
    print("=" * 50)
    if not flagged.empty:
        print(flagged[['amount', 'model_confidence', 'risk_level', 'reason']].head(10).to_string())

    m = evaluate(results)
    print("\nACCURACY ON UNSEEN TRANSACTIONS")
    print(f"Fraud caught (recall):      {m['caught']} of {m['fraud']} ({m['recall']:.1%})")
    print(f"Flags that were fraud (precision): {m['caught']} of {m['flagged']} ({m['precision']:.1%})")
    print(f"Legitimate flagged by mistake:     {m['false_alarms']} ({m['false_alarm_rate']:.2%})")


if __name__ == "__main__":
    main()
