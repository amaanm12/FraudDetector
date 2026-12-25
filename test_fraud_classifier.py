import numpy as np
import pandas as pd
import pytest

from fraud_classifier import build_features, train_classifier
from fraud_detector import prepare_data
from test_fraud_detector import raw_rows


def test_features_never_use_future_transactions():
    df = prepare_data(raw_rows())
    everything = build_features(df)
    first_half = build_features(df.iloc[:200])
    pd.testing.assert_frame_equal(everything.iloc[:200], first_half)


def test_history_features_match_a_hand_worked_example():
    raw = pd.DataFrame({
        'User': 0, 'Card': 0, 'Year': 2020, 'Month': 1, 'Day': [1, 1, 3], 'Time': ['10:00', '12:00', '12:00'],
        'Amount': ['$10.00', '$30.00', '$50.00'], 'Use Chip': 'Swipe Transaction',
        'Merchant Name': [1, 1, 2], 'Merchant City': ['Miami', 'Miami', 'Rome'],
        'Merchant State': ['FL', 'FL', 'Italy'], 'MCC': 5411, 'Errors?': [None, None, 'Bad PIN'], 'Is Fraud?': 'No'})
    f = build_features(prepare_data(raw))
    assert list(f['new_merchant']) == [1, 0, 1]
    assert list(f['is_foreign']) == [0, 0, 1]
    assert list(f['bad_credentials']) == [0, 0, 1]
    assert list(f['transactions_last_24h']) == [0, 1, 0]
    assert f['hours_since_last'].iloc[1] == 2
    # Past spending was $10 and $30: mean 20, standard deviation 10
    assert f['amount_deviation'].iloc[2] == pytest.approx(3.0)


def test_classifier_learns_an_obvious_pattern():
    raw = raw_rows(n=4000)
    fraud = np.random.default_rng(1).random(len(raw)) < 0.05
    raw.loc[fraud, 'Merchant State'] = 'Italy'
    raw.loc[fraud, 'Is Fraud?'] = 'Yes'
    df = prepare_data(raw)
    features = build_features(df)
    model = train_classifier(features.iloc[:3000], df['is_fraud'].iloc[:3000])
    flagged = model.score(features.iloc[3000:]) >= model.threshold
    assert (flagged == df['is_fraud'].iloc[3000:]).mean() > 0.99
