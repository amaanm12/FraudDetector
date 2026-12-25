import numpy as np
import pandas as pd
import pytest

from fraud_detector import TransactionAnomalyDetector, evaluate, prepare_data


def transaction(amount=50.0, channel='Swipe Transaction', time='2020-01-01 12:00', card='0-0'):
    return {'trans_date_trans_time': time, 'amt': amount, 'channel': channel, 'cc_num': card}


def raw_rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        'User': rng.integers(0, 3, n), 'Card': 0, 'Year': 2020, 'Month': rng.integers(1, 13, n),
        'Day': rng.integers(1, 29, n), 'Time': [f'{h:02d}:15' for h in rng.integers(8, 22, n)],
        'Amount': [f'${a:.2f}' for a in rng.normal(40, 10, n)],
        'Use Chip': 'Swipe Transaction', 'Merchant Name': rng.integers(0, 30, n),
        'Merchant City': rng.choice(['Miami', 'Tampa', 'Orlando'], n), 'Merchant State': 'FL',
        'MCC': rng.choice([5411, 5812, 5541], n), 'Errors?': None, 'Is Fraud?': 'No'})


def test_online_transactions_are_marked_risky():
    d = TransactionAnomalyDetector()
    assert d.extract_features(transaction(channel='Online Transaction'))['merchant_risk'] == 1
    assert d.extract_features(transaction())['merchant_risk'] == 0


def test_same_card_index_from_different_users_stays_separate():
    df = prepare_data(raw_rows())
    assert df['cc_num'].nunique() == 3


def test_refunds_give_finite_features():
    features = TransactionAnomalyDetector().extract_features(transaction(amount=-99.0))
    assert np.isfinite(features['log_amount'])


def test_first_transaction_is_not_rapid():
    d = TransactionAnomalyDetector()
    first = d.extract_features(transaction(amount=500))
    assert d._apply_decision_tree_logic(0.6, first)[0] is False
    d.update_user_profile(transaction(amount=500), first)
    second = d.extract_features(transaction(amount=500, time='2020-01-01 12:02'))
    assert d._apply_decision_tree_logic(0.6, second)[2] == 'Rapid Velocity Transaction'


def test_stream_matches_scoring_one_at_a_time():
    df = prepare_data(raw_rows())
    a, b = TransactionAnomalyDetector(), TransactionAnomalyDetector()
    a.train(df[:300])
    b.train(df[:300])
    stream = a.process_stream(df[300:])
    single = pd.DataFrame([b.score_transaction(row) for _, row in df[300:].iterrows()])
    pd.testing.assert_frame_equal(stream, single)


def test_evaluate():
    m = evaluate(pd.DataFrame({'is_anomaly': [True, True, False, False], 'is_fraud': [True, False, True, False]}))
    assert (m['caught'], m['false_alarms']) == (1, 1)
    assert m['precision'] == pytest.approx(0.5) and m['recall'] == pytest.approx(0.5)
