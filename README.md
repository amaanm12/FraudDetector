# FraudDetector
Finds fraudulent credit card transactions in two ways, and compares them on the same data:

1. **Anomaly detector:** an Isolation Forest plus hand-written rules. It looks for unusual spending and never sees fraud labels.
2. **Classifier:** gradient-boosted trees that learn from past fraud and each card's history.

## Results
Trained on 1.7 million transactions from 200 random users, then tested on the 745,188 that came next. Only 770 of those (0.1%) were fraud.

| | Fraud caught | Flags that were fraud | Legitimate flagged |
|---|---|---|---|
| Anomaly detector | 50 of 770 (6.5%) | 50 of 1,911 (2.6%) | 1,861 |
| Classifier | 319 of 770 (41.4%) | 319 of 386 (82.6%) | 67 |
| Classifier, same number of flags as the anomaly detector | 560 of 770 (72.7%) | 560 of 1,911 (29.3%) | 1,351 |

**With the same number of flags, the classifier catches 11 times as much fraud.** Its average precision is 0.612, where random guessing would score 0.001.

### What I learned
- **Unusual is not the same as fraudulent.** The anomaly detector mostly flagged large but legitimate purchases.
- **Context matters.** The most useful signals were whether the purchase was online, the type of store, whether it was abroad, and how the amount compared with the card's usual spending at that type of store.
- **The cutoff is a business choice.** Flagging more transactions catches more fraud, but bothers more real customers.

### Limitations
The dataset is synthetic, so results on real transactions would differ. The numbers come from one random sample of users, and the same users appear in the training and test periods.

## How the test is kept fair
- The oldest 70% of transactions are used for training and the newest 30% for testing.
- Settings and the flagging cutoff are chosen on the last part of the training period, never on the test period.
- History features use only earlier transactions on the same card. A test checks this.
- Overall accuracy is not reported, because flagging nothing at all would score 99.9%.

## Installation
```bash
python -m pip install -r requirements.txt
```
## Usage
```bash
python fraud_classifier.py    # trains the classifier and compares both approaches
python fraud_detector.py      # runs only the anomaly detector, on 20 users
python -m pytest              # runs the tests
```
Add `--users 50` to either program to change the number of users. The first run downloads IBM's synthetic [credit card transactions dataset](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions) from Kaggle.

## Classifier Features
- **Transaction:** amount, refund, time, online or chip, store type, foreign country, errors such as a wrong PIN
- **New for this card:** merchant, city, store type
- **Compared with past spending:** the card's average, and its average at that type of store
- **Speed:** hours since the last purchase, and purchases in the last 24 hours

## Anomaly Detector Features
Each transaction is represented as a multidimensional feature vector capturing patterns
1. Temporal Features: Cyclical encoding of the hour using sine/cosine transformations to capture 24-hour spending patterns
2. Amount Features: Log-normalized transaction amounts to handle skewed distributions, with raw amounts used in the rules
3. User-Relative Features: Z-score deviation from the card's historical spending average; hours since last transaction (used in the rules)
4. Transaction Risk: Binary flag for online purchases, where the card is not physically present
### User Profiling
The system maintains a rolling profile for each card (lookback window = 100 transactions) that dynamically updates mean and standard deviation of spending amounts, enabling personalized anomaly detection that adapts to changes in spending behavior.

## Anomaly Detector Design
### Two Stage Approach
1. Isolation Forest provides probabilistic anomaly scoring (0.0–1.0 confidence) based on learned feature distributions. This is a scaled anomaly score, not a calibrated probability of fraud
2. Decision Tree Logic applies business rules and risk thresholds, making the final verdict interpretable to stakeholders

This hybrid approach balances statistical rigor with explainability which is critical for financial institutions where flagged transactions must justify intervention.

#### Why Isolation Forest
- No fraud examples needed: Fraud detection datasets are typically imbalanced (fraud is rare). Isolation Forest learns what "normal" looks like from historical data without requiring labeled fraud cases
- Handles unusual spending patterns: Works well when users have different spending profiles (some spend $100/day, others $1,000/day). Doesn't assume everyone's behavior follows the same pattern

#### Why Decision Tree
- Interpretability: Non-technical employees can understand why a transaction was flagged
- Safety rails: Hard rules (e.g., $20k limit) enforce business constraints regardless of model confidence
- Velocity checks: Rapid successive transactions are often fraudulent, easy to detect with simple thresholds

## Real World Evolution Path
### 1. Improved Feature Engineering
For Production add more features including
1. Device & Network: Does the IP address match the cardholder's location? Are they using a new device?
2. Geographic Inconsistencies: Card used in New York at 2 PM, then Miami at 3 PM
3. Social Graph: Is the merchant a known fraud site? Does it share common customers with other fraud cases?

#### Why are these important
1. Fraudsters will often spend in different locations than the User's hometown and can use a different device
2. A $200 charge is fine at Target however the same $200 on a random cryptocurrency exchange at 3 AM is suspicious

#### Implementation
1. Partner with payment processor to access device IDs, IP geolocation, VPN detection
2. Integrate merchant blacklists (known scam sites, phishing URLs)
3. Build a graph database of merchant to fraud case relationships

### 2. Personalized Thresholds
Currently thresholds are the same for all users. Thresholds should vary
1. Segment users by risk profile: students (low spend), business owners (high spend), elderly (less likely using online purchases)
2. Merchant-specific rules: Stricter rules for high-risk merchants (casinos, wire transfers, cryptocurrency)
3. Time-based rules: Different thresholds for big holidays such as Christmas or Black Friday vs a regular day

#### Why these are important
1. $3000 for a business is nothing but for a student, this could be their entire account so it's important the transaction is stopped
2. Elderly people are generally not spending much online compared to the average middle aged person
3. Should not stop big transactions on big holidays as could result in users getting frustrated that their transaction is not going through

#### Implementation
1. Segment cardholder database into 10–20 risk cohorts (age, income, usage patterns, history)
2. Calibrate thresholds separately for each cohort using past dispute data
3. Adjust thresholds monthly based on business metrics (fraud loss, customer complaints, operational cost)

### 3. Real Time Processing
Currently, trains once on historical data and processes transactions one at a time in batch. For Production
1. Subsecond decision latency: Transactions must be approved/declined before the customer leaves the register (< 200ms)
2. Continuous learning: Model should update hourly or daily as new fraud patterns emerge, not quarterly
3. High throughput: Should process 1,000s of transactions per second

#### Implementation
1. Deploy model to stream processing infrastructure such as AWS Kinesis instead of batch jobs
2. Pre-compute user profiles in a fast cache like Redis so lookups are instant and background jobs update cache every minute
3. Use model serving infrastructure  like TensorFlow Serving that keeps copies of current model in memory
4. Set up automated retraining: Daily scheduled jobs that train new models on yesterday's transactions
