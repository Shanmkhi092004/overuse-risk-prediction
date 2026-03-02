import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import joblib

CSV = 'indian_personal_finance.csv'


def load_data(path=CSV):
    df = pd.read_csv(path)
    return df


def make_features(df):
    essential = ['Rent', 'Food', 'Fuel', 'Utilities', 'Medical']
    non_essential = ['Shopping', 'Entertainment', 'Travel', 'Subscriptions', 'Others']
    cats = essential + non_essential
    df['total_spending'] = df[cats].sum(axis=1)
    df['spending_frequency'] = (df[cats] > 0).sum(axis=1)
    # Safe savings_ratio: avoid division by zero
    df['savings_ratio'] = 0.0
    mask_income = df['Income'] != 0
    df.loc[mask_income, 'savings_ratio'] = (df.loc[mask_income, 'Income'] - df.loc[mask_income, 'total_spending']) / df.loc[mask_income, 'Income']
    # Safe percentage features: when total_spending == 0 set pct to 0
    df['essential_pct'] = 0.0
    df['non_essential_pct'] = 0.0
    mask_total = df['total_spending'] != 0
    df.loc[mask_total, 'essential_pct'] = df.loc[mask_total, essential].sum(axis=1) / df.loc[mask_total, 'total_spending']
    df.loc[mask_total, 'non_essential_pct'] = df.loc[mask_total, non_essential].sum(axis=1) / df.loc[mask_total, 'total_spending']
    X = df[['Income', 'spending_frequency', 'savings_ratio', 'essential_pct', 'non_essential_pct']].fillna(0)
    # Map risk_level to numeric labels
    mapping = {'low': 0, 'medium': 1, 'high': 2, 'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
    y = df['risk_level'].map(mapping).fillna(0).astype(int)
    return X, y


def train_and_save():
    df = load_data()
    X, y = make_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train_s, y_train)
    y_pred_rf = rf.predict(X_test_s)

    # Logistic Regression
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(X_train_s, y_train)
    y_pred_log = logreg.predict(X_test_s)

    # Metrics
    acc_rf = accuracy_score(y_test, y_pred_rf)
    acc_log = accuracy_score(y_test, y_pred_log)
    prec_rf = precision_score(y_test, y_pred_rf, average='weighted', zero_division=0)
    prec_log = precision_score(y_test, y_pred_log, average='weighted', zero_division=0)
    rec_rf = recall_score(y_test, y_pred_rf, average='weighted', zero_division=0)
    rec_log = recall_score(y_test, y_pred_log, average='weighted', zero_division=0)

    print('RandomForestClassifier metrics:')
    print(f'  Accuracy: {acc_rf:.4f}, Precision(weighted): {prec_rf:.4f}, Recall(weighted): {rec_rf:.4f}')
    print('Classification report (RF):')
    print(classification_report(y_test, y_pred_rf, zero_division=0))
    print('LogisticRegression metrics:')
    print(f'  Accuracy: {acc_log:.4f}, Precision(weighted): {prec_log:.4f}, Recall(weighted): {rec_log:.4f}')
    print('Classification report (LogReg):')
    print(classification_report(y_test, y_pred_log, zero_division=0))

    joblib.dump(rf, 'rf_model.pkl')
    joblib.dump(logreg, 'logreg_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print('Saved rf_model.pkl, logreg_model.pkl, scaler.pkl')


if __name__ == '__main__':
    train_and_save()
