"""Train a regressor for future spending and save model + scaler.

This script expects `indian_personal_finance.csv` in the workspace with columns:
Income,Rent,Food,Fuel,Utilities,Medical,Shopping,Entertainment,Travel,Subscriptions,Others,risk_level

It will construct features similar to the app's regressor:
- income
- spending_frequency (count of non-zero categories)
- savings_ratio
- essential_pct
- non_essential_pct

Target will be `total_spending` (sum of categories). The model and scaler are saved as:
- future_spend_regressor.pkl
- future_scaler.pkl

Usage:
python train_future_spend.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
    y = df['total_spending']
    return X, y


def train_and_save():
    df = load_data()
    X, y = make_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train_s, y_train)
    score = model.score(X_test_s, y_test)
    print(f"R^2 on test set: {score:.4f}")
    joblib.dump(model, 'future_spend_regressor.pkl')
    joblib.dump(scaler, 'future_scaler.pkl')
    print('Saved future_spend_regressor.pkl and future_scaler.pkl')


if __name__ == '__main__':
    train_and_save()
