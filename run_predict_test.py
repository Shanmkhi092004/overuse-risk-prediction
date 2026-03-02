"""Test script: create a test user, POST to /predict, and compare saved future_spending with regressor output."""

import joblib
import numpy as np
from app import app, db
from models import User, Expense, Prediction
from datetime import datetime

TEST_EMAIL = 'test+auto@example.com'
TEST_NAME = 'AutoTest'

# sample form data
categories = ['Rent', 'Food', 'Fuel', 'Utilities', 'Medical', 'Shopping', 'Entertainment', 'Travel', 'Subscriptions', 'Others']
form = {}
form['current_income'] = '70000'
# Create category values summing to ~69000
vals = [18000,12000,4000,3000,2000,6000,4000,4000,1500,1000]
for cat, v in zip(categories, vals):
    form[f'current_{cat}'] = str(v)
# Include past fields (not necessary if show_past_form hidden)
form['past_income'] = '65000'
for cat, v in zip(categories, vals):
    form[f'past_{cat}'] = '0'

with app.app_context():
    # Ensure test user exists
    user = User.query.filter_by(email=TEST_EMAIL).first()
    if not user:
        user = User(name=TEST_NAME, email=TEST_EMAIL, password_hash='not_used')
        db.session.add(user)
        db.session.commit()
    user_id = user.id

    # Ensure there's at least one Expense so show_past_form is False (optional)
    e = Expense.query.filter_by(user_id=user_id).first()
    if not e:
        e = Expense(user_id=user_id, month_type='current', income=60000, rent=15000, food=8000, fuel=3000, utilities=2000, medical=1500, shopping=4000, entertainment=2500, travel=3000, subscriptions=1000, others=500, created_at=datetime.utcnow())
        db.session.add(e)
        db.session.commit()

    # load regressor and scaler to compute expected value
    try:
        regr = joblib.load('future_spend_regressor.pkl')
        scaler = joblib.load('future_scaler.pkl')
        # build feature vector used by app: Income, spending_frequency, savings_ratio, essential_pct, non_essential_pct
        income = float(form['current_income'])
        ess = sum([float(form[f'current_{c}']) for c in ['Rent','Food','Fuel','Utilities','Medical']])
        non = sum([float(form[f'current_{c}']) for c in ['Shopping','Entertainment','Travel','Subscriptions','Others']])
        total = ess + non
        spending_frequency = sum([1 for c in categories if float(form[f'current_{c}']) > 0])
        savings_ratio = (income - total) / income if income else 0
        essential_pct = ess / total if total else 0
        non_essential_pct = non / total if total else 0
        X_regr = np.array([[income, spending_frequency, savings_ratio, essential_pct, non_essential_pct]])
        X_regr_s = scaler.transform(X_regr)
        expected = float(regr.predict(X_regr_s)[0])
    except Exception as ex:
        regr = None
        expected = None

    # Use test client to POST to /predict
    with app.test_client() as c:
        with c.session_transaction() as sess:
            sess['user_id'] = user_id
            sess['user_name'] = user.name
        before_exp_count = Expense.query.filter_by(user_id=user_id).count()
        before_pred_count = Prediction.query.filter_by(user_id=user_id).count()
        resp = c.post('/predict', data=form, follow_redirects=True)
        print('POST /predict status_code:', resp.status_code)
        print('Response length:', len(resp.get_data(as_text=True)))
        # print a small part of response for debugging
        print(resp.get_data(as_text=True)[:1000])
        after_exp_count = Expense.query.filter_by(user_id=user_id).count()
        after_pred_count = Prediction.query.filter_by(user_id=user_id).count()
        print('Expenses before/after:', before_exp_count, after_exp_count)
        print('Predictions before/after:', before_pred_count, after_pred_count)

    # Fetch latest prediction
    pred = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).first()
    if pred:
        print('Saved future_spending in DB:', pred.future_spending)
    else:
        print('No prediction saved')

    if expected is not None and pred:
        print('Expected by regressor:', expected)
        diff = abs(pred.future_spending - expected)
        print('Difference:', diff)
        print('Match within 1%:', diff <= 0.01 * max(1, expected))
    else:
        print('Regressor or prediction missing; cannot compare')
