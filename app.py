
from flask import Flask, render_template, request, redirect, url_for, session, flash
from db import db
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'your_secret_key_here')
# Use MySQL by default; allow override via DATABASE_URL
default_mysql_url = 'mysql+pymysql://root:@localhost/money_risk_predictor'
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', default_mysql_url)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

# Analysis page route (moved below app initialization)
@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

# Prediction route
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    categories = ['Rent', 'Food', 'Fuel', 'Utilities', 'Medical', 'Shopping', 'Entertainment', 'Travel', 'Subscriptions', 'Others']
    result = None
    # Determine if this is a first-time user (no expenses yet)
    from models import Expense
    user_id = session['user_id']
    try:
        total_expenses = Expense.query.count()
        user_expenses = Expense.query.filter_by(user_id=user_id).count()
        # Show past form if the user has no expenses. Also show if DB is empty (first installs).
        show_past_form = True if total_expenses == 0 else (user_expenses == 0)
    except Exception:
        show_past_form = True
    if request.method == 'POST':
        # Collect form data
        expenses = {}
        expenses['past_Income'] = float(request.form.get('past_income', 0) or 0)
        expenses['current_Income'] = float(request.form.get('current_income', 0) or 0)
        for cat in categories:
            expenses[f'past_{cat}'] = float(request.form.get(f'past_{cat}', 0) or 0)
            expenses[f'current_{cat}'] = float(request.form.get(f'current_{cat}', 0) or 0)
        # Calculate features
        feats = calculate_features(expenses)
        X = np.array([
            feats['current_total_spending'],
            feats['current_spending_frequency'],
            feats['current_savings_ratio'],
            feats['current_essential_pct'],
            feats['current_non_essential_pct']
        ]).reshape(1, -1)
        # Separate feature vector for future spending regression (exclude total_spending to avoid leakage)
        X_regr = np.array([
            expenses['current_Income'],
            feats['current_spending_frequency'],
            feats['current_savings_ratio'],
            feats['current_essential_pct'],
            feats['current_non_essential_pct']
        ]).reshape(1, -1)
        # Scale features
        X_scaled = scaler.transform(X) if scaler else X
        X_regr_scaled = future_scaler.transform(X_regr) if future_scaler else X_regr
        # Fetch recent history from DB (last 6 "current" months for user)
        history_expenses = get_user_expense_history(user_id=user_id, month_type='current', limit=6)
        history_feats = calculate_history_features(history_expenses)
        # Predict risk
        risk_level = 'unknown'
        rule_risk_level = 'unknown'
        # Custom rules for risk level (deterministic thresholds)
        income_now = expenses['current_Income']
        total_spend_now = feats['current_total_spending']
        if (income_now > 0 and all(expenses[f'current_{cat}'] == 0 for cat in categories)):
            rule_risk_level = 'LOW'
        elif (income_now > 0 and total_spend_now >= income_now):
            rule_risk_level = 'HIGH'
        elif income_now > 0:
            spend_ratio = total_spend_now / income_now
            # Tightened thresholds: near-income spending is HIGH
            if spend_ratio >= 0.95:
                rule_risk_level = 'HIGH'
            elif spend_ratio >= 0.85:
                rule_risk_level = 'MEDIUM'
            else:
                rule_risk_level = 'LOW'

        # Model-based risk
        model_risk = None

        # Guardrail: if both past and current spending are zero, override to zero future spending and LOW risk
        skip_models = False
        try:
            past_total = feats.get('past_total_spending', 0)
            current_total = feats.get('current_total_spending', 0)
        except Exception:
            past_total = 0
            current_total = 0
        if float(current_total) == 0.0 and float(past_total) == 0.0:
            # Force deterministic outcome for clear zero-spend cases
            future_spending_pred = 0.0
            risk_level = 'LOW'
            rule_risk_level = 'LOW'
            model_risk = None
            source = 'rule_override'
            skip_models = True

        if not skip_models and rf_model:
            try:
                pred = rf_model.predict(X_scaled)[0]
                risk_map = {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH', '0': 'LOW', '1': 'MEDIUM', '2': 'HIGH', 'low': 'LOW', 'medium': 'MEDIUM', 'high': 'HIGH'}
                model_risk = risk_map.get(pred, str(pred).upper())
            except Exception:
                model_risk = None

        # Decide final risk: prefer model when available
        def pick_higher_risk(a, b):
            order = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
            return a if order.get(a, -1) >= order.get(b, -1) else b

        if model_risk is not None:
            # Use model prediction exclusively when available
            risk_level = model_risk
            source = 'model'
        else:
            # No model available: start with rule-based risk and allow history to raise it
            risk_level = rule_risk_level
            source = 'rules'
        # Adjust risk using historical trends if enough data
        hist_months = history_feats.get('hist_months', 0)
        # Only adjust using historical trends when no model is available
        if hist_months >= 3 and (model_risk is None):
            avg_spend = history_feats.get('hist_avg_spending', 0) or 0
            avg_income = history_feats.get('hist_avg_income', 0) or 0
            slope = history_feats.get('hist_spending_slope', 0) or 0
            volatility = history_feats.get('hist_spending_volatility', 0) or 0
            avg_non_pct = history_feats.get('hist_avg_non_essential_pct', 0) or 0

            rising_spend = slope > 0 and feats['current_total_spending'] > avg_spend * 1.1
            low_savings = feats['current_savings_ratio'] < 0.05
            overspend_vs_income = expenses['current_Income'] > 0 and feats['current_total_spending'] >= expenses['current_Income']
            high_nonessential_now = feats['current_non_essential_pct'] > max(avg_non_pct, 0.5)
            high_volatility = volatility > 0.25 * max(avg_spend, 1)

            derived_level = 'LOW'
            if rising_spend and (low_savings or overspend_vs_income):
                derived_level = 'HIGH'
            elif high_nonessential_now or high_volatility:
                derived_level = 'MEDIUM'

            risk_level = pick_higher_risk(risk_level, derived_level)
        # Store expenses in DB as a single row per month
        from models import Prediction, Expense
        # Ensure only one 'current' month record survives: remove prior ones this month
        delete_existing_current_month_expenses(user_id)
        months_to_save = ['past', 'current'] if show_past_form else ['current']
        # Compute created_at for the past month as previous calendar month (UTC)
        now = datetime.utcnow()
        prev_year, prev_month = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
        past_created_at = datetime(prev_year, prev_month, 1, 0, 0, 0)
        for month in months_to_save:
            exp_obj = Expense(
                user_id=user_id,
                month_type=month,
                income=expenses.get(f'{month}_Income', 0),
                rent=expenses.get(f'{month}_Rent', 0),
                food=expenses.get(f'{month}_Food', 0),
                fuel=expenses.get(f'{month}_Fuel', 0),
                utilities=expenses.get(f'{month}_Utilities', 0),
                medical=expenses.get(f'{month}_Medical', 0),
                shopping=expenses.get(f'{month}_Shopping', 0),
                entertainment=expenses.get(f'{month}_Entertainment', 0),
                travel=expenses.get(f'{month}_Travel', 0),
                subscriptions=expenses.get(f'{month}_Subscriptions', 0),
                others=expenses.get(f'{month}_Others', 0),
                created_at=(past_created_at if month == 'past' else None)
            )
            db.session.add(exp_obj)
        # Store prediction in DB (keep only the latest for this month)
        delete_existing_current_month_predictions(user_id)
        # If guardrail triggered, `future_spending_pred` is already set; otherwise run regressor if available
        future_spending_pred = feats['current_total_spending'] if 'future_spending_pred' not in locals() else future_spending_pred
        if not skip_models and future_spend_model:
            try:
                future_spending_pred = float(future_spend_model.predict(X_regr_scaled)[0])
                if future_spending_pred < 0:
                    future_spending_pred = 0.0
            except Exception:
                future_spending_pred = feats['current_total_spending']
        pred_obj = Prediction(
            user_id=user_id,
            risk_level=risk_level,
            future_spending=future_spending_pred,
            prediction_source=source if 'source' in locals() else None,
            model_prediction=(model_risk if model_risk is not None else None),
            rule_prediction=rule_risk_level
        )
        db.session.add(pred_obj)
        db.session.commit()
        # Generate recommendations based on risk level
        def get_recommendations(risk_level, feats):
            if risk_level == 'LOW':
                return 'Great job! Keep maintaining your healthy spending habits.'
            elif risk_level == 'MEDIUM':
                return 'Monitor your non-essential expenses and try to increase your savings.'
            elif risk_level == 'HIGH':
                return 'Reduce non-essential spending and set a strict budget to avoid overuse.'
            else:
                return 'Review your spending and income details.'

        return render_template(
            'predict.html',
            future_spending=future_spending_pred,
            risk_level=risk_level,
            recommendations=get_recommendations(risk_level, feats),
            categories=categories,
            show_past_form=show_past_form,
            prediction_source=source,
            model_prediction=(model_risk if model_risk is not None else None),
            rule_prediction=rule_risk_level
        )
    return render_template('predict.html', categories=categories, show_past_form=show_past_form)



import os
import joblib
import numpy as np
from functools import wraps

# Load models and scaler at startup
logreg_model = joblib.load('logreg_model.pkl') if os.path.exists('logreg_model.pkl') else None
rf_model = joblib.load('rf_model.pkl') if os.path.exists('rf_model.pkl') else None
scaler = joblib.load('scaler.pkl') if os.path.exists('scaler.pkl') else None
future_spend_model = joblib.load('future_spend_regressor.pkl') if os.path.exists('future_spend_regressor.pkl') else None
future_scaler = joblib.load('future_scaler.pkl') if os.path.exists('future_scaler.pkl') else (scaler if scaler is not None else None)

def calculate_features(expenses):
    essential = ['Rent', 'Food', 'Fuel', 'Utilities', 'Medical']
    non_essential = ['Shopping', 'Entertainment', 'Travel', 'Subscriptions', 'Others']
    features = {}
    for month in ['past', 'current']:
        total_spending = sum([expenses.get(f'{month}_{cat}', 0) for cat in essential + non_essential])
        spending_frequency = sum([1 for cat in essential + non_essential if expenses.get(f'{month}_{cat}', 0) > 0])
        income = expenses.get(f'{month}_Income', 1)
        savings_ratio = (income - total_spending) / income if income else 0
        essential_sum = sum([expenses.get(f'{month}_{cat}', 0) for cat in essential])
        non_essential_sum = sum([expenses.get(f'{month}_{cat}', 0) for cat in non_essential])
        essential_pct = essential_sum / total_spending if total_spending else 0
        non_essential_pct = non_essential_sum / total_spending if total_spending else 0
        features[f'{month}_total_spending'] = total_spending
        features[f'{month}_spending_frequency'] = spending_frequency
        features[f'{month}_savings_ratio'] = savings_ratio
        features[f'{month}_essential_pct'] = essential_pct
        features[f'{month}_non_essential_pct'] = non_essential_pct
    return features

def get_user_expense_history(user_id, month_type='current', limit=6):
    """Fetch the most recent Expense rows for the user and month_type."""
    from models import Expense
    try:
        return Expense.query.filter_by(user_id=user_id, month_type=month_type).order_by(Expense.created_at.desc()).limit(limit).all()
    except Exception:
        return []

def calculate_history_features(expenses_list):
    """Compute rolling features from a list of Expense ORM objects."""
    essential = ['rent', 'food', 'fuel', 'utilities', 'medical']
    non_essential = ['shopping', 'entertainment', 'travel', 'subscriptions', 'others']
    if not expenses_list:
        return {'hist_months': 0}
    totals = []
    incomes = []
    essential_ratios = []
    non_essential_ratios = []
    # oldest to newest for slope calculation stability
    for exp in reversed(expenses_list):
        total = sum(getattr(exp, cat) for cat in essential + non_essential)
        totals.append(total)
        incomes.append(exp.income)
        if total > 0:
            essential_sum = sum(getattr(exp, cat) for cat in essential)
            non_sum = sum(getattr(exp, cat) for cat in non_essential)
            essential_ratios.append(essential_sum / total)
            non_essential_ratios.append(non_sum / total)
        else:
            essential_ratios.append(0.0)
            non_essential_ratios.append(0.0)
    x = np.arange(len(totals))
    slope = 0.0
    denom = float(np.sum((x - x.mean()) ** 2))
    if denom > 0:
        slope = float(np.sum((x - x.mean()) * (np.array(totals) - np.mean(totals))) / denom)
    return {
        'hist_avg_income': float(np.mean(incomes)),
        'hist_avg_spending': float(np.mean(totals)),
        'hist_spending_slope': slope,
        'hist_spending_volatility': float(np.std(totals)),
        'hist_avg_essential_pct': float(np.mean(essential_ratios)),
        'hist_avg_non_essential_pct': float(np.mean(non_essential_ratios)),
        'hist_months': len(totals)
    }

def delete_existing_current_month_expenses(user_id):
    """Delete existing 'current' month Expense rows for this calendar month."""
    from models import Expense
    # Use UTC to align with created_at default
    now = datetime.utcnow()
    start_of_month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # Compute first day of next month
    if start_of_month.month == 12:
        start_next = start_of_month.replace(year=start_of_month.year + 1, month=1)
    else:
        start_next = start_of_month.replace(month=start_of_month.month + 1)
    try:
        q = Expense.query.filter(
            Expense.user_id == user_id,
            Expense.month_type == 'current',
            Expense.created_at >= start_of_month,
            Expense.created_at < start_next
        )
        for exp in q.all():
            db.session.delete(exp)
    except Exception:
        # If something goes wrong, avoid blocking the main flow
        pass

def delete_existing_current_month_predictions(user_id):
    """Delete existing Prediction rows for this calendar month for the user."""
    from models import Prediction
    now = datetime.utcnow()
    start_of_month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start_of_month.month == 12:
        start_next = start_of_month.replace(year=start_of_month.year + 1, month=1)
    else:
        start_next = start_of_month.replace(month=start_of_month.month + 1)
    try:
        q = Prediction.query.filter(
            Prediction.user_id == user_id,
            Prediction.created_at >= start_of_month,
            Prediction.created_at < start_next
        )
        for pred in q.all():
            db.session.delete(pred)
    except Exception:
        pass

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Dashboard route (must be present for url_for('dashboard'))
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    # Fetch latest prediction for the logged-in user (future spending)
    try:
        from models import Prediction, Expense
        latest = Prediction.query.filter_by(user_id=session['user_id']).order_by(Prediction.created_at.desc()).first()
    except Exception:
        latest = None
    latest_risk = (latest.risk_level if latest else None)
    latest_future_spending = (latest.future_spending if latest else None)

    # Compute current month risk via model from latest current-month Expense
    current_model_risk = None
    current_metrics = None
    greeting=''
    try:
        exp = Expense.query.filter_by(user_id=session['user_id'], month_type='current').order_by(Expense.created_at.desc()).first()
        if exp and rf_model:
            # Build expenses dict for 'current' month
            expenses = {
                'current_Income': float(exp.income or 0),
                'current_Rent': float(exp.rent or 0),
                'current_Food': float(exp.food or 0),
                'current_Fuel': float(exp.fuel or 0),
                'current_Utilities': float(exp.utilities or 0),
                'current_Medical': float(exp.medical or 0),
                'current_Shopping': float(exp.shopping or 0),
                'current_Entertainment': float(exp.entertainment or 0),
                'current_Travel': float(exp.travel or 0),
                'current_Subscriptions': float(exp.subscriptions or 0),
                'current_Others': float(exp.others or 0),
                # past values not needed for current risk; default to 0
                'past_Income': 0.0,
                'past_Rent': 0.0,
                'past_Food': 0.0,
                'past_Fuel': 0.0,
                'past_Utilities': 0.0,
                'past_Medical': 0.0,
                'past_Shopping': 0.0,
                'past_Entertainment': 0.0,
                'past_Travel': 0.0,
                'past_Subscriptions': 0.0,
                'past_Others': 0.0,
            }
            feats = calculate_features(expenses)
            # Compute essential/non-essential absolute sums
            _ess = ['rent','food','fuel','utilities','medical']
            _non = ['shopping','entertainment','travel','subscriptions','others']
            essential_sum = float(sum(getattr(exp, c) or 0 for c in _ess))
            non_essential_sum = float(sum(getattr(exp, c) or 0 for c in _non))
            total_spending = essential_sum + non_essential_sum
            income_val = float(exp.income or 0)
            savings = income_val - total_spending
            spend_ratio = (total_spending / income_val) if income_val else None
            savings_ratio = feats['current_savings_ratio']
            current_metrics = {
                'income': income_val,
                'total_spending': total_spending,
                'essential_sum': essential_sum,
                'non_essential_sum': non_essential_sum,
                'savings': savings,
                'spend_ratio': spend_ratio,
                'savings_ratio': savings_ratio,
                'essential_pct': feats['current_essential_pct'],
                'non_essential_pct': feats['current_non_essential_pct']
            }
            import numpy as _np
            X = _np.array([
                feats['current_total_spending'],
                feats['current_spending_frequency'],
                feats['current_savings_ratio'],
                feats['current_essential_pct'],
                feats['current_non_essential_pct']
            ]).reshape(1, -1)
            X_scaled = scaler.transform(X) if scaler else X
            pred = rf_model.predict(X_scaled)[0]
            risk_map = {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH', '0': 'LOW', '1': 'MEDIUM', '2': 'HIGH', 'low': 'LOW', 'medium': 'MEDIUM', 'high': 'HIGH'}
            current_model_risk = risk_map.get(pred, str(pred).upper())
    except Exception:
        current_model_risk = None
        current_metrics = None
    return render_template(
        'dashboard.html',
        user_name=session.get('user_name'),
        latest_risk=latest_risk,
        latest_future_spending=latest_future_spending,
        current_model_risk=current_model_risk,
        current_metrics=current_metrics,
        greeting=get_greeting()
    )

# Import models after db is initialized
with app.app_context():
    from models import User, Expense, Prediction

class get_timezone_:
    def __init__(self):
        pass

#get good morning, afternoon, evening based on user's timezone
def get_greeting():
    tz = get_timezone_()
    now = datetime.now()
    hour = now.hour
    if tz:
        try:
            import pytz
            user_tz = pytz.timezone(tz)
            now = datetime.now(user_tz)
            hour = now.hour
        except Exception:
            pass
    if 5 <= hour < 12:
        return "Good morning"
    elif 12 <= hour < 17:
        return "Good afternoon"
    else:
        return "Good evening"


# Security: Force HTTPS and set secure cookies in production
@app.before_request
def before_request():
    if not app.debug and not request.is_secure:
        url = request.url.replace('http://', 'https://', 1)
        return redirect(url)

@app.after_request
def set_secure_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
        "img-src 'self' data:; "
        "font-src 'self' https://cdn.jsdelivr.net; "
    )
    session.permanent = True
    app.permanent_session_lifetime = 3600
    response.set_cookie('session', httponly=True, secure=not app.debug, samesite='Lax')
    return response

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(403)
def forbidden(e):
    return render_template('403.html'), 403

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

# API endpoint for expenditure analysis data
@app.route('/api/analysis_data')
@login_required
def api_analysis_data():
    from flask import jsonify
    user_id = session['user_id']
    month = request.args.get('month', 'current')
    from models import Expense, Prediction
    essential = ['rent', 'food', 'fuel', 'utilities', 'medical']
    non_essential = ['shopping', 'entertainment', 'travel', 'subscriptions', 'others']

    if month in ['current', 'past']:
        exp = Expense.query.filter_by(user_id=user_id, month_type=month).order_by(Expense.created_at.desc()).first()
        if not exp:
            return jsonify({'categories': {}, 'essential': 0, 'non_essential': 0, 'total_spending': 0, 'income': 0, 'savings': 0})
        categories = {cat.capitalize(): getattr(exp, cat) for cat in essential + non_essential}
        essential_sum = sum([getattr(exp, cat) for cat in essential])
        non_essential_sum = sum([getattr(exp, cat) for cat in non_essential])
        total_spending = essential_sum + non_essential_sum
        income = exp.income
        savings = income - total_spending
        return jsonify({
            'categories': categories,
            'essential': essential_sum,
            'non_essential': non_essential_sum,
            'total_spending': total_spending,
            'income': income,
            'savings': savings
        })
    elif month == 'future':
        pred = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).first()
        if not pred:
            return jsonify({'categories': {}, 'essential': 0, 'non_essential': 0, 'total_spending': 0, 'income': 0, 'savings': 0})
        # Use latest current month distribution as proxy for category breakdown
        exp = Expense.query.filter_by(user_id=user_id, month_type='current').order_by(Expense.created_at.desc()).first()
        future_spending = pred.future_spending or 0
        categories = {}
        essential_sum = 0.0
        non_essential_sum = 0.0
        if exp:
            current_total = sum([getattr(exp, cat) for cat in essential + non_essential])
            if current_total > 0:
                for cat in essential + non_essential:
                    ratio = getattr(exp, cat) / current_total
                    value = ratio * future_spending
                    categories[cat.capitalize()] = value
                    if cat in essential:
                        essential_sum += value
                    else:
                        non_essential_sum += value
        total_spending = future_spending
        income = exp.income if exp else 0
        savings = income - total_spending
        return jsonify({
            'categories': categories,
            'essential': essential_sum,
            'non_essential': non_essential_sum,
            'total_spending': total_spending,
            'income': income,
            'savings': savings
        })
    else:
        # Unknown month type
        return jsonify({'categories': {}, 'essential': 0, 'non_essential': 0, 'total_spending': 0, 'income': 0, 'savings': 0})

# API endpoint for 12-month essential vs non-essential trend
@app.route('/api/essential_trend')
@login_required
def api_essential_trend():
    from flask import jsonify
    from models import Expense
    user_id = session['user_id']
    # Compute start of the month 11 months ago (inclusive of current month)
    now = datetime.utcnow()
    start_month = now.month - 11
    start_year = now.year
    while start_month <= 0:
        start_month += 12
        start_year -= 1
    start_date = datetime(start_year, start_month, 1)

    # Fetch expenses in range
    q = Expense.query.filter(
        Expense.user_id == user_id,
        Expense.created_at >= start_date
    ).order_by(Expense.created_at.desc())

    essential = ['rent', 'food', 'fuel', 'utilities', 'medical']
    non_essential = ['shopping', 'entertainment', 'travel', 'subscriptions', 'others']

    # Group by year-month and keep the latest record per month
    by_month = {}
    for exp in q.all():
        ym = f"{exp.created_at.year:04d}-{exp.created_at.month:02d}"
        if ym not in by_month:
            by_month[ym] = exp

    # Sort keys ascending and cap to 12 entries
    months_sorted = sorted(by_month.keys())[-12:]
    labels = []
    essential_vals = []
    non_essential_vals = []
    for ym in months_sorted:
        exp = by_month[ym]
        ess_sum = float(sum(getattr(exp, cat) for cat in essential))
        non_sum = float(sum(getattr(exp, cat) for cat in non_essential))
        labels.append(ym)
        essential_vals.append(ess_sum)
        non_essential_vals.append(non_sum)

    return jsonify({
        'labels': labels,
        'essential': essential_vals,
        'non_essential': non_essential_vals
    })


# Error handlers
@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(403)
def forbidden(e):
    return render_template('403.html'), 403

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


# Registration route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))
        password_hash = generate_password_hash(password)
        user = User(name=name, email=email, password_hash=password_hash)
        db.session.add(user)
        db.session.commit()
        flash('Registration successful. Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            flash('Login successful.', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password.', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

# Logout route
@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'success')
    return redirect(url_for('login'))

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    host = os.environ.get('HOST', '127.0.0.1')
    app.run(debug=True, host=host, port=port)
