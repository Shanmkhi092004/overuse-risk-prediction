from db import db
from datetime import datetime

class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(512), nullable=False)
    expenses = db.relationship('Expense', backref='user', lazy=True)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Expense(db.Model):
    __tablename__ = 'expenses'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    month_type = db.Column(db.String(10), nullable=False)  # 'past' or 'current'
    income = db.Column(db.Float, nullable=False)
    rent = db.Column(db.Float, nullable=False)
    food = db.Column(db.Float, nullable=False)
    fuel = db.Column(db.Float, nullable=False)
    utilities = db.Column(db.Float, nullable=False)
    medical = db.Column(db.Float, nullable=False)
    shopping = db.Column(db.Float, nullable=False)
    entertainment = db.Column(db.Float, nullable=False)
    travel = db.Column(db.Float, nullable=False)
    subscriptions = db.Column(db.Float, nullable=False)
    others = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    risk_level = db.Column(db.String(10), nullable=False)
    future_spending = db.Column(db.Float, nullable=False)
    # provenance: where the prediction came from ('model', 'rules', 'rule_override')
    prediction_source = db.Column(db.String(32), nullable=True)
    # store model and rule decisions for auditing
    model_prediction = db.Column(db.String(16), nullable=True)
    rule_prediction = db.Column(db.String(16), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
