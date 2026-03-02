from app import app
from db import db

if __name__ == "__main__":
    with app.app_context():
        from models import User, Expense, Prediction
        db.create_all()
        print("All tables created successfully.")
