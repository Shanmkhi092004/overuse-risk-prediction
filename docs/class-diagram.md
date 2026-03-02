# Money Predictor — Class Diagram

This diagram shows core data models and their relationships.

```mermaid
classDiagram
    direction LR

    class User {
        int id
        string name
        string email
        string password_hash
        +expenses : List<Expense>
        +predictions : List<Prediction>
    }

    class Expense {
        int id
        int user_id
        string month_type
        float income
        float rent
        float food
        float fuel
        float utilities
        float medical
        float shopping
        float entertainment
        float travel
        float subscriptions
        float others
        datetime created_at
    }

    class Prediction {
        int id
        int user_id
        string risk_level
        float future_spending
        string prediction_source
        string model_prediction
        string rule_prediction
        datetime created_at
    }

    User "1" --> "*" Expense : has many
    User "1" --> "*" Prediction : has many
```

Notes:
- `Expense.user_id` and `Prediction.user_id` are foreign keys to `User.id`.
- Backrefs in SQLAlchemy (`backref='user'`) allow `Expense.user` and `Prediction.user`.

## PlantUML Version

The same model in PlantUML format (see [docs/class-diagram.puml](docs/class-diagram.puml)):

```plantuml
@startuml
skinparam classAttributeIconSize 0

class User {
    +id: int
    +name: string
    +email: string
    +password_hash: string
}

class Expense {
    +id: int
    +user_id: int
    +month_type: string
    +income: float
    +rent: float
    +food: float
    +fuel: float
    +utilities: float
    +medical: float
    +shopping: float
    +entertainment: float
    +travel: float
    +subscriptions: float
    +others: float
    +created_at: datetime
}

class Prediction {
    +id: int
    +user_id: int
    +risk_level: string
    +future_spending: float
    +prediction_source: string
    +model_prediction: string
    +rule_prediction: string
    +created_at: datetime
}

User "1" --> "*" Expense : has many
User "1" --> "*" Prediction : has many
@enduml
```
