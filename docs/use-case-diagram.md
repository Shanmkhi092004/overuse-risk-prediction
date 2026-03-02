# Money Predictor — Use Case Diagram

PlantUML source and quick preview options for the main user flows.

- Source: see [docs/use-case-diagram.puml](docs/use-case-diagram.puml)

```plantuml
@startuml
left to right direction
skinparam packageStyle rectangle
skinparam usecaseBackgroundColor #EEF6FF
skinparam usecaseBorderColor #3366CC
skinparam actorStyle awesome

actor "Guest" as Guest
actor "User" as User

rectangle "Money Predictor" {
  usecase "Register" as UC_Register
  usecase "Login" as UC_Login
  usecase "Logout" as UC_Logout
  usecase "View Dashboard" as UC_Dashboard
  usecase "Enter Expenses" as UC_Enter
  usecase "Submit for Prediction" as UC_Submit
  usecase "Get Risk Assessment" as UC_Risk
  usecase "Get Future Spending" as UC_Future
  usecase "View Analysis" as UC_Analysis
  usecase "View 12-Month Trend" as UC_Trend
}

Guest --> UC_Register
Guest --> UC_Login
User --> UC_Logout
User --> UC_Dashboard
User --> UC_Enter
User --> UC_Submit
User --> UC_Analysis
User --> UC_Trend

UC_Submit --> UC_Risk : <<include>>
UC_Submit --> UC_Future : <<include>>
UC_Analysis --> UC_Trend : <<include>>

note top of "Money Predictor"
Many actions require authentication (login).
APIs: /api/analysis_data, /api/essential_trend
end note

@enduml
```

Render tips:
- VS Code: install a PlantUML extension and open the `.puml` file.
- CLI:
```bash
plantuml docs/use-case-diagram.puml
open docs/use-case-diagram.png
```
