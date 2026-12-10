# Датасет Telco Customer Churn — описание

**Источник:** Kaggle — https://www.kaggle.com/datasets/blastchar/telco-customer-churn

| Показатель | Значение |
|---|---|
| Всего записей | 7043 |
| Столбцов | 21 |
| Признаков | 19 (+ `customerID` + целевая `Churn`) |
| Числовых признаков | 3 (`SeniorCitizen`, `tenure`, `MonthlyCharges`) |
| Категориальных признаков | 18 |
| Пропусков в `TotalCharges` | 11 (клиенты с `tenure = 0`) |

**Распределение классов:**
- No (остался): 5174 (73.5%) — мажоритарный класс;
- Yes (ушёл): 1869 (26.5%) — миноритарный класс.

**Структура признаков:**
| Тип | Количество | Примеры |
|---|---|---|
| Демографические | 4 | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Услуги | 9 | `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, `StreamingTV` |
| Аккаунт | 6 | `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `tenure` |

**Целевая переменная:** `Churn` (Yes/No → 1/0). Дисбаланс 73.5 / 26.5 — умеренный.