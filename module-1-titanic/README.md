# Module 1 — Titanic: EDA + бинарная классификация

**Автор:** Люпп М.В., группа АСОиУбз-23-1
**Дисциплина:** Машинное обучение (продвинутый уровень), модуль 1 «Введение в Data Science и EDA»
**Дата обучения:** 2026-12-10
**Отчёт:** [`notebook.ipynb`](notebook.ipynb) — 14 разделов строго по структуре методички

## 📊 Результаты

Отложенная выборка — 179 пассажиров (20% от train, `random_state=42`, `stratify=y`), порог классификации 0.5.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.8045** | **0.7833** | **0.6812** | **0.7287** | **0.8486** |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 |
| Random Forest (бонус) | 0.7933 | 0.7759 | 0.6522 | 0.7087 | 0.8365 |

**Лучшая модель:** Logistic Regression, ROC-AUC = 0.8486 (цель задания — не ниже 0.80).
**Время обучения:** LR — 0.01 сек, DT — 0.00 сек, RF — 0.84 сек.
**Матрица ошибок лучшей модели:** TN = 97, FP = 13, FN = 22, TP = 47.

Полные метрики в машинночитаемом виде — [`models/metrics.json`](models/metrics.json).

## 🚀 Быстрый старт: загрузка модели из репозитория

```python
import json
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/MatVanga152/ml-course-lyupp/main/module-1-titanic"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = json.load(BytesIO(requests.get(f"{BASE_URL}/models/feature_cols.json").content))

print(len(feature_cols), "признаков загружено")   # 10
```

Порядок признаков в `feature_cols.json` обязателен: Logistic Regression обучена на матрице
`['Pclass', 'Sex_Encoded', 'Age', 'SibSp', 'Parch', 'Fare', 'Family_Size', 'Is_Alone', 'Embarked_Q', 'Embarked_S']`.

## 📁 Структура

```
module-1-titanic/
├── README.md              ← этот файл
├── notebook.ipynb         ← полный отчёт (14 разделов)
├── data/
│   ├── train.csv          ← 891 строка, есть Survived
│   ├── test.csv           ← 418 строк, без Survived
│   └── titanic_info.md    ← описание датасета и пропусков
├── models/
│   ├── lr_model.pkl       ← Logistic Regression
│   ├── dt_model.pkl       ← Decision Tree
│   ├── rf_model.pkl       ← Random Forest (бонус)
│   ├── scaler.pkl         ← StandardScaler (для LR)
│   ├── le_sex.pkl         ← LabelEncoder для Sex
│   ├── feature_cols.json  ← список и порядок 10 признаков
│   └── metrics.json       ← метрики всех моделей
├── examples/
│   ├── eda_plots.png
│   ├── eda_missing.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── lr_coefficients.png
│   └── dt_importances.png
└── requirements.txt
```

## 🔧 Как воспроизвести

```bash
cd module-1-titanic
pip install -r requirements.txt
jupyter notebook notebook.ipynb     # затем: Kernel → Restart & Run All
```

Все пути в ноутбуке относительные (`data/train.csv`, `models/...`), поэтому запускать нужно из папки
`module-1-titanic/`.

## 🧠 Ключевые выводы

- **Пол — сильнейший предиктор:** женщины выживали в 74.2% случаев, мужчины — в 18.9%.
- **Класс билета:** 1-й — 63.0%, 2-й — 47.3%, 3-й — 24.2%.
- **Семья:** одиночки выживали в 30.4%, пассажиры с семьёй из 2–3 человек — в 55.3–57.8%, с семьёй из 4 человек — в 72.4%; резко падают шансы только у больших семей (5 и более) — 16.1%.
- **Возраст:** дети до 12 лет — 58.0%, пассажиры старше 60 — 22.7%.
- Конструирование признаков `Family_Size`, `Is_Alone`, `Age_Group` позволило линейной модели уловить нелинейный эффект размера семьи.

## ⚠️ Особенность кодирования пола

`LabelEncoder` сортирует классы по алфавиту, поэтому получается `female → 0`, `male → 1`
(а не наоборот, как предполагалось в примере методички). Кодирование в `predict_passenger`
синхронизировано с обучением: единица означает **мужчину**. При обратном соответствии
признак инвертировался бы, и модель предсказывала бы противоположное.

## 📚 Источники

См. раздел 13 в `notebook.ipynb`: Géron (2022), McKinney (2022), Kaggle Titanic, документация
scikit-learn / pandas / seaborn, Fawcett (2006), James et al. (2021).
