# 🏠 Module 2 — House Prices: предобработка и регрессия

**Автор:** Люпп М.В., группа АСОиУбз-23-1
**Дисциплина:** Машинное обучение и ИИ, модуль 2 «Предобработка данных и базовые алгоритмы регрессии»
**Дата обучения:** 2026-12-10
**Отчёт:** [`notebook.ipynb`](notebook.ipynb) — 14 разделов строго по структуре методички

## 📊 Результаты

Отложенная выборка — 292 дома (20% от train после удаления 2 выбросов), `random_state=42`.
Метрики в логарифмическом пространстве (цель `log1p(SalePrice)`) и в долларах после `expm1`.

| Модель | RMSE (log) | MAE (log) | R² | RMSE ($) | MAE ($) |
|---|---|---|---|---|---|
| Linear Regression | 0.1322 | 0.0920 | 0.8964 | $22 333 | $15 626 |
| Ridge (`alpha=1.0`) | 0.1302 | 0.0913 | 0.8994 | $22 203 | $15 559 |
| **Lasso (`alpha=0.0005`)** | 0.1239 | 0.0868 | 0.9090 | $21 175 | $14 831 |
| **ElasticNet** | 0.1241 | 0.0867 | 0.9087 | $21 179 | $14 822 |
| Ridge (`alpha=300`, GridSearchCV) | 0.1335 | 0.0900 | 0.8942 | $22 130 | $15 430 |
| **Lasso (`alpha=0.005`, GridSearchCV)** — лучшая | 0.1244 | 0.0843 | 0.9082 | **$19 689** | **$14 218** |
| Stacking (бонус: Ridge + Lasso + GBR) | 0.1219 | 0.0831 | **0.9118** | $19 964 | $14 150 |

**Лучшая модель:** Lasso с `alpha=0.005` — лучший CV R² (0.9155), минимальная ошибка в деньгах ($19 689) и более сильная регуляризация (оставляет 68 значимых признаков из 214). Цель работы R² ≥ 0.90 выполнена у Lasso и ElasticNet.
**Время обучения:** LR — 0.02 сек, Ridge — 0.01 сек, Lasso — 0.27 сек, ElasticNet — 0.20 сек, Stacking — 22.9 сек.
**Кросс-валидация (5 фолдов, R²):** LR 0.8976 ± 0.0199, Ridge 0.9003 ± 0.0190, Lasso 0.9082 ± 0.0163, ElasticNet 0.9081 ± 0.0164.

Полные метрики в машинночитаемом виде — [`models/metrics.json`](models/metrics.json).

## 🚀 Быстрый старт: загрузка модели из репозитория

```python
import json
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/MatVanga152/ml-course-lyupp/main/module-2-house-prices"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = json.load(BytesIO(requests.get(f"{BASE_URL}/models/feature_cols.json").content))
defaults = json.load(BytesIO(requests.get(f"{BASE_URL}/models/feature_defaults.json").content))

print(len(feature_cols), "признаков загружено")   # 214
```

Порядок признаков в `feature_cols.json` обязателен, а `feature_defaults.json` содержит медианы
для заполнения незаданных характеристик дома (без них предсказание для неполного профиля смещается).

## 📁 Структура

```
module-2-house-prices/
├── README.md                 ← этот файл
├── notebook.ipynb            ← полный отчёт (14 разделов)
├── requirements.txt
├── data/
│   ├── train.csv             ← 1460 строк, 81 столбец
│   ├── test.csv              ← 1459 строк, 80 столбцов
│   ├── house_prices_info.md  ← статистика датасета и пропусков
│   └── data_description.txt  ← расшифровка 79 признаков (из Kaggle)
├── models/
│   ├── lr_model.pkl          ← Linear Regression
│   ├── ridge_model.pkl       ← Ridge (alpha=1.0)
│   ├── lasso_model.pkl       ← Lasso (alpha=0.0005)
│   ├── enet_model.pkl        ← ElasticNet
│   ├── best_model.pkl        ← лучшая модель: Lasso (alpha=0.005)
│   ├── scaler.pkl            ← StandardScaler
│   ├── feature_cols.json     ← 214 признаков в правильном порядке
│   ├── feature_defaults.json ← медианы признаков
│   └── metrics.json          ← метрики всех моделей
└── examples/
    ├── eda_plots.png              ← сводка EDA (6 графиков)
    ├── eda_missing.png            ← пропуски
    ├── ridge_coefficients.png     ← ТОП-20 коэффициентов
    ├── predictions_scatter.png    ← реальные vs предсказанные
    └── residuals.png              ← анализ остатков
```

## 🔧 Как воспроизвести

```bash
cd module-2-house-prices
pip install -r requirements.txt
jupyter notebook notebook.ipynb     # затем: Kernel → Restart & Run All
```

Все пути относительные (`data/train.csv`, `models/...`), запускать нужно из папки модуля.

## 🧠 Ключевые выводы

- **Целевая переменная сильно скошена:** skew 1.88, после `log1p` — 0.12. Без логарифмирования Lasso даёт R² 0.8895 и RMSE $24 708, с ним — 0.9090 и $21 175.
- **19 столбцов с пропусками разделены на три типа:** смысловые (→ `"None"`), числовые спутники отсутствующих объектов (→ `0`), настоящие (→ медиана по району или общая медиана train). В test пропусков в 33 столбцах, поэтому обработка выполняется на объединённой таблице train + test.
- **Удалено 2 выброса** по доменному правилу (`GrLivArea > 4000` и `SalePrice < 300 000`): Id 524 и Id 1299. Правило IQR как решающее не использовалось — оно задевает нормальные дорогие дома.
- **Feature Engineering:** `TotalSF`, `TotalBath`, `TotalPorch`, `HouseAge`, `RemodAge`, `HasPool`, `HasGarage`, `Has2ndFloor`, `HasFireplace`, `OverallQual_TotalSF`. Лучший новый признак — `OverallQual_TotalSF` (корреляция 0.883 с лог-ценой).
- **Экономический смысл коэффициентов:** +1 балл `OverallQual` → +3.0% к цене, +1 место в гараже → +1.8%, +100 кв. футов жилой площади → +0.9%, +1 год возраста → −0.11%.
- **Мультиколлинеарность реальна** (`GarageCars` ↔ `GarageArea` 0.88), поэтому Ridge стабилизирует веса, а Lasso оставляет один признак из пары и обнуляет 45 из 214.

## ⚠️ Особенности реализации

- **Стандартизованные коэффициенты плохо читаются для dummy-переменных.** Редкие категории имеют крошечный разброс, поэтому их коэффициенты после `StandardScaler` раздуваются (`MSZoning_RL` = 0.1383). В §8 коэффициенты дополнительно пересчитаны в исходные единицы — только так интерпретация становится корректной.
- **Дополнительный артефакт `feature_defaults.json`.** Методичка требует заполнять отсутствующие признаки нулями, но ноль для `LotArea` или `TotalSF` — это несуществующий дом. Поэтому медианы train сохранены отдельным файлом, а `predict_price` использует их; для dummy-столбцов медиана и так равна 0.
- **`GridSearchCV` для Ridge упирается в верхнюю границу сетки** (`alpha=300`): более сильная регуляризация продолжала бы улучшать CV. Расширение сетки вынесено в идеи улучшения.

## 📚 Источники

См. раздел 13 в `notebook.ipynb`: Géron (2022), McKinney (2022), Kaggle House Prices, документация scikit-learn / pandas, James et al. (2021), Tibshirani (1996), Zou & Hastie (2005).
