# 📉 Module 3 — Customer Churn: ансамблевые методы

**Автор:** Люпп М.В., группа АСОиУбз-23-1
**Дисциплина:** Машинное обучение и ИИ, модуль 3 «Ансамблевые методы»
**Дата обучения:** 2026-12-11
**Отчёт:** [`notebook.ipynb`](notebook.ipynb) — 14 разделов строго по структуре методички

## 📊 Результаты

Отложенная выборка — 1409 клиентов (20% от 7043, `stratify=y`, `random_state=42`).

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Время |
|---|---|---|---|---|---|---|
| Random Forest | 0.7601 | 0.5346 | 0.7433 | 0.6219 | 0.8388 | ≈ 1.6–2.1 сек |
| XGBoost | 0.7608 | 0.5371 | 0.7166 | 0.6140 | 0.8277 | ≈ 0.5–0.7 сек |
| LightGBM | 0.7594 | 0.5332 | 0.7513 | 0.6238 | 0.8377 | ≈ 0.2–0.3 сек |
| CatBoost | 0.7488 | 0.5187 | 0.7433 | 0.6110 | 0.8409 | ≈ 1.5–1.8 сек |
| **LightGBM (Optuna)** — лучшая | 0.7424 | 0.5094 | **0.7968** | 0.6215 | **0.8459** | 30 trials / ≈ 47 сек |
| Stacking (бонус) | 0.7580 | 0.5295 | 0.7914 | **0.6345** | 0.8412 | ≈ 18–19 сек |

**Лучшая модель:** LightGBM с гиперпараметрами Optuna — ROC-AUC **0.8459** (прирост +0.0082 к baseline 0.8377), Recall 0.7968. Сохранена как `models/best_model.pkl`.
**Optuna:** 30 испытаний, лучший CV ROC-AUC 0.8489; `max_depth=3`, `num_leaves=90`, `learning_rate=0.0205`, `reg_alpha=1.162`, `reg_lambda=0.263`.
**Дисбаланс:** 73.5 / 26.5 — компенсирован в каждой модели (`class_weight='balanced'`, `scale_pos_weight=3`, `auto_class_weights='Balanced'`), поэтому Recall высокий, а Precision низкий.

Полные метрики — [`models/metrics.json`](models/metrics.json).

## 🚀 Быстрый старт: загрузка модели из репозитория

```python
import json
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/MatVanga152/ml-course-lyupp/main/module-3-churn"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
feature_cols = json.load(BytesIO(requests.get(f"{BASE_URL}/models/feature_cols.json").content))
encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))

print(len(feature_cols), "признаков,", len(encoders), "кодировщиков")   # 23 и 15
```

Для нового «сырого» клиента нужны все три файла: модель, порядок признаков (`feature_cols.json`)
и кодировщики (`label_encoders.pkl`) — без них категориальные значения не закодировать.

## 📁 Структура

```
module-3-churn/
├── README.md               ← этот файл
├── notebook.ipynb          ← полный отчёт (14 разделов)
├── requirements.txt
├── data/
│   ├── telco_churn.csv     ← 7043 строки, 21 столбец
│   └── churn_info.md       ← описание датасета и распределения классов
├── models/
│   ├── rf_model.pkl        ← Random Forest (bagging)
│   ├── xgb_model.pkl       ← XGBoost
│   ├── lgbm_model.pkl      ← LightGBM (baseline)
│   ├── cat_model.pkl       ← CatBoost
│   ├── best_model.pkl      ← LightGBM + Optuna (лучшая)
│   ├── scaler.pkl          ← StandardScaler
│   ├── label_encoders.pkl  ← словарь из 15 кодировщиков
│   ├── feature_cols.json   ← 23 признака в правильном порядке
│   └── metrics.json        ← метрики всех моделей + параметры Optuna
└── examples/
    ├── eda_plots.png                 ← сводка EDA (6 графиков)
    ├── eda_missing.png               ← пропуски в TotalCharges
    ├── scheme_bagging_boosting.png   ← схема bagging vs boosting
    ├── confusion_matrix.png          ← матрица ошибок CatBoost
    ├── roc_curves.png                ← ROC-кривые четырёх моделей
    ├── feature_importance.png        ← важность признаков RF и LightGBM
    ├── shap_summary.png              ← SHAP summary plot
    ├── shap_bar.png                  ← SHAP bar plot
    ├── shap_waterfall.png            ← SHAP waterfall (клиент #1090)
    └── shap_dependence.png           ← SHAP dependence по Contract
```

## 🔧 Как воспроизвести

```bash
cd module-3-churn
pip install -r requirements.txt
jupyter notebook notebook.ipynb     # затем: Kernel → Restart & Run All
```

Все пути относительные (`data/telco_churn.csv`, `models/...`), запускать нужно из папки модуля.
Полный прогон ноутбука занимает около 2 минут (из них ~47 сек — Optuna, ~19 сек — Stacking).

## 🧠 Ключевые выводы

- **Тип контракта — главный рычаг удержания:** месячный контракт даёт 42.7% оттока, годовой — 11.3%, двухлетний — 2.8%. Разница между месячным и двухлетним — **в 15 раз**.
- **Первые 6 месяцев — зона риска:** у новых клиентов отток 52.9%, после полугода — 19.5%.
- **Оптоволокно — красный флаг:** 41.9% оттока против 19.0% у DSL и 7.4% у клиентов без интернета.
- **Техподдержка и онлайн-безопасность удваивают риск:** без поддержки уходят 41.6%, с ней — 15.2%; без обеих услуг — 29.8%, с обеими — 9.0%.
- **Электронный чек:** 45.3% оттока против 15.2–16.7% у автоматических платежей.
- **SHAP против feature importance:** по SHAP главный признак — `Contract` (средний |SHAP| 0.796), хотя importance ставил его лишь шестым. Причина: importance считает частоту разбиений, а SHAP — реальный сдвиг предсказания.

## ⚠️ Особенности реализации

- **LabelEncoder для категорий.** Методичка требует `LabelEncoder`, и он применён ко всем 15 категориальным столбцам. Это навязывает ложный порядок (`Contract`: 0 → 1 → 2) и лишает CatBoost его главного преимущества — нативной работы с категориями. В разделе 13 это отмечено как ограничение и первая идея улучшения.
- **`TotalCharges`.** 11 пропусков — это клиенты с `tenure = 0`; методичка предписывает заполнять медианой, но по смыслу там должен быть 0. Смягчено признаком `AvgMonthlyCharge` с защитой от деления на ноль.
- **Сжатие моделей.** Все `.pkl` сохранены с `compress=3`: Random Forest занимает 2.9 МБ вместо 12.1 МБ.
- **Stacking не сохранён в репозиторий.** Модель весит 26 МБ и нужна только для демонстрации бонуса (+5) — она полностью воспроизводится запуском раздела 7 ноутбука.
- **`allow_writing_files=False` у CatBoost**, чтобы библиотека не создавала папку `catboost_info` в репозитории.

## 📚 Источники

См. раздел 14 в `notebook.ipynb`: Breiman (2001), Chen & Guestrin (2016), Ke et al. (2017), Prokhorenkova et al. (2018), Lundberg & Lee (2017), Akiba et al. (2019), Kaggle Telco Customer Churn, документация scikit-learn.
