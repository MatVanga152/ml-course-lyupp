# Датасет House Prices — описание

**Источник:** Kaggle, соревнование «House Prices — Advanced Regression Techniques» — https://www.kaggle.com/c/house-prices-advanced-regression-techniques

| Показатель | train.csv | test.csv |
|---|---|---|
| Строк | 1460 | 1459 |
| Столбцов | 81 | 80 |
| Числовых столбцов | 38 | 37 |
| Категориальных столбцов | 43 | 43 |

**Целевая переменная `SalePrice`:**
- среднее $180,921, медиана $163,000;
- минимум $34,900, максимум $755,000;
- асимметрия (skew) 1.88 — сильное правое смещение;
- эксцесс 6.54;
- после log1p асимметрия 0.12 — распределение почти симметрично.

**Пропуски в train.csv: 19 столбцов**
- `PoolQC`: 1453 (99.5%)
- `MiscFeature`: 1406 (96.3%)
- `Alley`: 1369 (93.8%)
- `Fence`: 1179 (80.8%)
- `MasVnrType`: 872 (59.7%)
- `FireplaceQu`: 690 (47.3%)
- `LotFrontage`: 259 (17.7%)
- `GarageType`: 81 (5.5%)
- `GarageYrBlt`: 81 (5.5%)
- `GarageFinish`: 81 (5.5%)
- `GarageQual`: 81 (5.5%)
- `GarageCond`: 81 (5.5%)
- `BsmtExposure`: 38 (2.6%)
- `BsmtFinType2`: 38 (2.6%)
- `BsmtQual`: 37 (2.5%)
- `BsmtCond`: 37 (2.5%)
- `BsmtFinType1`: 37 (2.5%)
- `MasVnrArea`: 8 (0.5%)
- `Electrical`: 1 (0.1%)

**Пропуски в test.csv: 33 столбцов**

Полный список столбцов и их смысл — в файле `data/data_description.txt` (из Kaggle).