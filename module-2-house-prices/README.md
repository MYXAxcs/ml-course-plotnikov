# Module 2 — House Prices: предобработка и регрессия

**Автор:** Плотников Никита Васильевич, АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Дата обучения:** 2026-12-09  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

## Задача

Регрессия: предсказать цену продажи дома `SalePrice` по 79
характеристикам (Ames, Iowa). Целевая переменная логарифмируется
(`log1p`) из-за скошенности (skew 1.883). Сравниваются Linear
Regression, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting
и Stacking.

## Результаты на отложенной выборке

Выборка: 20% train, `random_state=42`; после удаления двух выбросов —
1166 строк обучения и 292 строки проверки.

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE ($) | MAE ($) | R² ($) | CV RMSE |
|--------|-----------:|----------:|---------:|---------:|--------:|-------:|--------:|
| Stacking | **0.1164** | **0.0753** | **0.9196** | 18 328 | 12 824 | 0.9392 | **0.1098** |
| **ElasticNet** | 0.1170 | 0.0757 | 0.9188 | **18 135** | 12 839 | **0.9405** | 0.1109 |
| Lasso | 0.1171 | 0.0758 | 0.9186 | 18 175 | 12 852 | 0.9402 | 0.1107 |
| Gradient Boosting | 0.1196 | 0.0820 | 0.9152 | 19 439 | 14 166 | 0.9316 | 0.1164 |
| Ridge | 0.1261 | 0.0817 | 0.9057 | 20 608 | 14 056 | 0.9231 | 0.1134 |
| Linear Regression | 0.1263 | 0.0837 | 0.9053 | 20 529 | 14 056 | 0.9237 | 0.1268 |
| Random Forest | 0.1370 | 0.0894 | 0.8887 | 21 494 | 14 988 | 0.9164 | 0.1293 |

> Точные значения, гиперпараметры и время обучения — в
> [`models/metrics.json`](./models/metrics.json).

**Выбранная модель: ElasticNet.** Формально лучший RMSE(log) у
Stacking (0.1164), но разница с ElasticNet (0.1170) минимальна.
ElasticNet лучше по RMSE($) и MAE($), проще, интерпретируемее и
обнулила 179 из 259 признаков. Stacking сохранён как бонусная модель
сравнения.

## Что смотреть в ноутбуке

1. EDA: пропуски, распределение `SalePrice`, корреляции, районы,
   площадь, качество и выбросы.
2. Импутация: семантический `None`, ноль, медиана по `Neighborhood`,
   мода.
3. Feature Engineering: `TotalSF`, `TotalBath`, `HouseAge`,
   `RemodAge`, `OverallQual_TotalSF`, статистики района.
4. Кодирование: порядковые шкалы и One-Hot для номинальных признаков.
5. Обучение 7 моделей, 5-fold CV и подбор `alpha`/`l1_ratio`.
6. Оценка в логарифме и долларах, график предсказаний и анализ
   остатков по ценовым сегментам.
7. Интерпретация ElasticNet, отбор признаков Lasso/ElasticNet,
   важность признаков деревьев.
8. `predict_price()` на 6 профилях и загрузка артефактов из GitHub.

## Артефакты

```
module-2-house-prices/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── house_prices_info.md
│   └── submission.csv
├── models/
│   ├── best_model.pkl          # ElasticNet
│   ├── lr_model.pkl
│   ├── ridge_model.pkl
│   ├── lasso_model.pkl
│   ├── enet_model.pkl
│   ├── rf_model.pkl
│   ├── gb_model.pkl
│   ├── stacking_model.pkl
│   ├── scaler.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── metrics.json
│   └── run_info.json
└── examples/
    ├── pipeline.png
    ├── missing_values.png
    ├── target_distribution.png
    ├── correlation_heatmap.png
    ├── eda_plots.png
    ├── outliers.png
    ├── model_comparison.png
    ├── predictions_scatter.png
    ├── residuals.png
    ├── coefficients.png
    ├── feature_selection.png
    └── tree_importance.png
```

## Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = (
    "https://raw.githubusercontent.com/MYXAxcs/"
    "ml-course-plotnikov/main/module-2-house-prices"
)

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()
metrics = requests.get(f"{BASE_URL}/models/metrics.json").json()

print("Модель:", metrics["selected_model"])
print("R2(log):", round(metrics["elasticnet"]["r2_log"], 4))
print("Признаков:", len(features))
```

Пайплайн предобработки и функция `predict_price()` — в
`notebook.ipynb`, разделы 5 и 9.

## Воспроизведение

```bash
cd module-2-house-prices
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Все пути относительные: ноутбук нужно запускать из папки модуля.

## Ограничения

- Тестовая выборка — 292 строки; разница между Stacking и ElasticNet
  находится в пределах статистического шума.
- Ошибки на домах дороже 300 тыс. долларов заметно выше: в этом
  сегменте мало наблюдений и высокая вариативность.
- `LotFrontage` заполняется медианой по району, а не восстанавливается
  точно; это осознанный компромисс.
- Коэффициенты ElasticNet показывают ассоциации, а не причинные
  эффекты. Район, площадь и качество коррелированы.
- Для Kaggle-submission прогнозы ограничены историческим максимумом
  train (755 тыс. долларов), чтобы не экстраполировать за пределы
  обучающего диапазона.
