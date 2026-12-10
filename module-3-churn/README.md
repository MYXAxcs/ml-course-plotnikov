# Module 3 — Customer Churn: ансамблевые методы

**Автор:** Плотников Никита Васильевич, АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Дата обучения:** 2026-12-10  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

## Задача

Бинарная классификация: предсказать, уйдёт ли клиент телеком-оператора
(`Churn = Yes`). Датасет Telco Customer Churn содержит 7043 клиента,
19 признаков и умеренный дисбаланс 73.5% / 26.5%.

Сравниваются четыре ансамбля — Random Forest, XGBoost, LightGBM и
CatBoost. LightGBM оптимизируется через Optuna, объясняется через SHAP
и сохраняется для инференса.

## Результаты на отложенной выборке

Выборка: 80/20, `stratify=Churn`, `random_state=42`; 5634 строки
обучения и 1409 строк проверки.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|--------|---------:|----------:|-------:|---:|--------:|-----------:|
| Logistic Regression (baseline) | 0.7395 | 0.5059 | 0.8075 | 0.6220 | **0.8488** | 0.8498 |
| **LightGBM (Optuna) @0.59** | 0.7764 | 0.5598 | 0.7380 | 0.6367 | 0.8481 | 0.8490 |
| CatBoost | 0.7672 | 0.5431 | 0.7754 | 0.6388 | 0.8437 | 0.8390 |
| XGBoost | 0.7729 | 0.5547 | 0.7326 | 0.6313 | 0.8422 | 0.8411 |
| Random Forest | 0.7743 | 0.5562 | 0.7406 | 0.6353 | 0.8417 | 0.8415 |
| LightGBM baseline | 0.7523 | 0.5225 | 0.7754 | 0.6243 | 0.8400 | 0.8380 |

> Точные значения, параметры и время обучения — в
> [`models/metrics.json`](./models/metrics.json).

**Выбранная модель: LightGBM (Optuna).** Формально лучший ROC-AUC у
Logistic Regression (0.8488), но разница с tuned LightGBM (0.8481)
составляет 0.0008 и находится в пределах шума. Tuned LightGBM даёт лучший
ROC-AUC среди ансамблей (0.8481) и более высокий Precision при рабочем
пороге; CatBoost имеет чуть больший F1/Recall, но ниже AUC. LightGBM
также быстрее CatBoost и лучше подходит для объяснимого внедрения
через SHAP.

**Рабочий порог 0.59** выбран по out-of-fold предсказаниям: он
повышает F1, Precision и Accuracy ценой части Recall. При пороге 0.5
tuned LightGBM даёт Recall 0.8102, Precision 0.5197 и F1 0.6332.

## Что смотреть в ноутбуке

1. EDA: баланс классов, пропуски, tenure, платежи, контракт, интернет,
   поддержка и способ оплаты.
2. Feature Engineering: `TenureYears`, `AvgMonthlyCharge`,
   `IsNewClient`, `ServiceCount`, `ChargeRatio`, `ServicesPerTenure`.
3. Кодирование: `LabelEncoder` для бинарных полей, One-Hot для
   многоклассовых.
4. Обучение 4 ансамблей, 5-fold CV и сравнение с логистическим
   baseline.
5. Optuna: 50 trials, TPE, история и важность гиперпараметров.
6. Подбор рабочего порога по OOF-предсказаниям.
7. SHAP: summary, bar, waterfall и dependence.
8. Загрузка артефактов из GitHub и проверка совпадения прогнозов.

## Артефакты

```
module-3-churn/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── data/
│   ├── telco_churn.csv
│   └── churn_info.md
├── models/
│   ├── best_model.pkl          # LightGBM (Optuna)
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│   ├── lgbm_model.pkl
│   ├── cat_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── metrics.json
│   ├── optuna_trials.csv
│   └── run_info.json
└── examples/
    ├── pipeline.png
    ├── target_balance.png
    ├── missing_values.png
    ├── eda_plots.png
    ├── feature_importance.png
    ├── roc_curves.png
    ├── confusion_matrices.png
    ├── optuna_history.png
    ├── optuna_importance.png
    ├── threshold_analysis.png
    ├── shap_summary.png
    ├── shap_bar.png
    ├── shap_waterfall.png
    └── shap_dependence.png
```

## Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = (
    "https://raw.githubusercontent.com/MYXAxcs/"
    "ml-course-plotnikov/main/module-3-churn"
)

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()
metrics = requests.get(f"{BASE_URL}/models/metrics.json").json()

print("Модель:", metrics["selected_model"])
print("ROC-AUC:", round(metrics["lightgbm_optuna"]["roc_auc"], 4))
print("Рабочий порог:", metrics["operational_lightgbm_optuna"]["threshold"])
print("Признаков:", len(features))
```

Функция `predict_churn()` и полный пайплайн — в `notebook.ipynb`,
разделы 5 и 12.

## Воспроизведение

```bash
cd module-3-churn
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Все пути относительные: ноутбук нужно запускать из папки модуля.

## Ограничения

- Test содержит 1409 строк; разница 0.001–0.005 ROC-AUC между
  моделями статистически незначима.
- Логистическая регрессия — сильный линейный baseline; ансамбли не
  дают большого прироста ROC-AUC, но CatBoost и tuned LightGBM
  выигрывают по F1.
- `TotalCharges` содержит 11 пропусков; все относятся к `tenure=0`.
  Заполнение медианой — формальный компромисс.
- SHAP-важность производных признаков (`ChargeRatio`,
  `MonthlyChargePerService`) требует бизнес-расшифровки; за ними
  стоят цена, срок и число услуг.
- Порог 0.59 выбран по OOF и может измениться при другом составе
  кампании удержания или стоимости ошибок.
