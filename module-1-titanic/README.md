# Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Плотников Никита Васильевич, АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Дата обучения:** 2026-12-08  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

## Задача

По паспортным данным пассажира предсказать бинарный исход:
`1` — выжил, `0` — погиб. Классы несбалансированы (61.6% / 38.4%),
поэтому основная метрика — **ROC-AUC**, а F1/Recall/Precision
используются как рабочий контекст.

## Результаты на отложенной выборке

Выборка: 20% train, `random_state=42`, стратификация по `Survived`
(712 строк обучения / 179 строк проверки).

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (5-fold) |
|--------|---------:|----------:|-------:|---:|--------:|--------------------:|
| **Logistic Regression** | **0.8101** | 0.7869 | 0.6957 | 0.7385 | **0.8487** | 0.8570 ± 0.0221 |
| Decision Tree | 0.8045 | 0.8269 | 0.6232 | 0.7107 | 0.8285 | 0.8492 ± 0.0202 |
| Random Forest | 0.8045 | 0.8400 | 0.6087 | 0.7059 | 0.8486 | 0.8802 ± 0.0229 |
| Gradient Boosting | 0.8212 | 0.8246 | 0.6812 | **0.7460** | 0.8350 | **0.8852 ± 0.0245** |

> Точные значения и параметры — в [`models/metrics.json`](./models/metrics.json).
> Logistic Regression выбрана как финальная модель: лучший ROC-AUC на
> holdout при минимальной сложности и хорошей интерпретируемости.
> Gradient Boosting — лучший по CV и F1, но на маленьком тесте его
> преимущество не подтверждается.

### Рабочий порог

Порог классификации по умолчанию — `0.5`. Дополнительно по
out-of-fold предсказаниям подбирается порог, максимизирующий F1:
**0.395**. В этом режиме Logistic Regression даёт Recall **0.783**,
F1 **0.755**, Accuracy **0.805** — лучше, если цена пропуска
выжившего выше цены ложной тревоги. Порог сохраняется в
[`models/metrics.json`](./models/metrics.json).

## Что смотреть в ноутбуке

1. EDA: пропуски, распределения, корреляции, выживаемость по полу,
   классу, порту и размеру семьи.
2. Feature Engineering: `Family_Size`, `Is_Alone`, `Age_Group`.
3. Кодирование: `Sex` → порядковый код (`male=0`, `female=1`),
   `Embarked` → One-Hot (`Q`, `S`, `C` — базовая категория).
4. Обучение 4 моделей, 5-fold CV, матрицы ошибок, ROC- и PR-кривые,
   анализ порога.
5. Интерпретация коэффициентов LR и важности признаков деревьев.
6. Функция `predict_passenger()` и 6 демонстрационных профилей.
7. Загрузка артефактов по raw-ссылке GitHub и проверка совпадения
   предсказаний.

## Артефакты

```
module-1-titanic/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── titanic_info.md
│   └── submission.csv          # прогноз для 418 пассажиров test.csv
├── models/
│   ├── lr_model.pkl
│   ├── dt_model.pkl
│   ├── rf_model.pkl
│   ├── gb_model.pkl
│   ├── scaler.pkl
│   ├── le_sex.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── metrics.json
│   └── run_info.json
└── examples/
    ├── pipeline.png
    ├── missing_values.png
    ├── eda_plots.png
    ├── feature_effects.png
    ├── model_comparison.png
    ├── roc_curves.png
    ├── precision_recall.png
    ├── threshold_analysis.png
    ├── confusion_matrices.png
    └── feature_importance.png
```

## Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = (
    "https://raw.githubusercontent.com/MYXAxcs/"
    "ml-course-plotnikov/main/module-1-titanic"
)

lr = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
encoder = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()

print("Признаки:", features)
print("Порог:", json.loads(requests.get(f"{BASE_URL}/models/metrics.json").text)["working_threshold"])
```

Пайплайн предобработки и функция `predict_passenger()` — в
`notebook.ipynb`, разделы 5 и 9.

## Воспроизведение

```bash
cd module-1-titanic
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Все пути относительные: ноутбук нужно запускать из папки модуля.

## Ограничения

- Тестовая выборка — только 179 строк, поэтому разница в 0.001 ROC-AUC
  между LR и Random Forest статистически незначима.
- `Age` и `Cabin` содержат много пропусков; импутация медианой —
  компромисс, а не восстановление истинных значений.
- Признаки `Sex`, `Pclass` и `Fare` связаны с историческим контекстом
  эвакуации; выводы нельзя переносить на современные системы без
  дополнительной проверки на смещения.
