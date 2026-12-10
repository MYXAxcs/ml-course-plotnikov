# ML Course — портфолио проектов

**Студент:** Плотников Никита Васильевич  
**Группа:** АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027

> Репозиторий-журнал: каждый модуль — отдельная папка с ноутбуком,
> данными, обученными моделями и краткими выводами.

## Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | Готово | [Открыть](./module-2-house-prices/) |
| 3 | `module-3-churn` | Ансамблевые методы | Готово | [Открыть](./module-3-churn/) |

## Сводная таблица результатов

| Модуль | Лучшая модель | Основная метрика | Дата сдачи |
|--------|---------------|------------------|------------|
| 1 | Logistic Regression | ROC-AUC = **0.8487** | 2026-12-08 |
| 2 | ElasticNet | R² (log) = **0.9188**, RMSE = $18,135 | 2026-12-09 |
| 3 | LightGBM (Optuna) | ROC-AUC = **0.8481**, F1 = 0.6367 | 2026-12-10 |

## Что лежит внутри модулей

```
module-1-titanic/
├── notebook.ipynb        # отчёт из 14 разделов + выполненные ячейки
├── README.md             # краткое описание и метрики
├── requirements.txt      # зависимости Python
├── data/                 # train.csv, test.csv, описание датасета
├── models/               # модели, scaler, энкодеры, JSON-метаданные
└── examples/             # графики EDA, ROC, матрицы ошибок

module-2-house-prices/
├── notebook.ipynb        # отчёт из 14 разделов + выполненные ячейки
├── README.md             # краткое описание и метрики
├── requirements.txt      # зависимости Python
├── data/                 # train.csv, test.csv, описание, submission
├── models/               # 7 моделей, scaler, JSON-метаданные
└── examples/             # EDA, остатки, коэффициенты, сравнение моделей

module-3-churn/
├── notebook.ipynb        # отчёт из 14 разделов + Optuna и SHAP
├── README.md             # краткое описание и метрики
├── requirements.txt      # зависимости Python
├── data/                 # telco_churn.csv и описание
├── models/               # 5 моделей, кодировщики, метрики, Optuna trials
└── examples/             # EDA, ROC, Optuna, SHAP
```

## Воспроизведение

```bash
git clone https://github.com/MYXAxcs/ml-course-plotnikov.git
cd ml-course-plotnikov/module-3-churn
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Ноутбук использует только относительные пути и рассчитан на запуск
из папки `module-3-churn/`. Для других модулей достаточно заменить
путь на `module-1-titanic/` или `module-2-house-prices/`.

## Быстрые ссылки

- [Ноутбук модуля 1](./module-1-titanic/notebook.ipynb)
- [Метрики модуля 1](./module-1-titanic/models/metrics.json)
- [Ноутбук модуля 2](./module-2-house-prices/notebook.ipynb)
- [Метрики модуля 2](./module-2-house-prices/models/metrics.json)
- [Ноутбук модуля 3](./module-3-churn/notebook.ipynb)
- [Метрики модуля 3](./module-3-churn/models/metrics.json)
- [Описание Customer Churn](./module-3-churn/data/churn_info.md)
