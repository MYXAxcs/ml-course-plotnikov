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
| 2 | `module-2-house-prices` | Предобработка + регрессия | Ожидается | — |
| 3 | `module-3-churn` | Ансамблевые методы | Ожидается | — |

## Сводная таблица результатов

| Модуль | Лучшая модель | Основная метрика | Дата сдачи |
|--------|---------------|------------------|------------|
| 1 | Logistic Regression | ROC-AUC = **0.8487** | 2026-12-08 |
| 2 | — | — | — |
| 3 | — | — | — |

## Что лежит внутри модуля

```
module-1-titanic/
├── notebook.ipynb        # отчёт из 14 разделов + выполненные ячейки
├── README.md             # краткое описание и метрики
├── requirements.txt      # зависимости Python
├── data/                 # train.csv, test.csv, описание датасета
├── models/               # модели, scaler, энкодеры, JSON-метаданные
└── examples/             # графики EDA, ROC, матрицы ошибок
```

## Воспроизведение

```bash
git clone https://github.com/MYXAxcs/ml-course-plotnikov.git
cd ml-course-plotnikov/module-1-titanic
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Ноутбук использует только относительные пути и рассчитан на запуск
из папки `module-1-titanic/`.

## Быстрые ссылки

- [Ноутбук модуля 1](./module-1-titanic/notebook.ipynb)
- [Метрики модуля 1](./module-1-titanic/models/metrics.json)
- [Список признаков](./module-1-titanic/models/feature_cols.json)
- [Описание датасета](./module-1-titanic/data/titanic_info.md)
