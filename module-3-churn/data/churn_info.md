# Telco Customer Churn — паспорт датасета

## Источник

- **Датасет:** Telco Customer Churn
- **Автор:** IBM / Kaggle (blastchar)
- **Ссылка:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Файл в репозитории:** `data/telco_churn.csv`
- **Предметная область:** телекоммуникации, прогнозирование оттока

## Размер и структура

| Параметр | Значение |
|----------|---------:|
| Всего записей | 7043 |
| Столбцов | 21 |
| Признаков | 19 |
| Числовых признаков | 3 |
| Категориальных признаков | 16 |
| Целевая переменная | `Churn` |

В таблице есть `customerID` — уникальный идентификатор клиента. Он не
используется в модели, потому что не несёт обобщающей информации.

## Распределение классов

| Класс | Значение | Количество | Доля |
|-------|----------|-----------:|-----:|
| 0 | No — остался | 5174 | 73.5% |
| 1 | Yes — ушёл | 1869 | 26.5% |

Дисбаланс умеренный. Модель «всегда No» даёт accuracy 0.735, поэтому
accuracy не является основной метрикой. В работе используются
ROC-AUC, F1, Precision и Recall.

## Группы признаков

**Демографические:**
`gender`, `SeniorCitizen`, `Partner`, `Dependents`.

**Услуги:**
`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`,
`OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
`StreamingMovies`.

**Аккаунт и платежи:**
`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`,
`MonthlyCharges`, `TotalCharges`.

## Ключевые столбцы

| Столбец | Тип | Описание | Пропуски |
|---------|-----|----------|---------:|
| `customerID` | object | Уникальный ID клиента | 0 |
| `gender` | object | Пол | 0 |
| `SeniorCitizen` | int (0/1) | Пенсионер | 0 |
| `tenure` | int | Месяцев с компанией | 0 |
| `MonthlyCharges` | float | Ежемесячная плата | 0 |
| `TotalCharges` | object | Общая сумма начислений | 11 |
| `Contract` | object | Тип контракта | 0 |
| `InternetService` | object | Тип интернета | 0 |
| `PaymentMethod` | object | Способ оплаты | 0 |
| `Churn` | object | Целевая: Yes / No | 0 |

## Пропуски

`TotalCharges` приходит строкой, 11 значений — пустые строки. Все 11
строк соответствуют клиентам с `tenure=0`, то есть новым клиентам без
накопленных начислений. В ноутбуке `TotalCharges` приводится к
`float`, пропуски заполняются медианой train — так требует задание.
На 7043 строках влияние 11 наблюдений пренебрежимо.

## Потенциальные проблемы

- Дисбаланс классов 73.5% / 26.5%.
- `TotalCharges` — строка с пробелами вместо `NaN`.
- Мультиколлинеарность: `tenure`, `TotalCharges` и `MonthlyCharges`
  связаны между собой.
- Категориальные признаки имеют разную природу: бинарные (`gender`,
  `Partner`) и многоклассовые (`Contract`, `InternetService`).
- Отток сильно зависит от срока жизни клиента: первые месяцы — зона
  максимального риска.

## Ссылки

- [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
- [Scikit-learn: ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)
