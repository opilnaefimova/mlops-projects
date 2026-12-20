# ДЗ1. ML-пайплайн и Docker.Предсказание стоимости жилья

Этот репозиторий содержит выполнение первого домашнего задания по курсу MLOps
**Задача:** Регрессия (предсказание стоимости жилья за ночь price на основе характеристик объекта)
**Данные:** Датасет по краткосрочной аренде жилья в Лондоне, который хранится в S3-совместимом хранилище (Яндекс Облако)

## Структура репозитория
* Efimova_01_training.ipynb - ноутбук с EDA, предобработкой, обучением модели (случайный лес) и расчетом метрик
* Efimova_02_pipeline.ipynb - ноутбук с воспроизводимым sklearn.pipeline.Pipeline, включающим все этапы предобработки и модель, а также сохранение артефакта в model.pkl
* train.py - python-скрипт для обучения модели (используется внутри Docker-контейнера)
* api.py - FastAPI-приложение для получения предсказаний
* Dockerfile.train - dockerfile для сборки контейнера с обучением
* Dockerfile.api - dockerfile для сборки контейнера с API
* compose.yaml 
* requirements.txt - зависимости проекта

Файл с моделью я не добавляла

# ДЗ2
* 03_mlflow.ipynb - ноутбук с логированием экспериментов MLflow со сравнением запусков через mlflow.search_runs()
* tests/ - тесты pytest
* .github/workflows/tests.yml - GitHub Actions workflow для автоматического запуска pytest
* app.py - Streamlit-приложение для анализа предсказаний
* base_predictions.csv, new_predictions.csv - примеры CSV с предсказаниями для Streamlit

---

## S3
Для доступа к данным используется S3-совместимое хранилище (Яндекс Облако)
Перед запуском надо создать в корне проекта файл .env со следующими переменными:

AWS_ACCESS_KEY_ID=access_key
AWS_SECRET_ACCESS_KEY=secret_key
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/train.csv

Ключ можно найти в чате курса!!
