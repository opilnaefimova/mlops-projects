import os
import io
import pickle
import boto3
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def main():
    
    # Загрузка переменных окружения
    load_dotenv()

    # Чтение данных из S3
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="ru-central1",
    )
    
    obj = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    df = pd.read_csv(io.BytesIO(obj["Body"].read()))

    # Подготовка данных
    df = df.drop(columns=['listing_id', 'snapshot_date'])
    lower_bound = df['price'].quantile(0.01)
    upper_bound = df['price'].quantile(0.99)
    df_clean = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)].copy()

    X = df_clean.drop(columns=['price'])
    y = df_clean['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Создание Pipeline
    numeric_features = ['accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights', 'latitude', 'longitude']
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    # Обучение
    pipeline.fit(X_train, y_train)

    # Оценка
    y_pred = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")

    model_dir = "/app/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "model.pkl")
    
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"Модель сохранена в {model_path}")
    print("Скрипт обцчения завершен")

if __name__ == "__main__":
    main()