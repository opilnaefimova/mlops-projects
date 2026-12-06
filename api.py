import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Airbnb price prediction api")

MODEL_PATH = "/app/models/model.pkl"

# Загружаю модель
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Модель загружена")
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    model = None

# Входные данные
class HouseFeatures(BaseModel):
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    latitude: float
    longitude: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@app.get("/")
def read_root():
    return {"message": "api работает. Отправьте POST на /predict"}

@app.post("/predict")
def predict_price(features: HouseFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")

    input_data = pd.DataFrame([features.dict()])

    try:
        prediction = model.predict(input_data)[0]
        return {"predicted_price": round(float(prediction), 2)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))