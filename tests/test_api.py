from fastapi.testclient import TestClient
from tests.test_pipeline import build_small_pipeline
from tests.test_data import prepare_small_data

def test_predict_endpoint():
    df = prepare_small_data()
    X = df.drop(columns=["listing_id", "snapshot_date", "price"])
    y = df["price"]
    pipeline = build_small_pipeline()
    pipeline.fit(X, y)

    import api
    api.model = pipeline

    client = TestClient(api.app)
    payload = {
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 1.0,
        "latitude": 51.434,
        "longitude": -0.161,
        "neighbourhood_cleansed": "Wandsworth",
        "property_type": "Entire serviced apartment",
        "room_type": "Entire home/apt"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)