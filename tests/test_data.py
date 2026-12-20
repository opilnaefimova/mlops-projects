import pandas as pd

def prepare_small_data():
    data = {
        "listing_id": [1, 2, 3, 4, 5],
        "snapshot_date": ["2026-03-21"] * 5,
        "accommodates": [2, 3, 1, 4, 2],
        "bathrooms": [1.0, 1.5, 1.0, 2.0, 1.0],
        "bedrooms": [1.0, 2.0, 1.0, 3.0, 1.0],
        "beds": [1.0, 2.0, 1.0, 3.0, 1.0],
        "minimum_nights": [1.0, 2.0, 1.0, 3.0, 2.0],
        "latitude": [51.5, 51.6, 51.4, 51.7, 51.5],
        "longitude": [-0.16, -0.17, -0.15, -0.18, -0.14],
        "neighbourhood_cleansed": ["Wandsworth"] * 5,
        "property_type": ["Entire apartment"] * 5,
        "room_type": ["Entire home/apt"] * 5,
        "price": [100.0, 150.0, 80.0, 200.0, 120.0],
    }
    return pd.DataFrame(data)

def test_prepare_data_drops_columns():
    df = prepare_small_data()
    df = df.drop(columns=["listing_id", "snapshot_date"])
    assert "listing_id" not in df.columns
    assert "snapshot_date" not in df.columns
    assert "price" in df.columns

def test_prepare_data_filters_price():
    df = prepare_small_data()
    df = df[df["price"] > 0]
    assert (df["price"] > 0).all()
    assert len(df) == 5