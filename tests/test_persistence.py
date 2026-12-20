import pickle
import tempfile
import os
from tests.test_pipeline import build_small_pipeline
from tests.test_data import prepare_small_data

def test_pickle_roundtrip():
    df = prepare_small_data()
    X = df.drop(columns=["listing_id", "snapshot_date", "price"])
    y = df["price"]

    pipeline = build_small_pipeline()
    pipeline.fit(X, y)
    preds_before = pipeline.predict(X)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.pkl")
        with open(path, "wb") as f:
            pickle.dump(pipeline, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

    preds_after = loaded.predict(X)
    assert (preds_before == preds_after).all()