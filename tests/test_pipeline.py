from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from tests.test_data import prepare_small_data

def build_small_pipeline():
    numeric_features = ['accommodates', 'bathrooms', 'bedrooms', 'beds',
                        'minimum_nights', 'latitude', 'longitude']
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=-1))
    ])

def test_pipeline_predictions_count():
    df = prepare_small_data()
    X = df.drop(columns=["listing_id", "snapshot_date", "price"])
    y = df["price"]
    pipeline = build_small_pipeline()
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert preds.shape == (len(X),)