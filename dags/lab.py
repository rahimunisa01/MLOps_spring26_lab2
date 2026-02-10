import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import MiniBatchKMeans
from kneed import KneeLocator
import pickle
import os
import base64


def load_data():
    """
    Loads training data from CSV and returns it as
    base64-encoded pickled data for Airflow XCom.
    """
    data_path = os.path.join(
        os.path.dirname(__file__),
        "data",
        "file.csv"
    )

    df = pd.read_csv(data_path)

    print("=== LOAD DATA ===")
    print("Data shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head())

    serialized = pickle.dumps(df)
    return base64.b64encode(serialized).decode("utf-8")


def data_preprocessing(data_b64: str):
    """
    Decodes input data, performs preprocessing and scaling,
    and returns processed data as base64-encoded pickled array.
    """
    data_bytes = base64.b64decode(data_b64)
    df = pickle.loads(data_bytes)

    df = df.dropna()

    clustering_data = df[["BALANCE", "PURCHASES", "CREDIT_LIMIT"]]

    print("=== DATA PREPROCESSING ===")
    print("Selected features:")
    print(clustering_data.head())

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(clustering_data)

    print("Scaled data (first 5 rows):")
    print(scaled_data[:5])

    serialized = pickle.dumps(scaled_data)
    return base64.b64encode(serialized).decode("utf-8")


def build_save_model(data_b64: str, filename: str):
    """
    Trains MiniBatchKMeans models for multiple values of k,
    saves the final model, and returns SSE values.
    """
    data_bytes = base64.b64decode(data_b64)
    X = pickle.loads(data_bytes)

    print("=== MODEL TRAINING ===")
    print("Training data shape:", X.shape)

    sse = []

    for k in range(1, 15):
        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=42,
            batch_size=100
        )
        model.fit(X)
        sse.append(model.inertia_)
        print(f"k = {k}, SSE = {model.inertia_}")

    print("All SSE values:", sse)

    model_dir = os.path.join(os.path.dirname(__file__), "model")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, filename)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print("Model saved at:", model_path)

    return sse


def load_model_elbow(filename: str, sse: list):
    """
    Loads the trained model, applies the elbow method,
    and predicts the cluster for a test sample.
    """
    model_path = os.path.join(
        os.path.dirname(__file__),
        "model",
        filename
    )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print("=== MODEL EVALUATION ===")
    print("SSE values used for elbow:", sse)

    kl = KneeLocator(
        range(1, 15),
        sse,
        curve="convex",
        direction="decreasing"
    )

    print("Optimal number of clusters (elbow):", kl.elbow)

    test_data_path = os.path.join(
        os.path.dirname(__file__),
        "data",
        "test.csv"
    )

    test_df = pd.read_csv(test_data_path)

    print("=== PREDICTION ===")
    print("Test data:")
    print(test_df)

    prediction = model.predict(test_df)[0]
    print("Predicted cluster for test sample:", prediction)

    return int(prediction)



