import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import MiniBatchKMeans
from kneed import KneeLocator
import pickle
import os
import base64

def load_data():
    """
    Loads data from a CSV file, serializes it, and returns the serialized data.
    """
    print("Loading data...")
    df = pd.read_csv(
        os.path.join(os.path.dirname(__file__), "../dags/data/file.csv")
    )

    serialized_data = pickle.dumps(df)
    return base64.b64encode(serialized_data).decode("ascii")


def data_preprocessing(data_b64: str):
    """
    Decodes data, scales features, and returns serialized processed data.
    """
    data_bytes = base64.b64decode(data_b64)
    df = pickle.loads(data_bytes)

    df = df.dropna()
    clustering_data = df[["BALANCE", "PURCHASES", "CREDIT_LIMIT"]]

    scaler = MinMaxScaler()
    clustering_data_scaled = scaler.fit_transform(clustering_data)

    serialized = pickle.dumps(clustering_data_scaled)
    return base64.b64encode(serialized).decode("ascii")


def build_save_model(data_b64: str, filename: str):
    """
    Trains MiniBatchKMeans and saves the final model.
    Returns SSE values for elbow method.
    """
    data_bytes = base64.b64decode(data_b64)
    data = pickle.loads(data_bytes)

    sse = []

    for k in range(1, 15):
        model = MiniBatchKMeans(
            n_clusters=k,
            batch_size=32,
            random_state=42
        )
        model.fit(data)
        sse.append(model.inertia_)

    # save last trained model
    model_dir = os.path.join(os.path.dirname(__file__), "../model")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, filename)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    return sse


def load_model_elbow(filename: str, sse: list):
    """
    Loads saved model and predicts cluster for test data.
    """
    model_path = os.path.join(os.path.dirname(__file__), "../model", filename)
    model = pickle.load(open(model_path, "rb"))

    kl = KneeLocator(
        range(1, 15),
        sse,
        curve="convex",
        direction="decreasing"
    )

    print(f"Optimal number of clusters (elbow): {kl.elbow}")

    test_df = pd.read_csv(
        os.path.join(os.path.dirname(__file__), "../dags/data/test.csv")
    )

    prediction = model.predict(test_df)[0]
    return int(prediction)

