from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from airflow import configuration as conf

from lab import (
    load_data,
    data_preprocessing,
    build_save_model,
    load_model_elbow
)

# Enable pickling for XComs (required for ML objects)
conf.set("core", "enable_xcom_pickling", "True")

# Default arguments for the DAG
default_args = {
    "owner": "rahimunisa",
    "start_date": datetime(2024, 1, 1),
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

# Define the DAG
with DAG(
    dag_id="credit_card_clustering_pipeline",
    default_args=default_args,
    description="Credit card customer clustering using MiniBatchKMeans",
    schedule_interval=None,   # manual trigger
    catchup=False,
) as dag:

    # Task 1: Load raw credit card data
    load_data_task = PythonOperator(
        task_id="load_data_task",
        python_callable=load_data,
    )

    # Task 2: Preprocess data (feature selection + scaling)
    data_preprocessing_task = PythonOperator(
        task_id="data_preprocessing_task",
        python_callable=data_preprocessing,
        op_args=[load_data_task.output],
    )

    # Task 3: Train MiniBatchKMeans model and save it
    build_save_model_task = PythonOperator(
        task_id="build_save_model_task",
        python_callable=build_save_model,
        op_args=[data_preprocessing_task.output, "clustering_model.pkl"],
    )

    # Task 4: Load model, apply elbow method, and predict test sample
    load_model_task = PythonOperator(
        task_id="load_model_task",
        python_callable=load_model_elbow,
        op_args=["clustering_model.pkl", build_save_model_task.output],
    )

    # Task dependencies
    load_data_task >> data_preprocessing_task >> build_save_model_task >> load_model_task

