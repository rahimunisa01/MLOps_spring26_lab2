### Airflow Credit Card Clustering Lab
This project runs an Apache Airflow DAG to perform customer clustering on credit card data using Docker.

# Prerequisites
Docker Desktop installed and running
At least 4 GB RAM allocated to Docker

# How to Run
1. Clone the repository
   
```
git clone https://github.com/rahimunisa01/MLOps_spring26_lab2.git
cd MLOps_spring26_lab2
```

2. Create required folders
```
mkdir -p dags logs plugins working_data
```

3. Create .env file (macOS / Linux)
```
echo "AIRFLOW_UID=$(id -u)" > .env
```

4. Initialize Airflow
```
docker compose up airflow-init
```

5. Start Airflow
```
docker compose up
```

6. Open Airflow UI
Go to:
```
http://localhost:8080
```

Login:
Username: airflow
Password: airflow

7. Run the DAG
Turn ON the DAG named
credit_card_clustering_pipeline
Click Trigger DAG

Stop Airflow
```
docker compose down
```
The following is the image of successfully ran dag
<img width="709" height="754" alt="Screenshot 2026-02-09 at 9 29 56 PM" src="https://github.com/user-attachments/assets/f6c60de6-99cf-429b-bb54-7e76cec73158" />
