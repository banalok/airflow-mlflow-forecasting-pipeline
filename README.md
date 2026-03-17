# Retail Sales Forecasting Pipeline with Docker, Airflow, MLflow, MINIO, and Streamlit

This project implements an end-to-end machine learning pipeline for retail sales forecasting. The goal is to simulate a realistic ML workflow where data is generated, processed, used to train forecasting models, and then served through a simple interactive application.

Instead of focusing only on modeling, this project demonstrates how the different pieces of a modern ML system work together: orchestration, experiment tracking, artifact storage, model training, and inference.

## Demo

This demo focuses on showcasing the end-to-end MLOps workflow using a limited amount of data rather than model tuning or predictive performance.

It demonstrates how common production ML infrastructure components work together:

- Running Apache Airflow via Astro inside Docker containers  
- Executing a full DAG pipeline for data processing and model training  
- Tracking experiments and artifacts with MLflow  
- Generating forecasts using the trained model  
- Taking predictions through a Streamlit dashboard  

The goal is to illustrate how a production-style ML pipeline is orchestrated and monitored.

![Demo](https://github.com/banalok/airflow-mlflow-forecasting-pipeline/blob/main/demo/demo.gif)


## System Overview

The pipeline uses several tools working together:

Airflow  
Orchestrates the data generation, feature engineering, and model training workflow.

MLflow  
Tracks experiments, parameters, metrics, and trained models.

MinIO  
Provides S3-compatible object storage used by MLflow to store model artifacts.

PostgreSQL  
Stores MLflow experiment metadata.

Streamlit  
Provides a lightweight interface to run forecasts using the trained model.

Docker  
Runs all components in containers so the entire system can be started easily.

## Workflow

The typical workflow looks like this:

1. Synthetic retail sales data is generated.
2. Data validation checks the structure and integrity of the dataset.
3. Feature engineering creates lag features and rolling statistics.
4. A forecasting model is trained.
5. MLflow stores the trained model and experiment metadata.
6. The Streamlit application loads the latest trained model and generates forecasts.

## Repository Structure
```
│
├── .astro/
│ Astro CLI configuration for the Airflow environment
│
│
├── dags/
│ Airflow DAGs that orchestrate the pipeline
│
├── include/
│ Core pipeline modules
│
│ ├── config/
│ │ ML configuration files
│ │ └── ml_config.yaml
│ │
│ ├── data_validation/
│ │ Data quality checks
│ │ └── data_validation.py
│ │
│ ├── feature_engineering/
│ │ Feature generation pipelines
│ │ └── feature_engineer_pipeline.py
│ │
│ ├── ml_models/
│ │ Model training and evaluation
│ │ ├── ensemble_model.py
│ │ ├── model_trainer.py
│ │ └── model_visualization.py
│ │
│ └── utils/
│ Utility functions used across the pipeline
│ ├── discover_service.py
│ ├── mlflow_s3_utils.py
│ ├── mlflow_utils.py
│ ├── s3_verification.py
│ └── sales_data_generator.py
│
├── minio-data/
│ Local MinIO object storage data
│
├── plugins/
│ Airflow plugins and extensions
│
├── streamlit/
│ Forecasting application used for inference
│ ├── app.py
│ ├── simple_model_loader.py
│ ├── simple_predictor.py
│ ├── ensemble_model.py
│ ├── requirements.txt
│ └── Dockerfile.streamlit
│
├── .dockerignore
├── .env
├── .gitignore
├── Dockerfile
├── README.md
├── docker-compose.override.yml
└── docker-compose.streamlit.yml
└── airflow_settings.yaml
```


## Key Components

### Data Generation

Synthetic retail sales data is generated using: 

include/utils/sales_data_generator.py

The generator simulates:

- store sales
- customer traffic
- promotions
- seasonal behavior
- random fluctuations

This allows the pipeline to be tested without external datasets.

### Data Validation

Basic validation ensures the generated dataset is consistent before feature engineering.

include/data_validation/data_validation.py

### Feature Engineering

Feature engineering transforms raw sales data into model-ready features such as:

- lagged sales values
- rolling means and standard deviations
- calendar features
- cyclical time encodings

include/feature_engineering/feature_engineer_pipeline.py


### Model Training

The model training module handles:

- dataset preparation
- training forecasting models
- evaluating model performance
- logging experiments to MLflow

include/ml_models/model_trainer.py

The ensemble model combines multiple predictors to improve forecast robustness.

include/ml_models/ensemble_model.py


### Experiment Tracking

MLflow logs:

- training parameters
- evaluation metrics
- trained model artifacts

Utilities for interacting with MLflow are located in:

include/utils/mlflow_utils.py
include/utils/mlflow_s3_utils.py


### Forecast Application

The Streamlit interface loads the trained model and generates predictions.

streamlit/app.py


Supporting files include:

streamlit/simple_model_loader.py
streamlit/simple_predictor.py


## Docker Configuration

Docker is used to containerize the services required by the pipeline.

For Airflow: docker-compose.override.yml

For Stremalit UI: docker-compose.streamlit.yml

## Setting up Airflow with Astro CLI

This project uses **Astronomer’s Astro CLI** to run Apache Airflow locally.  
Astro CLI is the easiest way to start a local Airflow environment because it automatically builds the required Docker containers for Airflow components such as the scheduler, webserver, and metadata database. 
To install and run Airflow using Astro CLI, refer to the official documentation:

https://www.astronomer.io/docs/astro/cli/get-started-cli

### Prerequisites

Before starting, make sure the following are installed:

- Docker
- Astro CLI
- Git

### Install Astro CLI

Follow the installation instructions in the official guide above. After installation, confirm it works:

Inside your project directory, initialize the Airflow project:

astro dev init

This command creates the necessary project structure, including folders for DAGs, plugins, and configuration files.

### Run Airflow locally

Start the Airflow environment with:

astro dev start

### Service URLs

Airflow

http://localhost:8080

MLflow

http://localhost:5001

MinIO

http://localhost:9001

Streamlit Forecast App

http://localhost:8501



