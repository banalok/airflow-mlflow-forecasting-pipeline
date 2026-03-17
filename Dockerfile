# base Astro runtime image; already comes prepared for Airflow-ish workloads

FROM astrocrpublic.azurecr.io/runtime:3.1-13  
# need root here because apt-get install needs admin priviledges inside the container
USER root

# install some OS-level tools that certain Python/ML libs may need during build/install
    # basic build toolchain; handy when packages need compiling
    # useful if anything gets installed from git repos or for general dev/debugging
    # C compiler, some python deps still rely on this under the hood
    # C++ compiler, same idea esp for ML/scientific libs
    # cleanup package cache so image doesnt get bloated for no reason
RUN apt-get update && apt-get install -y \
    build-essential \  
    git \              
    gcc \              
    g++ \              
    && rm -rf /var/lib/apt/lists/*  

# switch back to normal astro user after setup; safer/cleaner than staying as root all the time
USER astro

# MLflow tracking server address inside docker network; 'mlflow' is the service name, not localhost
ENV MLFLOW_TRACKING_URI=http://mlflow:5001

# tell MLflow/S3 clients to use MinIO instead of real AWS S3
ENV MLFLOW_S3_ENDPOINT_URL=http://minio:9000

# MinIO credentials using AWS-style env var names for compatiblity
ENV AWS_ACCESS_KEY_ID=minioadmin
ENV AWS_SECRET_ACCESS_KEY=minioadmin

# some aws-compatible libs expect a region even if MinIO itself doesnt really care much
ENV AWS_DEFAULT_REGION=us-east-1