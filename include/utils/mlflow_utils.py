import logging
import os
from datetime import datetime
from typing import Optional, Dict, Any, List

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from .discover_service import get_minio_endpoint, get_mlflow_endpoint

logger = logging.getLogger(__name__)  # logger for this module; helps trace MLflow-related issues a lot easier than raw prints


class MLflowManager:
    def __init__(self, config_path: str = "/usr/local/airflow/include/config/ml_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)  # load central config so MLflow settings come from one place
        
        mlflow_config = self.config['mlflow']
        # use service discovery instead of hardcoding URI; makes this more flexible across docker/local setups
        self.tracking_uri = get_mlflow_endpoint()
        
        self.experiment_name = mlflow_config['experiment_name']  # experiment where runs will be grouped
        self.registry_name = mlflow_config['registry_name']  # base prefix/name for registered models
        
        mlflow.set_tracking_uri(self.tracking_uri)  # set global tracking URI for current process
        
        # try to set the experiment right away; if service-name access fails, fall back to localhost
        try:
            mlflow.set_experiment(self.experiment_name)
        except Exception as e:
            logger.warning(f"Failed to set experiment {self.experiment_name}: {e}")
            # if we're inside a setup where service discovery returned container hostname, localhost may still work from current context
            if 'mlflow' in self.tracking_uri:
                self.tracking_uri = "http://localhost:5001"
                mlflow.set_tracking_uri(self.tracking_uri)
                os.environ['MLFLOW_TRACKING_URI'] = self.tracking_uri  # also export it so anything downstream sees same URI
                logger.info(f"Retrying with localhost: {self.tracking_uri}")
                try:
                    mlflow.set_experiment(self.experiment_name)
                except Exception as e2:
                    logger.error(f"Failed to connect to MLflow: {e2}")  # at this point connection is still broken, but object still finishes init
        
        # configure artifact storage endpoint + credentials for MinIO / S3-compatible backend
        os.environ['MLFLOW_S3_ENDPOINT_URL'] = get_minio_endpoint()
        os.environ['AWS_ACCESS_KEY_ID'] = os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin')
        os.environ['AWS_SECRET_ACCESS_KEY'] = os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin')  # default creds used if env vars not already set
        
        self.client = MlflowClient(tracking_uri=self.tracking_uri)  # lower-level MLflow client for registry/version ops
        
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> str:
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # auto-generate a timestamped run name if none was given
        
        run = mlflow.start_run(run_name=run_name, tags=tags)
        logger.info(f"Started MLflow run: {run.info.run_id}")
        return run.info.run_id  # returning run_id makes it easy for callers to reference the run later
    
    def log_params(self, params: Dict[str, Any]):
        for key, value in params.items():
            mlflow.log_param(key, value)  # log each param one by one; MLflow params are usually scalar/simple values
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)  # step is useful for epochs/iterations, though optional here
    
    def log_model(self, model, model_name: str, input_example: Optional[pd.DataFrame] = None,
                  signature: Optional[Any] = None, registered_model_name: Optional[str] = None):
        """
        Log model to MLflow with compatibility for different versions.
        Falls back to saving models as artifacts if MLflow model logging fails.
        """
        try:
            # instead of relying only on framework-specific MLflow model logging, dump model file first and log it as artifact
            import tempfile
            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = os.path.join(tmpdir, f"{model_name}_model.pkl")
                joblib.dump(model, model_path)  # serialize model locally to a temp file
                
                mlflow.log_artifact(model_path, artifact_path=f"models/{model_name}")
                logger.info(f"Successfully saved {model_name} model as artifact")
                
                # save some lightweight metadata too so later we know what type/framework the saved file came from
                metadata = {
                    "model_type": model_name,
                    "framework": type(model).__module__,
                    "class": type(model).__name__,
                    "timestamp": datetime.now().isoformat()
                }
                metadata_path = os.path.join(tmpdir, f"{model_name}_metadata.yaml")
                with open(metadata_path, 'w') as f:
                    yaml.dump(metadata, f)
                mlflow.log_artifact(metadata_path, artifact_path=f"models/{model_name}")
                
        except Exception as e:
            logger.error(f"Failed to log model {model_name}: {e}")
            # don't crash the whole training run only because artifact logging for one model failed
    
    def log_artifacts(self, artifact_path: str):
        mlflow.log_artifacts(artifact_path)  # log an entire local folder tree into MLflow artifacts
    
    def log_figure(self, figure, artifact_file: str):
        mlflow.log_figure(figure, artifact_file)  # convenience wrapper for logging plots/charts directly
    
    def end_run(self, status: str = "FINISHED"):
        # grab run_id before ending because after end_run there may be no active run to query
        run = mlflow.active_run()
        run_id = run.info.run_id if run else None
        
        mlflow.end_run(status=status)
        logger.info("Ended MLflow run")
        
        # once run is closed successfully, try syncing its artifacts to S3/MinIO as a follow-up step
        if run_id and status == "FINISHED":
            try:
                from utils.mlflow_s3_utils import MLflowS3Manager
                s3_manager = MLflowS3Manager()
                s3_manager.sync_mlflow_artifacts_to_s3(run_id)
                logger.info(f"Synced artifacts to S3 for run {run_id}")
            except Exception as e:
                logger.warning(f"Failed to sync artifacts to S3: {e}")  # warning only; run itself already finished
    
    def get_best_model(self, metric: str = "rmse", ascending: bool = True) -> Dict[str, Any]:
        experiment = mlflow.get_experiment_by_name(self.experiment_name)  # lookup experiment object by configured name
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1
        )  # fetch the top run according to chosen metric ordering
        
        if len(runs) == 0:
            raise ValueError("No runs found in the experiment")
        
        best_run = runs.iloc[0]
        return {
            "run_id": best_run["run_id"],
            "metrics": {
                col.replace("metrics.", ""): val
                for col, val in best_run.items()
                if col.startswith("metrics.")
            },  # strip prefix to make result cleaner and easier to consume
            "params": {
                col.replace("params.", ""): val
                for col, val in best_run.items()
                if col.startswith("params.")
            }
        }
    
    def load_model(self, model_uri: str):
        """Load model from MLflow or from artifacts"""
        try:
            return mlflow.pyfunc.load_model(model_uri)  # first try the standard MLflow loader path
        except:
            # fallback path for when what we stored is really a serialized artifact file rather than a native MLflow model flavor
            if "runs:/" in model_uri:
                run_id = model_uri.split("/")[1]
                artifact_path = "/".join(model_uri.split("/")[2:])
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run_id,
                    artifact_path=f"{artifact_path}_model.pkl"
                )  # download the joblib/pkl artifact to local temp storage
                return joblib.load(local_path)
            else:
                raise ValueError(f"Cannot load model from {model_uri}")
    
    def register_model(self, run_id: str, model_name: str, artifact_path: str) -> str:
        """Register model if possible, otherwise return run_id as version"""
        try:
            model_uri = f"runs:/{run_id}/{artifact_path}"  # MLflow registry expects a model URI pointing to run artifacts
            model_version = mlflow.register_model(model_uri, f"{self.registry_name}_{model_name}")
            return model_version.version
        except:
            logger.warning(f"Model registration not available, using run_id as version")
            return run_id  # fallback: treat run_id like a pseudo-version when registry isnt supported/available
    
    def transition_model_stage(self, model_name: str, version: str, stage: str):
        try:
            self.client.transition_model_version_stage(
                name=f"{self.registry_name}_{model_name}",
                version=version,
                stage=stage
            )  # move a registered model version into Staging/Production/etc
        except:
            logger.warning(f"Model stage transition not available")  # often happens in simpler local MLflow setups
    
    def get_latest_model_version(self, model_name: str, stage: Optional[str] = None) -> Dict[str, Any]:
        try:
            filter_string = f"name='{self.registry_name}_{model_name}'"
            if stage:
                filter_string += f" AND current_stage='{stage}'"  # optionally limit search to a given stage only
            
            versions = self.client.search_model_versions(filter_string)
            if not versions:
                raise ValueError(f"No model versions found for {model_name}")
            
            latest_version = max(versions, key=lambda x: int(x.version))  # choose numerically latest version, not lexicographic string order
            return {
                "version": latest_version.version,
                "stage": latest_version.current_stage,
                "run_id": latest_version.run_id,
                "source": latest_version.source
            }
        except:
            # if registry lookup fails, fall back to the best run in the experiment as a practical backup
            best_model = self.get_best_model()
            return {
                "version": best_model["run_id"],
                "stage": "None",
                "run_id": best_model["run_id"],
                "source": f"runs:/{best_model['run_id']}/models"
            }