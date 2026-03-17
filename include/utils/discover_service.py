"""
Very small service-discovery helper used to locate MLflow and MinIO endpoints.
Idea is simple: try a few possible addresses depending on where the code is
running (container vs local machine) and return the first one that responds.
"""

import socket
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)  # module level logger so this util can emit debug/info msgs


def get_mlflow_endpoint() -> Optional[str]:
    """Try a few possible endpoints and return whichever MLflow instance responds"""

    # first check if the user already forced a URI through env variable
    # if so we just trust that and dont try discovery
    env_uri = os.getenv('MLFLOW_TRACKING_URI')
    if env_uri:
        return env_uri

    # detect whether code is running inside a container.
    # /.dockerenv is usually present in docker containers,
    # airflow env var is another hint
    in_container = os.path.exists('/.dockerenv') or os.environ.get('AIRFLOW__CORE__EXECUTOR')

    # choose different priority order depending on where we run
    if in_container:
        # inside docker containers we usually reach services by container name
        endpoints = [
            'http://mlflow:5001',              # docker service name
            'http://host.docker.internal:5001',
            'http://172.17.0.1:5001',          # default docker bridge gateway
            'http://localhost:5001'
        ]
    else:
        # outside containers localhost is usually correct first guess
        endpoints = [
            'http://localhost:5001',
            'http://127.0.0.1:5001',
            'http://host.docker.internal:5001'
        ]

    import urllib.request

    # iterate through possible endpoints and test connectivity
    for endpoint in endpoints:
        try:
            # we try calling MLflow's health endpoint
            # this verifies actual service response not just DNS resolution
            req = urllib.request.Request(f"{endpoint}/health")

            with urllib.request.urlopen(req, timeout=2) as response:
                if response.getcode() == 200:
                    logger.info(f"MLflow reachable at: {endpoint}")
                    return endpoint

        except Exception as e:
            # debug level because failure here is normal while probing options
            logger.debug(f"MLflow not reachable at {endpoint}: {str(e)}")
            continue

    # if nothing responded we still return a default guess
    # depending on enviroment
    default = 'http://mlflow:5001' if in_container else 'http://localhost:5001'

    logger.warning(f"Could not connect to MLflow. Falling back to default: {default}")
    return default


def get_minio_endpoint() -> Optional[str]:
    """Locate the MinIO endpoint using similar discovery logic"""

    # check explicit override first
    env_url = os.getenv('MLFLOW_S3_ENDPOINT_URL')
    if env_url:
        return env_url

    # again detect container environment
    in_container = os.path.exists('/.dockerenv') or os.environ.get('AIRFLOW__CORE__EXECUTOR')

    # prioritize different endpoints depending on context
    if in_container:
        endpoints = [
            'http://minio:9000',                # docker service name
            'http://host.docker.internal:9000',
            'http://172.17.0.1:9000',           # docker bridge address
            'http://localhost:9000'
        ]
    else:
        endpoints = [
            'http://localhost:9000',
            'http://127.0.0.1:9000',
            'http://host.docker.internal:9000'
        ]

    import urllib.request

    for endpoint in endpoints:
        try:
            # MinIO exposes a health endpoint
            # checking this tells us the service is actually running
            req = urllib.request.Request(f"{endpoint}/minio/health/live")

            with urllib.request.urlopen(req, timeout=2) as response:
                if response.getcode() == 200:
                    logger.info(f"MinIO reachable at: {endpoint}")
                    return endpoint

        except Exception as e:
            logger.debug(f"MinIO not reachable at {endpoint}: {str(e)}")
            continue

    # fallback default if none responded
    default = 'http://minio:9000' if in_container else 'http://localhost:9000'

    logger.warning(f"Could not connect to MinIO. Using fallback endpoint: {default}")
    return default


# --------------------------------------------------------
# backward compatability helpers
# these keep older code working if it expected different
# function names (older utils may still call them)
# --------------------------------------------------------

def get_mlflow_uri() -> str:
    """Legacy helper kept for backward compatability"""
    return get_mlflow_endpoint()


def get_minio_url() -> str:
    """Legacy helper kept so older modules dont break"""
    return get_minio_endpoint()