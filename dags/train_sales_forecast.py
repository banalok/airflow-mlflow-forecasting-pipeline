import sys

# Python imports modules by searching directories listed in sys.path.
# The Airflow project maps the local "include/" folder to /usr/local/airflow/include inside the container.
# Adding this path lets DAGs import reusable helper code from the include directory.
sys.path.append("/usr/local/airflow/include")

from airflow.decorators import dag, task
import pandas as pd
from airflow.operators.bash import BashOperator  # An operator defines what type of work a task performs. BashOperator runs a shell command
from datetime import datetime, timedelta
from ml_models.model_trainer import ModelTrainer
from utils.mlflow_utils import MLflowManager
# from data_validation.validators import DataValidator


#dictionary of default settings for tasks in the DAG. like global settings for the workflow.
default_args = {
    "owner": "Alok",
    "depends_on_past": False, # whether a task depends on the previous run of itself
    "start_date": datetime(2026, 3, 10),  # Airflow does not run anything before this date; schedules based on logical time, not when the DAG is deployed
    "retries": 1,
    "retry_delay": timedelta(minutes=5)
}

@dag(
    schedule= "@weekly",
    catchup= False, # runs only the latest schedule
    default_args=default_args,
    description='training DAG for sales forecasting',
    tags = ['sales_forecast', 'training', 'ml', 'DAG']     
)

def train_sales_forecast():  
    """
    In Airflow TaskFlow API:

        1. @task() wraps a Python function

        2. Airflow turns it into a task

        3. when you call it, you are usually defining task dependencies, not just running regular Python immediately

    For example,  extract_result = extract_data_task() means: create a task node called extract_data_task, and capture its output for downstream tasks.
    So, inside this 'train_sales_forecast' function, my whole pipeline is described”
    """
    @task()
    def extract_data_task():
        from utils.sales_data_generator import RealisticSalesDataGenerator  # custom class for generating more realistic synthetic sales data

        data_output_dir = "/tmp/sales_data"  # temp folder where generated files will be saved inside the container
        generator = RealisticSalesDataGenerator(
            start_date="2021-01-01", end_date="2021-12-31"  # generate one full year of data
        )
        print("Generating realistic sales data...")
        file_paths = generator.generate_sales_data(output_dir=data_output_dir)  # creates parquet/csv files and returns their paths
        total_files = sum(len(paths) for paths in file_paths.values())  # count total number of files across all data types
        print(f"Generated {total_files} files:")
        for data_type, paths in file_paths.items():
            print(f"  - {data_type}: {len(paths)} files")  # just a summary for logs, helpful for debugging
        return {
            "data_output_dir": data_output_dir,  # output folder path for downstream tasks
            "file_paths": file_paths,  # dict of generated files grouped by type
            "total_files": total_files,  # total count of files generated
        }

    @task()
    def validate_data_task(extract_result):        

        file_paths = extract_result["file_paths"]  # get file paths from previous task output
        total_rows = 0
        issues_found = []
        print(f"Validating {len(file_paths['sales'])} sales files...")
        for i, sales_file in enumerate(file_paths["sales"][:10]):  # only validate first 10 sales files to keep it lighter
            df = pd.read_parquet(sales_file)  # read parquet sales file into pandas
            if i == 0:
                print(f"Sales data columns: {df.columns.tolist()}")  # print columns once to inspect schema
            if df.empty:
                issues_found.append(f"Empty file: {sales_file}")  # file exists but has no rows
                continue
            required_cols = [
                "date",
                "store_id",
                "product_id",
                "quantity_sold",
                "revenue",
            ]  # columns we expect to always exist
            missing_cols = set(required_cols) - set(df.columns)
            if missing_cols:
                issues_found.append(f"Missing columns in {sales_file}: {missing_cols}")  # schema validation
            total_rows += len(df)
            if df["quantity_sold"].min() < 0:
                issues_found.append(f"Negative quantities in {sales_file}")  # quantity should not go below zero
            if df["revenue"].min() < 0:
                issues_found.append(f"Negative revenue in {sales_file}")  # revenue should not be negative either
        for data_type in ["promotions", "store_events", "customer_traffic"]:
            if data_type in file_paths and file_paths[data_type]:
                sample_file = file_paths[data_type][0]  # take one sample file from each optional dataset
                df = pd.read_parquet(sample_file)
                print(f"{data_type} data shape: {df.shape}")  # quick sanity check
                print(f"{data_type} columns: {df.columns.tolist()}")  # log columns for visibility
        validation_summary = {
            "total_files_validated": len(file_paths["sales"][:10]),  # number of checked files
            "total_rows": total_rows,  # total rows scanned during validation
            "issues_found": len(issues_found),  # count of data quality issues
            "issues": issues_found[:5],  # only return first few issues so payload stays smaller
        }
        if issues_found:
            print(f"Validation completed with {len(issues_found)} issues:")
            for issue in issues_found[:5]:
                print(f"  - {issue}")  # print sample issues in logs
        else:
            print(f"Validation passed! Total rows: {total_rows}")
        return validation_summary  # downstream tasks can use this QC summary

    @task()
    def train_models_task(extract_result, validation_summary):
        file_paths = extract_result["file_paths"]  # paths from extraction step
        print("Loading sales data from multiple files...")
        sales_dfs = []
        max_files = 50  # cap number of files loaded so training step does not get too huge
        for i, sales_file in enumerate(file_paths["sales"][:max_files]):
            df = pd.read_parquet(sales_file)
            sales_dfs.append(df)  # collect each sales dataframe
            if (i + 1) % 10 == 0:
                print(f"  Loaded {i + 1} files...")  # progress log every 10 files
        sales_df = pd.concat(sales_dfs, ignore_index=True)  # combine all sales files into one table
        print(f"Combined sales data shape: {sales_df.shape}")
        daily_sales = (
            sales_df.groupby(["date", "store_id", "product_id", "category"])
            .agg(
                {
                    "quantity_sold": "sum",
                    "revenue": "sum",
                    "cost": "sum",
                    "profit": "sum",
                    "discount_percent": "mean",
                    "unit_price": "mean",
                }
            )
            .reset_index()
        )  # aggregate raw transactions into daily product-store level features
        daily_sales = daily_sales.rename(columns={"revenue": "sales"})  # rename target-like field to "sales" for modeling consistency

        if file_paths.get("promotions"):
            promo_df = pd.read_parquet(file_paths["promotions"][0])  # load promo data if it exists
            promo_summary = (
                promo_df.groupby(["date", "product_id"])["discount_percent"]
                .max()
                .reset_index()
            )
            promo_summary["has_promotion"] = 1  # make a simple binary promo flag
            daily_sales = daily_sales.merge(
                promo_summary[["date", "product_id", "has_promotion"]],
                on=["date", "product_id"],
                how="left",
            )  # merge promo indicator onto sales table
            daily_sales["has_promotion"] = daily_sales["has_promotion"].fillna(0)  # no promo becomes 0

        if file_paths.get("customer_traffic"):
            traffic_dfs = []
            for traffic_file in file_paths["customer_traffic"][:10]:
                traffic_dfs.append(pd.read_parquet(traffic_file))  # load a subset of customer traffic files
            traffic_df = pd.concat(traffic_dfs, ignore_index=True)
            traffic_summary = (
                traffic_df.groupby(["date", "store_id"])
                .agg({"customer_traffic": "sum", "is_holiday": "max"})
                .reset_index()
            )
            daily_sales = daily_sales.merge(
                traffic_summary, on=["date", "store_id"], how="left"
            )  # bring in store-level traffic and holiday info

        print(f"Final training data shape: {daily_sales.shape}")
        print(f"Columns: {daily_sales.columns.tolist()}")

        trainer = ModelTrainer()  # custom trainer class that handles prep, splitting, and training

        store_daily_sales = (
            daily_sales.groupby(["date", "store_id"])
            .agg(
                {
                    "sales": "sum",
                    "quantity_sold": "sum",
                    "profit": "sum",
                    "has_promotion": "mean",
                    "customer_traffic": "first",
                    "is_holiday": "first",
                }
            )
            .reset_index()
        )  # aggregate to store-day level because forecast target seems store-level here

        store_daily_sales["date"] = pd.to_datetime(store_daily_sales["date"])  # ensure date column is proper datetime
        train_df, val_df, test_df = trainer.prepare_data(
            store_daily_sales,
            target_col="sales",  # what we want to predict
            date_col="date",  # time column
            group_cols=["store_id"],  # grouped time series by store
            categorical_cols=["store_id"],  # store id treated as categorical feature
        )
        print(
            f"Train shape: {train_df.shape}, Val shape: {val_df.shape}, Test shape: {test_df.shape}"
        )

        results = trainer.train_all_models(
            train_df, val_df, test_df, target_col="sales", use_optuna=True
        )  # train multiple models, maybe with hyperparameter tuning

        for model_name, model_results in results.items():
            if "metrics" in model_results:
                print(f"\n{model_name} metrics:")
                for metric, value in model_results["metrics"].items():
                    print(f"  {metric}: {value:.4f}")  # log each evaluation metric

        print("\nVisualization charts have been generated and saved to MLflow/MinIO")
        print("Charts include:")
        print("  - Model metrics comparison")
        print("  - Predictions vs actual values")
        print("  - Residuals analysis")
        print("  - Error distribution")
        print("  - Feature importance comparison")

        serializable_results = {}
        for model_name, model_results in results.items():
            serializable_results[model_name] = {
                "metrics": model_results.get("metrics", {})
            }  # return only simple JSON-like results, not heavy objects or model instances

        import mlflow

        current_run_id = (
            mlflow.active_run().info.run_id if mlflow.active_run() else None
        )  # capture current mlflow run id if one is active
        return {
            "training_results": serializable_results,  # lightweight result summary for downstream tasks
            "mlflow_run_id": current_run_id,  # useful for registry / tracking later
        }

    @task()
    def evaluate_models_task(training_result):
        results = training_result["training_results"]  # get serialized metrics from training task
        mlflow_manager = MLflowManager()  # helper class for MLflow operations
        best_model_name = None
        best_rmse = float("inf")  # start with very large error so smaller one can replace it
        for model_name, model_results in results.items():
            if "metrics" in model_results and "rmse" in model_results["metrics"]:
                if model_results["metrics"]["rmse"] < best_rmse:
                    best_rmse = model_results["metrics"]["rmse"]  # keep track of best RMSE so far
                    best_model_name = model_name
        print(f"Best model: {best_model_name} with RMSE: {best_rmse:.4f}")
        best_run = mlflow_manager.get_best_model(metric="rmse", ascending=True)  # query MLflow for best run based on rmse
        return {"best_model": best_model_name, "best_run_id": best_run["run_id"]}

    @task()
    def register_best_model_task(evaluation_result):
        # evaluation_result["best_model"]  
        run_id = evaluation_result["best_run_id"]  # run id to register in MLflow model registry
        mlflow_manager = MLflowManager()
        model_versions = {}
        for model_name in ["xgboost", "lightgbm"]:
            version = mlflow_manager.register_model(run_id, model_name, model_name)  # register each model under registry
            model_versions[model_name] = version
            print(f"Registered {model_name} version: {version}")
        return model_versions  # e.g., {"xgboost": 3, "lightgbm": 5}

    @task()
    def transition_to_production_task(model_versions):
        mlflow_manager = MLflowManager()
        for model_name, version in model_versions.items():
            mlflow_manager.transition_model_stage(model_name, version, "Production")  # move each registered version to Production stage
            print(f"Transitioned {model_name} v{version} to Production")
        return "Models transitioned to production"

    @task()
    def generate_performance_report_task(training_result, validation_summary):
        results = training_result["training_results"]  # model metrics from training step
        report = {
            "timestamp": datetime.now().isoformat(),  # time when report was created
            "data_summary": {
                "total_rows": (
                    validation_summary.get("total_rows", 0) if validation_summary else 0
                ),  # rows inspected during validation
                "files_validated": (
                    validation_summary.get("total_files_validated", 0)
                    if validation_summary
                    else 0
                ),
                "issues_found": (
                    validation_summary.get("issues_found", 0)
                    if validation_summary
                    else 0
                ),
                "issues": (
                    validation_summary.get("issues", []) if validation_summary else []
                ),  # small list of sample issues
            },
            "model_performance": {},
        }
        if results:
            for model_name, model_results in results.items():
                if "metrics" in model_results:
                    report["model_performance"][model_name] = model_results["metrics"]  # attach each model's metrics into report

        import json

        with open("/tmp/performance_report.json", "w") as f:
            json.dump(report, f, indent=2)  # save report to temp json file
        print("Performance report generated")
        print(f"Models trained: {list(report['model_performance'].keys())}")
        return report  # return report object too, not just file

    # Task dependencies using function calls
    extract_result = extract_data_task()  # first task: generate raw data
    validation_summary = validate_data_task(extract_result)  # validate extracted/generated data
    training_result = train_models_task(extract_result, validation_summary)  # training depends on extraction and validation
    evaluation_result = evaluate_models_task(training_result)  # choose best model from training output
    model_versions = register_best_model_task(evaluation_result)  # register selected/best run models
    transition = transition_to_production_task(model_versions)  # move registered versions to Production
    report = generate_performance_report_task(training_result, validation_summary)  # generate summary report in parallel path after training/validation

    cleanup = BashOperator(
        task_id="cleanup",
        bash_command="rm -rf /tmp/sales_data /tmp/performance_report.json || true",
    )  # remove temp files; '|| true' avoids failing if they are already gone

    report >> cleanup  # cleanup should happen after report is finished


train_sales_forecast()  # instantiate the DAG so Airflow can discover it

