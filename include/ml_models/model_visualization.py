"""
Visualization utilities for comparing forecasting models.
This module makes charts for metrics, predictions, residuals, errors,
feature importance, and a final summary report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  # imported though most plots below are plain matplotlib now
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime
import os

logger = logging.getLogger(__name__)  # module logger for chart/report generation progress


class ModelVisualizer:
    """Helper class that builds a bunch of model-comparison plots"""

    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """Set plotting style and color palette for known model names"""
        try:
            plt.style.use(style)  # try requested style first
        except:
            plt.style.use('seaborn-v0_8')  # fallback if exact style string isnt available

        self.colors = {
            'xgboost': '#FF6B6B',
            'lightgbm': '#4ECDC4',
            'prophet': '#45B7D1',
            'ensemble': '#96CEB4',
            'actual': '#2C3E50'
        }  # fixed colors so charts stay visually consistant across runs

    def create_metrics_comparison_chart(self, metrics_dict: Dict[str, Dict[str, float]],
                                      save_path: Optional[str] = None) -> plt.Figure:
        """Make a 2x2 chart comparing RMSE, MAE, MAPE, and R² across models"""

        models = list(metrics_dict.keys())  # model names become x-axis labels

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Model Performance Metrics Comparison', fontsize=16)

        # tuple format: metric key, display title, whether lower is better, subplot axis
        metrics_to_plot = [
            ('rmse', 'RMSE', True, axes[0, 0]),
            ('mae', 'MAE', True, axes[0, 1]),
            ('mape', 'MAPE (%)', True, axes[1, 0]),
            ('r2', 'R² Score', False, axes[1, 1])  # for R², higher is better unlike error metrics
        ]

        for metric, title, lower_better, ax in metrics_to_plot:
            values = [metrics_dict[model].get(metric, 0) for model in models]
            colors = [self.colors.get(model.lower(), '#95A5A6') for model in models]  # default gray if model not in palette

            bars = ax.bar(models, values, color=colors, alpha=0.7)

            # write the numeric value right above each bar for quick reading
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}', ha='center', va='bottom')

            # mark best bar with a green outline so viewer spots winner fast
            if lower_better:
                best_idx = values.index(min(values))
            else:
                best_idx = values.index(max(values))

            bars[best_idx].set_edgecolor('green')
            bars[best_idx].set_linewidth(3)

            ax.set_title(f'{title} Comparison')
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, max(values) * 1.15)  # leave some head-room for the text labels

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')  # high-ish resolution for reports/artifacts
            plt.close()
            logger.info(f"Saved metrics comparison chart to {save_path}")

        return fig

    def create_predictions_comparison_chart(self, predictions_dict: Dict[str, pd.DataFrame],
                                          actual_data: pd.DataFrame,
                                          date_col: str = 'date',
                                          target_col: str = 'sales',
                                          save_path: Optional[str] = None) -> plt.Figure:
        """Plot actual values and each model's predicted time series on the same chart"""

        fig, ax = plt.subplots(figsize=(14, 8))

        # actual line is thicker/darker so it remains the visual anchor
        ax.plot(actual_data[date_col], actual_data[target_col],
                color=self.colors['actual'], linewidth=3,
                label='Actual', alpha=0.8)

        # overlay one line per model prediction
        for model_name, pred_df in predictions_dict.items():
            color = self.colors.get(model_name.lower(), '#95A5A6')

            ax.plot(pred_df[date_col], pred_df['prediction'],
                   color=color, linewidth=2,
                   label=f'{model_name} Prediction', alpha=0.7)

            # if lower/upper bounds are present, shade the confidence band too
            if 'prediction_lower' in pred_df.columns and 'prediction_upper' in pred_df.columns:
                ax.fill_between(pred_df[date_col],
                               pred_df['prediction_lower'],
                               pred_df['prediction_upper'],
                               color=color, alpha=0.1)

        ax.set_title('Model Predictions Comparison', fontsize=16)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel(target_col.capitalize(), fontsize=12)
        ax.legend(loc='upper left', framealpha=0.8)
        ax.grid(True, alpha=0.3)

        fig.autofmt_xdate()  # rotate/format dates so labels don;t crowd each other
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved predictions comparison chart to {save_path}")

        return fig

    def create_residuals_analysis(self, predictions_dict: Dict[str, pd.DataFrame],
                                actual_data: pd.DataFrame,
                                target_col: str = 'sales',
                                save_path: Optional[str] = None) -> plt.Figure:
        """Create a 4-panel residual diagnostics view"""

        residuals_data = {}
        merged_data = {}  # keep merged frames so dates + aligned targets are reusable later

        for model_name, pred_df in predictions_dict.items():
            merged = pd.merge(
                actual_data[['date', target_col]],
                pred_df[['date', 'prediction']],
                on='date',
                how='inner'
            )  # inner merge makes sure actual/pred lines are aligned on same timestamps

            residuals_data[model_name] = merged[target_col] - merged['prediction']
            merged_data[model_name] = merged

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Residuals Analysis', fontsize=16)

        # 1) boxplot of residual distributions across models
        ax1 = axes[0, 0]
        box_data = [residuals for residuals in residuals_data.values()]
        box_colors = [self.colors.get(model.lower(), '#95A5A6') for model in residuals_data.keys()]

        bp = ax1.boxplot(box_data, labels=list(residuals_data.keys()), patch_artist=True)
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax1.set_title('Residuals Distribution')
        ax1.set_ylabel('Residuals')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)  # zero-error reference line

        # 2) residuals vs predicted values for the first model
        ax2 = axes[0, 1]
        first_model = list(predictions_dict.keys())[0]
        first_pred = predictions_dict[first_model]
        first_residuals = residuals_data[first_model]

        min_len = min(len(first_pred), len(first_residuals))  # just a small safety alignment guard
        pred_values = first_pred['prediction'].values[:min_len]
        resid_values = first_residuals.values[:min_len]

        ax2.scatter(pred_values, resid_values,
                   color=self.colors.get(first_model.lower(), '#95A5A6'),
                   alpha=0.6, s=30)
        ax2.axhline(y=0, color='red', linestyle='--')
        ax2.set_title(f'Residuals vs Predicted ({first_model})')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.grid(True, alpha=0.3)

        # 3) residuals over time to spot drifts / temporal bias
        ax3 = axes[1, 0]
        for model_name in residuals_data.keys():
            if model_name in merged_data:
                dates = merged_data[model_name]['date']
                residuals = residuals_data[model_name]

                ax3.plot(dates, residuals,
                        color=self.colors.get(model_name.lower(), '#95A5A6'),
                        label=model_name, alpha=0.7)
            else:
                # fallback path kept mainly for compatibility with older data layouts
                residuals = residuals_data[model_name]
                pred_df = predictions_dict[model_name]
                min_len = min(len(pred_df), len(residuals))
                dates = pred_df['date'].iloc[:min_len]
                resid_values = residuals.iloc[:min_len] if hasattr(residuals, 'iloc') else residuals[:min_len]

                ax3.plot(dates, resid_values,
                        color=self.colors.get(model_name.lower(), '#95A5A6'),
                        label=model_name, alpha=0.7)

        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax3.set_title('Residuals Over Time')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Residuals')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        fig.autofmt_xdate()

        # 4) Q-Q plot for residual normality-ish check on first model
        ax4 = axes[1, 1]
        from scipy import stats
        resid_array = first_residuals.values if hasattr(first_residuals, 'values') else first_residuals
        theoretical_quantiles = stats.probplot(resid_array, dist="norm", fit=False)[0]

        ax4.scatter(theoretical_quantiles, sorted(resid_array),
                   color=self.colors.get(first_model.lower(), '#95A5A6'),
                   alpha=0.6)

        min_val = min(theoretical_quantiles.min(), resid_array.min())
        max_val = max(theoretical_quantiles.max(), resid_array.max())
        ax4.plot([min_val, max_val], [min_val, max_val], 'r--')  # diagonal guide line for visual comparison

        ax4.set_title(f'Q-Q Plot ({first_model})')
        ax4.set_xlabel('Theoretical Quantiles')
        ax4.set_ylabel('Sample Quantiles')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved residuals analysis chart to {save_path}")

        return fig

    def create_feature_importance_chart(self, feature_importance_dict: Dict[str, pd.DataFrame],
                                      top_n: int = 20,
                                      save_path: Optional[str] = None) -> plt.Figure:
        """Create one horizontal importance chart per model"""

        n_models = len(feature_importance_dict)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8), sharey=False)

        if n_models == 1:
            axes = [axes]  # normalize shape so loop below works for one or many models

        for idx, (model_name, importance_df) in enumerate(feature_importance_dict.items()):
            ax = axes[idx]

            top_features = importance_df.nlargest(top_n, 'importance')  # keep only top signals so chart stays readable

            y_pos = np.arange(len(top_features))
            ax.barh(y_pos, top_features['importance'],
                   color=self.colors.get(model_name.lower(), '#95A5A6'),
                   alpha=0.7)

            # write numeric importance next to each bar
            for i, v in enumerate(top_features['importance']):
                ax.text(v, i, f' {v:.3f}', va='center')

            ax.set_yticks(y_pos)
            ax.set_yticklabels(top_features['feature'])
            ax.set_xlabel('Importance')
            ax.set_title(f'{model_name} - Top {top_n} Features')
            ax.grid(True, alpha=0.3, axis='x')

            if idx == 0:
                ax.set_ylabel('Features')

        fig.suptitle(f'Top {top_n} Feature Importance by Model', fontsize=16)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved feature importance chart to {save_path}")

        return fig

    def create_error_distribution_chart(self, predictions_dict: Dict[str, pd.DataFrame],
                                      actual_data: pd.DataFrame,
                                      target_col: str = 'sales',
                                      save_path: Optional[str] = None) -> plt.Figure:
        """Show distribution of absolute errors for each model"""

        fig, ax = plt.subplots(figsize=(10, 6))

        for model_name, pred_df in predictions_dict.items():
            merged = pd.merge(
                actual_data[['date', target_col]],
                pred_df[['date', 'prediction']],
                on='date',
                how='inner'
            )
            errors = (merged[target_col] - merged['prediction']).abs()  # absolute error magnitude only

            ax.hist(errors, bins=50, alpha=0.7,
                   color=self.colors.get(model_name.lower(), '#95A5A6'),
                   label=model_name, density=True)

        ax.set_title('Absolute Error Distribution by Model', fontsize=16)
        ax.set_xlabel('Absolute Error', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved error distribution chart to {save_path}")

        return fig

    def create_comprehensive_report(self, metrics_dict: Dict[str, Dict[str, float]],
                                  predictions_dict: Dict[str, pd.DataFrame],
                                  actual_data: pd.DataFrame,
                                  feature_importance_dict: Optional[Dict[str, pd.DataFrame]] = None,
                                  save_dir: str = '/tmp/model_comparison_charts') -> Dict[str, str]:
        """Generate the full set of charts and return a dict of saved file paths"""

        import os
        os.makedirs(save_dir, exist_ok=True)  # make output dir if missing, dont crash if already exists

        saved_files = {}

        # 1) metrics comparison
        self.create_metrics_comparison_chart(
            metrics_dict,
            save_path=os.path.join(save_dir, 'metrics_comparison.png')
        )
        saved_files['metrics_comparison'] = os.path.join(save_dir, 'metrics_comparison.png')

        # 2) predicted vs actual series comparison
        self.create_predictions_comparison_chart(
            predictions_dict,
            actual_data,
            save_path=os.path.join(save_dir, 'predictions_comparison.png')
        )
        saved_files['predictions_comparison'] = os.path.join(save_dir, 'predictions_comparison.png')

        # 3) residual diagnostics
        self.create_residuals_analysis(
            predictions_dict,
            actual_data,
            save_path=os.path.join(save_dir, 'residuals_analysis.png')
        )
        saved_files['residuals_analysis'] = os.path.join(save_dir, 'residuals_analysis.png')

        # 4) absolute error distribution
        self.create_error_distribution_chart(
            predictions_dict,
            actual_data,
            save_path=os.path.join(save_dir, 'error_distribution.png')
        )
        saved_files['error_distribution'] = os.path.join(save_dir, 'error_distribution.png')

        # 5) feature importance only if caller passed it in
        if feature_importance_dict:
            self.create_feature_importance_chart(
                feature_importance_dict,
                save_path=os.path.join(save_dir, 'feature_importance.png')
            )
            saved_files['feature_importance'] = os.path.join(save_dir, 'feature_importance.png')

        # final one-page-ish summary image
        self._create_summary_figure(metrics_dict, save_dir)
        saved_files['summary'] = os.path.join(save_dir, 'model_comparison_summary.png')

        logger.info(f"Generated {len(saved_files)} visualization files in {save_dir}")
        return saved_files

    def _create_summary_figure(self, metrics_dict: Dict[str, Dict[str, float]],
                              save_dir: str) -> None:
        """Create a compact 2x2 summary figure of core metrics"""

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Model Performance Summary', fontsize=16)

        models = list(metrics_dict.keys())
        metrics = ['rmse', 'mae', 'mape', 'r2']

        for idx, (ax, metric) in enumerate(zip(axes.flat, metrics)):
            values = [metrics_dict[model].get(metric, 0) for model in models]
            colors = [self.colors.get(model.lower(), '#95A5A6') for model in models]

            bars = ax.bar(models, values, color=colors, alpha=0.7)

            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}', ha='center', va='bottom')

            ax.set_title(f'{metric.upper()} Comparison')
            ax.set_ylabel(metric.upper())
            ax.grid(True, alpha=0.3)

            # highlight winner per metric
            if metric == 'r2':  # here larger is better
                best_idx = values.index(max(values))
            else:  # for error metrics smaller is better
                best_idx = values.index(min(values))
            bars[best_idx].set_edgecolor('green')
            bars[best_idx].set_linewidth(3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'model_comparison_summary.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()


def generate_model_comparison_report(mlflow_manager, run_id: str,
                                   test_data: pd.DataFrame) -> Dict[str, str]:
    """Convenience helper that rebuilds a report from an MLflow run"""

    visualizer = ModelVisualizer()

    # fetch run information from MLflow so metrics can be extracted
    import mlflow
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    metrics_dict = {}
    for model in ['xgboost', 'lightgbm', 'ensemble']:
        model_metrics = {}
        for metric in ['rmse', 'mae', 'mape', 'r2']:
            metric_key = f"{model}_{metric}"
            if metric_key in run.data.metrics:
                model_metrics[metric] = run.data.metrics[metric_key]
        if model_metrics:
            metrics_dict[model] = model_metrics

    # this currently makes dummy predictions just to allow visualization flow
    # in a more complete version you'd load real saved predictions from MLflow artifacts
    predictions_dict = {}
    for model in metrics_dict.keys():
        pred_df = test_data[['date']].copy()
        noise = np.random.normal(0, 5, len(test_data))  # fake variation so each model line is slightly different
        pred_df['prediction'] = test_data['sales'] + noise
        predictions_dict[model] = pred_df

    saved_files = visualizer.create_comprehensive_report(
        metrics_dict,
        predictions_dict,
        test_data
    )

    # log generated charts back into MLflow artifact store
    for name, path in saved_files.items():
        mlflow.log_artifact(path, f"visualizations/{name}")

    return saved_files