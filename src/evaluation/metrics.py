"""
Evaluation metrics for the real estate price prediction project.

This module provides comprehensive evaluation metrics specifically designed for
regression tasks in the real estate domain, with emphasis on MAPE as the primary metric.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score
)
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealEstateMetrics:
    """
    Comprehensive metrics evaluation for real estate price prediction models.
    """

    def __init__(self, log_transformed: bool = True):
        """
        Initialize the metrics evaluator.

        Args:
            log_transformed: Whether predictions and targets are log-transformed
        """
        self.log_transformed = log_transformed

    def calculate_rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            RMSE value
        """
        if self.log_transformed:
            # Convert back from log space for meaningful RMSE
            y_true_exp = np.expm1(y_true)
            y_pred_exp = np.expm1(y_pred)
            return np.sqrt(mean_squared_error(y_true_exp, y_pred_exp))
        else:
            return np.sqrt(mean_squared_error(y_true, y_pred))

    def calculate_mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAE value
        """
        if self.log_transformed:
            # Convert back from log space for meaningful MAE
            y_true_exp = np.expm1(y_true)
            y_pred_exp = np.expm1(y_pred)
            return mean_absolute_error(y_true_exp, y_pred_exp)
        else:
            return mean_absolute_error(y_true, y_pred)

    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error (primary metric).

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAPE value as percentage
        """
        if self.log_transformed:
            # Convert back from log space for meaningful MAPE
            y_true_exp = np.expm1(y_true)
            y_pred_exp = np.expm1(y_pred)
        else:
            y_true_exp = y_true
            y_pred_exp = y_pred

        # Avoid division by zero
        mask = y_true_exp != 0
        if not np.any(mask):
            return np.inf

        mape = np.mean(np.abs((y_true_exp[mask] - y_pred_exp[mask]) / y_true_exp[mask])) * 100
        return mape

    def calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R-squared coefficient of determination.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            R² value
        """
        # R² is meaningful in both log and original space
        return r2_score(y_true, y_pred)

    def calculate_median_ape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Median Absolute Percentage Error (robust alternative to MAPE).

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MdAPE value as percentage
        """
        if self.log_transformed:
            y_true_exp = np.expm1(y_true)
            y_pred_exp = np.expm1(y_pred)
        else:
            y_true_exp = y_true
            y_pred_exp = y_pred

        # Avoid division by zero
        mask = y_true_exp != 0
        if not np.any(mask):
            return np.inf

        ape = np.abs((y_true_exp[mask] - y_pred_exp[mask]) / y_true_exp[mask]) * 100
        return np.median(ape)

    def calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate all evaluation metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'rmse': self.calculate_rmse(y_true, y_pred),
            'mae': self.calculate_mae(y_true, y_pred),
            'mape': self.calculate_mape(y_true, y_pred),
            'r2': self.calculate_r2(y_true, y_pred),
            'median_ape': self.calculate_median_ape(y_true, y_pred)
        }

        return metrics

    def evaluate_by_segments(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        segments: pd.Series,
        segment_name: str = "segment"
    ) -> pd.DataFrame:
        """
        Evaluate metrics by different segments (e.g., property type, city).

        Args:
            y_true: True values
            y_pred: Predicted values
            segments: Segment labels for each observation
            segment_name: Name of the segmentation

        Returns:
            DataFrame with metrics by segment
        """
        results = []

        for segment in segments.unique():
            if pd.isna(segment):
                continue

            mask = segments == segment
            if np.sum(mask) < 10:  # Skip segments with too few samples
                continue

            segment_metrics = self.calculate_all_metrics(
                y_true[mask], y_pred[mask]
            )
            segment_metrics['segment'] = segment
            segment_metrics['count'] = np.sum(mask)
            results.append(segment_metrics)

        df_results = pd.DataFrame(results)
        if len(df_results) > 0:
            df_results = df_results.sort_values('mape').reset_index(drop=True)

        logger.info(f"Segmented evaluation completed for {segment_name}: {len(results)} segments")

        return df_results

    def create_residual_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Perform residual analysis for model diagnostics.

        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Path to save residual plots

        Returns:
            Dictionary with residual statistics
        """
        if self.log_transformed:
            y_true_exp = np.expm1(y_true)
            y_pred_exp = np.expm1(y_pred)
        else:
            y_true_exp = y_true
            y_pred_exp = y_pred

        residuals = y_true_exp - y_pred_exp
        relative_residuals = residuals / y_true_exp

        # Calculate residual statistics
        residual_stats = {
            'residual_mean': np.mean(residuals),
            'residual_std': np.std(residuals),
            'residual_skewness': stats.skew(residuals),
            'residual_kurtosis': stats.kurtosis(residuals),
            'relative_residual_mean': np.mean(relative_residuals),
            'relative_residual_std': np.std(relative_residuals)
        }

        # Create residual plots
        if save_path:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))

            # Residuals vs Predicted
            axes[0, 0].scatter(y_pred_exp, residuals, alpha=0.5)
            axes[0, 0].axhline(y=0, color='red', linestyle='--')
            axes[0, 0].set_xlabel('Predicted Values')
            axes[0, 0].set_ylabel('Residuals')
            axes[0, 0].set_title('Residuals vs Predicted')

            # Q-Q plot
            stats.probplot(residuals, dist="norm", plot=axes[0, 1])
            axes[0, 1].set_title('Q-Q Plot of Residuals')

            # Histogram of residuals
            axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
            axes[1, 0].set_xlabel('Residuals')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Distribution of Residuals')

            # Predicted vs Actual
            axes[1, 1].scatter(y_true_exp, y_pred_exp, alpha=0.5)
            min_val = min(y_true_exp.min(), y_pred_exp.min())
            max_val = max(y_true_exp.max(), y_pred_exp.max())
            axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'red', linestyle='--')
            axes[1, 1].set_xlabel('True Values')
            axes[1, 1].set_ylabel('Predicted Values')
            axes[1, 1].set_title('Predicted vs Actual')

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            logger.info(f"Residual analysis plots saved to {save_path}")

        return residual_stats


class ModelComparator:
    """
    Compare multiple models using comprehensive metrics.
    """

    def __init__(self, log_transformed: bool = True):
        """
        Initialize the model comparator.

        Args:
            log_transformed: Whether predictions are log-transformed
        """
        self.log_transformed = log_transformed
        self.metrics_calculator = RealEstateMetrics(log_transformed)

    def compare_models(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        segments: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Compare multiple models on the same dataset.

        Args:
            y_true: True values
            predictions: Dictionary of {model_name: predictions}
            segments: Optional segments for detailed analysis

        Returns:
            DataFrame with comparison results
        """
        results = []

        for model_name, y_pred in predictions.items():
            metrics = self.metrics_calculator.calculate_all_metrics(y_true, y_pred)
            metrics['model'] = model_name
            results.append(metrics)

        df_results = pd.DataFrame(results)
        df_results = df_results.sort_values('mape').reset_index(drop=True)

        # Add ranking
        df_results['mape_rank'] = df_results['mape'].rank()
        df_results['rmse_rank'] = df_results['rmse'].rank()
        df_results['r2_rank'] = (-df_results['r2']).rank()  # Negative for descending

        logger.info(f"Model comparison completed for {len(predictions)} models")

        return df_results

    def create_comparison_report(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        model_descriptions: Optional[Dict[str, str]] = None,
        save_path: Optional[str] = None
    ) -> str:
        """
        Create a comprehensive comparison report.

        Args:
            y_true: True values
            predictions: Dictionary of {model_name: predictions}
            model_descriptions: Optional descriptions for each model
            save_path: Path to save the report

        Returns:
            Report as string
        """
        comparison_df = self.compare_models(y_true, predictions)

        report_lines = [
            "# Model Comparison Report",
            f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Performance Summary",
            "",
            "| Model | MAPE (%) | RMSE | MAE | R² | Rank |",
            "|-------|----------|------|-----|-----|------|"
        ]

        for _, row in comparison_df.iterrows():
            line = f"| {row['model']} | {row['mape']:.2f} | {row['rmse']:.0f} | {row['mae']:.0f} | {row['r2']:.3f} | {int(row['mape_rank'])} |"
            report_lines.append(line)

        report_lines.extend([
            "",
            "## Key Findings",
            "",
            f"- **Best performing model**: {comparison_df.iloc[0]['model']} (MAPE: {comparison_df.iloc[0]['mape']:.2f}%)",
            f"- **Target achievement**: {'✅ ACHIEVED' if comparison_df.iloc[0]['mape'] < 15 else '❌ NOT ACHIEVED'} (target: MAPE < 15%)",
            "",
            "## Model Descriptions",
            ""
        ])

        if model_descriptions:
            for model, description in model_descriptions.items():
                report_lines.extend([
                    f"### {model}",
                    description,
                    ""
                ])

        report = "\n".join(report_lines)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f"Comparison report saved to {save_path}")

        return report


def create_learning_curves(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    train_sizes: np.ndarray = None,
    save_path: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Create learning curves to analyze model performance vs training size.

    Args:
        estimator: Sklearn estimator
        X: Feature matrix
        y: Target variable
        cv: Number of CV folds
        train_sizes: Training sizes to evaluate
        save_path: Path to save the plot

    Returns:
        Dictionary with learning curve data
    """
    from sklearn.model_selection import learning_curve

    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        estimator, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring='neg_mean_absolute_percentage_error',
        n_jobs=-1
    )

    # Convert to positive MAPE
    train_scores = -train_scores * 100
    val_scores = -val_scores * 100

    if save_path:
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes_abs, np.mean(train_scores, axis=1), 'o-', label='Training MAPE')
        plt.fill_between(train_sizes_abs,
                        np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                        np.mean(train_scores, axis=1) + np.std(train_scores, axis=1),
                        alpha=0.1)

        plt.plot(train_sizes_abs, np.mean(val_scores, axis=1), 'o-', label='Validation MAPE')
        plt.fill_between(train_sizes_abs,
                        np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                        np.mean(val_scores, axis=1) + np.std(val_scores, axis=1),
                        alpha=0.1)

        plt.xlabel('Training Set Size')
        plt.ylabel('MAPE (%)')
        plt.title('Learning Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Learning curves saved to {save_path}")

    return {
        'train_sizes': train_sizes_abs,
        'train_scores': train_scores,
        'val_scores': val_scores
    }


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)

    # Generate sample data
    y_true = np.random.lognormal(12, 0.5, 1000)  # Simulate house prices
    y_pred = y_true + np.random.normal(0, 0.1 * y_true)  # Add some noise

    # Initialize metrics calculator
    metrics_calc = RealEstateMetrics(log_transformed=False)

    # Calculate metrics
    metrics = metrics_calc.calculate_all_metrics(y_true, y_pred)
    print("Metrics:", metrics)

    # Example segmented evaluation
    segments = np.random.choice(['A', 'B', 'C'], 1000)
    segmented_results = metrics_calc.evaluate_by_segments(
        y_true, y_pred, pd.Series(segments), "property_type"
    )
    print("\nSegmented results:")
    print(segmented_results)