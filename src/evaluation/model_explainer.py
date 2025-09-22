"""
Model Explainer Module for Real Estate Price Prediction

This module provides comprehensive model explainability using SHAP (SHapley Additive exPlanations)
and residual analysis for understanding model predictions and identifying biases.

Key Features:
- SHAP explanations for tree-based models (Random Forest, Gradient Boosting)
- Summary plots, force plots, and waterfall plots
- Feature importance analysis
- Residual analysis by geographic zones and property segments
- Bias detection and visualization

Author: AI Assistant
Date: 2024-09-22
"""

import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# SHAP imports
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

try:
    from utils.geocoding import GeocodingUtil
except ImportError:
    GeocodingUtil = None

try:
    from evaluation.metrics import RealEstateMetrics
except ImportError:
    try:
        from .metrics import RealEstateMetrics
    except ImportError:
        RealEstateMetrics = None


class ModelExplainer:
    """
    Comprehensive model explainer for real estate price prediction models.

    Provides SHAP-based explanations, residual analysis, and bias detection
    for understanding model behavior and performance across different segments.
    """

    def __init__(self, model, X_train, X_test, y_train, y_test,
                 feature_names=None, target_name='price_usd'):
        """
        Initialize the Model Explainer.

        Args:
            model: Trained scikit-learn model
            X_train: Training features
            X_test: Test features
            y_train: Training targets
            y_test: Test targets
            feature_names: List of feature names
            target_name: Name of target variable
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names or [f'feature_{i}' for i in range(X_train.shape[1])]
        self.target_name = target_name

        # Convert to DataFrames if needed
        if not isinstance(X_train, pd.DataFrame):
            self.X_train = pd.DataFrame(X_train, columns=self.feature_names)
        if not isinstance(X_test, pd.DataFrame):
            self.X_test = pd.DataFrame(X_test, columns=self.feature_names)

        # Initialize SHAP explainer
        self.explainer = None
        self.shap_values_train = None
        self.shap_values_test = None

        # Predictions
        self.y_pred_train = model.predict(self.X_train)
        self.y_pred_test = model.predict(self.X_test)

        # Residuals
        self.residuals_train = self.y_train - self.y_pred_train
        self.residuals_test = self.y_test - self.y_pred_test

        # Metrics calculator
        self.metrics = RealEstateMetrics()

        # Logging setup
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def initialize_shap_explainer(self, sample_size=1000):
        """
        Initialize SHAP explainer for the model.

        Args:
            sample_size: Number of background samples for SHAP explainer
        """
        if not SHAP_AVAILABLE:
            self.logger.error("SHAP not available. Cannot initialize explainer.")
            return False

        try:
            # Sample background data for efficiency
            if len(self.X_train) > sample_size:
                background_sample = self.X_train.sample(n=sample_size, random_state=42)
            else:
                background_sample = self.X_train

            # Initialize appropriate explainer based on model type
            if isinstance(self.model, (RandomForestRegressor, GradientBoostingRegressor)):
                self.explainer = shap.TreeExplainer(self.model, background_sample)
                self.logger.info(f"TreeExplainer initialized with {len(background_sample)} background samples")
            else:
                # Use KernelExplainer for other models (slower but more general)
                self.explainer = shap.KernelExplainer(self.model.predict, background_sample)
                self.logger.info(f"KernelExplainer initialized with {len(background_sample)} background samples")

            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize SHAP explainer: {str(e)}")
            return False

    def compute_shap_values(self, sample_size_test=500):
        """
        Compute SHAP values for train and test sets.

        Args:
            sample_size_test: Number of test samples to compute SHAP values for
        """
        if self.explainer is None:
            if not self.initialize_shap_explainer():
                return False

        try:
            # Sample test data for efficiency
            if len(self.X_test) > sample_size_test:
                test_sample_idx = np.random.choice(len(self.X_test), sample_size_test, replace=False)
                X_test_sample = self.X_test.iloc[test_sample_idx]
            else:
                X_test_sample = self.X_test
                test_sample_idx = self.X_test.index

            # Compute SHAP values
            self.logger.info("Computing SHAP values for test set...")
            self.shap_values_test = self.explainer.shap_values(X_test_sample)
            self.X_test_sample = X_test_sample
            self.test_sample_idx = test_sample_idx

            # Store sample indices for later use
            if len(self.X_test) > sample_size_test:
                self.y_test_sample = self.y_test.iloc[test_sample_idx] if hasattr(self.y_test, 'iloc') else self.y_test[test_sample_idx]
                self.y_pred_test_sample = self.y_pred_test[test_sample_idx]
            else:
                self.y_test_sample = self.y_test
                self.y_pred_test_sample = self.y_pred_test

            self.logger.info(f"SHAP values computed for {len(X_test_sample)} test samples")
            return True

        except Exception as e:
            self.logger.error(f"Failed to compute SHAP values: {str(e)}")
            return False

    def plot_feature_importance(self, top_n=15, save_path=None):
        """
        Plot feature importance from the model and SHAP values.

        Args:
            top_n: Number of top features to show
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # Model-based feature importance
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]

            axes[0].barh(range(top_n), importances[indices][::-1])
            axes[0].set_yticks(range(top_n))
            axes[0].set_yticklabels([self.feature_names[i] for i in indices[::-1]])
            axes[0].set_xlabel('Model Feature Importance')
            axes[0].set_title('Model-Based Feature Importance')

            # Add percentage labels
            for i, v in enumerate(importances[indices][::-1]):
                axes[0].text(v + 0.001, i, f'{v:.3f}', va='center')

        # SHAP-based feature importance
        if self.shap_values_test is not None:
            shap_importance = np.abs(self.shap_values_test).mean(0)
            shap_indices = np.argsort(shap_importance)[::-1][:top_n]

            axes[1].barh(range(top_n), shap_importance[shap_indices][::-1])
            axes[1].set_yticks(range(top_n))
            axes[1].set_yticklabels([self.feature_names[i] for i in shap_indices[::-1]])
            axes[1].set_xlabel('Mean |SHAP Value|')
            axes[1].set_title('SHAP-Based Feature Importance')

            # Add value labels
            for i, v in enumerate(shap_importance[shap_indices][::-1]):
                axes[1].text(v + max(shap_importance) * 0.01, i, f'{v:.2e}', va='center')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Feature importance plot saved to {save_path}")

        plt.show()

        return fig

    def plot_shap_summary(self, save_path=None):
        """
        Create SHAP summary plot showing feature contributions.

        Args:
            save_path: Path to save the plot
        """
        if self.shap_values_test is None:
            self.logger.error("SHAP values not computed. Run compute_shap_values() first.")
            return None

        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(self.shap_values_test, self.X_test_sample,
                            feature_names=self.feature_names, show=False)

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"SHAP summary plot saved to {save_path}")

            plt.show()

        except Exception as e:
            self.logger.error(f"Failed to create SHAP summary plot: {str(e)}")
            return None

    def plot_shap_waterfall(self, sample_idx=0, save_path=None):
        """
        Create SHAP waterfall plot for a specific prediction.

        Args:
            sample_idx: Index of sample to explain
            save_path: Path to save the plot
        """
        if self.shap_values_test is None:
            self.logger.error("SHAP values not computed. Run compute_shap_values() first.")
            return None

        try:
            plt.figure(figsize=(12, 8))

            # Create Explanation object for waterfall plot
            expected_value = self.explainer.expected_value
            shap_values = self.shap_values_test[sample_idx]
            feature_values = self.X_test_sample.iloc[sample_idx]

            # Create explanation object
            explanation = shap.Explanation(values=shap_values,
                                         base_values=expected_value,
                                         data=feature_values.values,
                                         feature_names=self.feature_names)

            shap.waterfall_plot(explanation, show=False)

            # Add prediction info in title
            actual = self.y_test_sample.iloc[sample_idx] if hasattr(self.y_test_sample, 'iloc') else self.y_test_sample[sample_idx]
            predicted = self.y_pred_test_sample[sample_idx]

            plt.title(f'SHAP Waterfall Plot - Sample {sample_idx}\n'
                     f'Actual: ${actual:,.0f}, Predicted: ${predicted:,.0f}')

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"SHAP waterfall plot saved to {save_path}")

            plt.show()

        except Exception as e:
            self.logger.error(f"Failed to create SHAP waterfall plot: {str(e)}")
            return None

    def analyze_residuals_by_segments(self, df_full, categorical_cols=['property_type', 'operation_type']):
        """
        Analyze residuals by different segments (property type, location, price range).

        Args:
            df_full: Full dataset with categorical information
            categorical_cols: Categorical columns to analyze
        """
        # Combine test data with residuals
        if hasattr(self.y_test, 'index'):
            test_residuals = pd.DataFrame({
                'actual': self.y_test,
                'predicted': self.y_pred_test,
                'residuals': self.residuals_test,
                'abs_residuals': np.abs(self.residuals_test),
                'percentage_error': (self.residuals_test / self.y_test) * 100
            }, index=self.y_test.index)
        else:
            test_residuals = pd.DataFrame({
                'actual': self.y_test,
                'predicted': self.y_pred_test,
                'residuals': self.residuals_test,
                'abs_residuals': np.abs(self.residuals_test),
                'percentage_error': (self.residuals_test / self.y_test) * 100
            })

        # Merge with full dataset for categorical information
        if hasattr(df_full, 'loc'):
            df_analysis = df_full.loc[test_residuals.index].copy()
            df_analysis = pd.concat([df_analysis, test_residuals], axis=1)
        else:
            # If indices don't match, just concatenate
            df_analysis = pd.concat([df_full.iloc[:len(test_residuals)], test_residuals], axis=1)

        results = {}

        # Price range analysis
        df_analysis['price_range'] = pd.cut(df_analysis['actual'],
                                          bins=[0, 100000, 250000, 500000, float('inf')],
                                          labels=['Low (<$100k)', 'Medium ($100k-$250k)',
                                                'High ($250k-$500k)', 'Premium (>$500k)'])

        # Analyze by categorical segments
        for col in categorical_cols + ['price_range']:
            if col in df_analysis.columns:
                segment_stats = df_analysis.groupby(col).agg({
                    'residuals': ['mean', 'std', 'median'],
                    'abs_residuals': 'mean',
                    'percentage_error': ['mean', 'std'],
                    'actual': 'count'
                }).round(2)

                results[f'{col}_analysis'] = segment_stats

                # Plot residuals by segment
                fig, axes = plt.subplots(2, 2, figsize=(15, 10))

                # Box plot of residuals
                df_analysis.boxplot(column='residuals', by=col, ax=axes[0,0])
                axes[0,0].set_title(f'Residuals by {col}')
                axes[0,0].set_ylabel('Residuals ($)')

                # Mean absolute error by segment
                mae_by_segment = df_analysis.groupby(col)['abs_residuals'].mean()
                mae_by_segment.plot(kind='bar', ax=axes[0,1])
                axes[0,1].set_title(f'Mean Absolute Error by {col}')
                axes[0,1].set_ylabel('MAE ($)')
                axes[0,1].tick_params(axis='x', rotation=45)

                # Percentage error distribution
                df_analysis.boxplot(column='percentage_error', by=col, ax=axes[1,0])
                axes[1,0].set_title(f'Percentage Error by {col}')
                axes[1,0].set_ylabel('Percentage Error (%)')

                # Sample count by segment
                sample_counts = df_analysis[col].value_counts()
                sample_counts.plot(kind='bar', ax=axes[1,1])
                axes[1,1].set_title(f'Sample Count by {col}')
                axes[1,1].set_ylabel('Count')
                axes[1,1].tick_params(axis='x', rotation=45)

                plt.suptitle('')  # Remove default suptitle
                plt.tight_layout()
                plt.show()

        return results, df_analysis

    def analyze_geographic_bias(self, df_full):
        """
        Analyze geographic bias in model predictions.

        Args:
            df_full: Full dataset with latitude/longitude information
        """
        # Combine test data with coordinates
        if hasattr(self.y_test, 'index'):
            test_data = df_full.loc[self.y_test.index].copy()
        else:
            test_data = df_full.iloc[:len(self.y_test)].copy()

        test_data['residuals'] = self.residuals_test
        test_data['abs_residuals'] = np.abs(self.residuals_test)
        test_data['percentage_error'] = (self.residuals_test / self.y_test) * 100

        # Geographic analysis by city (if available)
        if 'city' in test_data.columns:
            city_stats = test_data.groupby('city').agg({
                'residuals': ['mean', 'std', 'count'],
                'abs_residuals': 'mean',
                'percentage_error': ['mean', 'std']
            }).round(2)

            print("Geographic Bias Analysis by City:")
            print(city_stats)

        # Create interactive map of residuals
        if 'lat' in test_data.columns and 'lon' in test_data.columns:
            # Sample data for visualization if too large
            if len(test_data) > 1000:
                map_data = test_data.sample(n=1000, random_state=42)
            else:
                map_data = test_data

            # Create color scale for residuals
            fig = px.scatter_mapbox(map_data,
                                  lat='lat', lon='lon',
                                  color='percentage_error',
                                  size='abs_residuals',
                                  color_continuous_scale='RdBu_r',
                                  color_continuous_midpoint=0,
                                  title='Geographic Distribution of Model Residuals',
                                  hover_data=['residuals', 'percentage_error'],
                                  mapbox_style='open-street-map',
                                  height=600)

            fig.update_layout(mapbox_center={'lat': map_data['lat'].mean(),
                                           'lon': map_data['lon'].mean()},
                            mapbox_zoom=8)

            fig.show()

        return test_data

    def plot_residual_analysis(self, save_path=None):
        """
        Create comprehensive residual analysis plots.

        Args:
            save_path: Directory to save plots
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. Residuals vs Predicted
        axes[0,0].scatter(self.y_pred_test, self.residuals_test, alpha=0.6)
        axes[0,0].axhline(y=0, color='r', linestyle='--')
        axes[0,0].set_xlabel('Predicted Values')
        axes[0,0].set_ylabel('Residuals')
        axes[0,0].set_title('Residuals vs Predicted')

        # Add trend line
        z = np.polyfit(self.y_pred_test, self.residuals_test, 1)
        p = np.poly1d(z)
        axes[0,0].plot(self.y_pred_test, p(self.y_pred_test), "r--", alpha=0.8)

        # 2. Q-Q Plot
        from scipy import stats
        stats.probplot(self.residuals_test, dist="norm", plot=axes[0,1])
        axes[0,1].set_title('Q-Q Plot of Residuals')

        # 3. Histogram of residuals
        axes[0,2].hist(self.residuals_test, bins=50, density=True, alpha=0.7)
        axes[0,2].set_xlabel('Residuals')
        axes[0,2].set_ylabel('Density')
        axes[0,2].set_title('Distribution of Residuals')

        # Overlay normal distribution
        mu, sigma = stats.norm.fit(self.residuals_test)
        x = np.linspace(self.residuals_test.min(), self.residuals_test.max(), 100)
        axes[0,2].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2, label='Normal fit')
        axes[0,2].legend()

        # 4. Actual vs Predicted
        min_val = min(self.y_test.min(), self.y_pred_test.min())
        max_val = max(self.y_test.max(), self.y_pred_test.max())

        axes[1,0].scatter(self.y_test, self.y_pred_test, alpha=0.6)
        axes[1,0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[1,0].set_xlabel('Actual Values')
        axes[1,0].set_ylabel('Predicted Values')
        axes[1,0].set_title('Actual vs Predicted')

        # Add R² score
        from sklearn.metrics import r2_score
        r2 = r2_score(self.y_test, self.y_pred_test)
        axes[1,0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[1,0].transAxes,
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        # 5. Residuals vs Actual
        axes[1,1].scatter(self.y_test, self.residuals_test, alpha=0.6)
        axes[1,1].axhline(y=0, color='r', linestyle='--')
        axes[1,1].set_xlabel('Actual Values')
        axes[1,1].set_ylabel('Residuals')
        axes[1,1].set_title('Residuals vs Actual')

        # 6. Absolute residuals vs Predicted
        axes[1,2].scatter(self.y_pred_test, np.abs(self.residuals_test), alpha=0.6)
        axes[1,2].set_xlabel('Predicted Values')
        axes[1,2].set_ylabel('|Residuals|')
        axes[1,2].set_title('Absolute Residuals vs Predicted')

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Residual analysis plot saved to {save_path}")

        plt.show()

        return fig

    def generate_interpretation_report(self):
        """
        Generate comprehensive interpretation report.
        """
        report = {
            'model_type': type(self.model).__name__,
            'dataset_size': {
                'train': len(self.X_train),
                'test': len(self.X_test)
            },
            'model_performance': {},
            'feature_importance': {},
            'residual_analysis': {},
            'shap_analysis': {}
        }

        # Model performance metrics
        metrics_test = self.metrics.calculate_metrics(self.y_test, self.y_pred_test)
        report['model_performance'] = metrics_test

        # Feature importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            feature_importance_dict = dict(zip(self.feature_names, importances))
            # Sort by importance
            sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
            report['feature_importance']['model_based'] = sorted_features[:10]  # Top 10

        # SHAP feature importance (if available)
        if self.shap_values_test is not None:
            shap_importance = np.abs(self.shap_values_test).mean(0)
            shap_feature_dict = dict(zip(self.feature_names, shap_importance))
            sorted_shap_features = sorted(shap_feature_dict.items(), key=lambda x: x[1], reverse=True)
            report['shap_analysis']['feature_importance'] = sorted_shap_features[:10]  # Top 10

            # SHAP summary statistics
            report['shap_analysis']['summary_stats'] = {
                'mean_abs_shap': float(np.mean(np.abs(self.shap_values_test))),
                'max_abs_shap': float(np.max(np.abs(self.shap_values_test))),
                'std_shap': float(np.std(self.shap_values_test))
            }

        # Residual analysis
        report['residual_analysis'] = {
            'mean_residual': float(np.mean(self.residuals_test)),
            'std_residual': float(np.std(self.residuals_test)),
            'median_residual': float(np.median(self.residuals_test)),
            'max_abs_residual': float(np.max(np.abs(self.residuals_test))),
            'residual_skewness': float(stats.skew(self.residuals_test)),
            'residual_kurtosis': float(stats.kurtosis(self.residuals_test))
        }

        return report

    def save_explanations(self, output_dir):
        """
        Save all computed explanations and plots.

        Args:
            output_dir: Directory to save outputs
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save SHAP values if computed
        if self.shap_values_test is not None:
            np.save(output_path / 'shap_values_test.npy', self.shap_values_test)
            self.X_test_sample.to_parquet(output_path / 'X_test_sample.parquet')

            # Save SHAP plots
            self.plot_shap_summary(save_path=output_path / 'shap_summary.png')

            # Save waterfall plot for first few samples
            for i in range(min(3, len(self.X_test_sample))):
                self.plot_shap_waterfall(sample_idx=i,
                                       save_path=output_path / f'shap_waterfall_sample_{i}.png')

        # Save feature importance plot
        self.plot_feature_importance(save_path=output_path / 'feature_importance.png')

        # Save residual analysis
        self.plot_residual_analysis(save_path=output_path / 'residual_analysis.png')

        # Save interpretation report
        report = self.generate_interpretation_report()
        with open(output_path / 'interpretation_report.json', 'w') as f:
            import json
            json.dump(report, f, indent=2)

        self.logger.info(f"All explanations saved to {output_path}")

        return output_path


def load_model_for_explanation(model_path, X_train, X_test, y_train, y_test, feature_names=None):
    """
    Convenience function to load a model and create explainer.

    Args:
        model_path: Path to pickled model
        X_train, X_test, y_train, y_test: Train/test splits
        feature_names: List of feature names

    Returns:
        ModelExplainer instance
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    explainer = ModelExplainer(model, X_train, X_test, y_train, y_test, feature_names)

    return explainer


# Example usage
if __name__ == "__main__":
    # This would typically be called from a script or notebook
    print("Model Explainer module loaded successfully!")
    print("Use ModelExplainer class to analyze your trained models.")