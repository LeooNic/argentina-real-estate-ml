"""
SHAP Utilities Module for Real Estate Price Prediction

This module provides utility functions for SHAP (SHapley Additive exPlanations) analysis,
including caching, visualization helpers, and interpretation utilities.

Key Features:
- SHAP explanation caching for performance
- Custom visualization functions for real estate context
- Interpretation utilities for business insights
- Export functions for reports and presentations

Author: AI Assistant
Date: 2024-09-22
"""

import numpy as np
import pandas as pd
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

import base64
from io import BytesIO
import json


class SHAPCache:
    """
    Cache management for SHAP explanations to avoid recomputation.
    """

    def __init__(self, cache_dir="cache/shap"):
        """
        Initialize SHAP cache.

        Args:
            cache_dir: Directory to store cached SHAP values
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def get_cache_key(self, model_name, dataset_hash, sample_size):
        """
        Generate unique cache key for SHAP values.

        Args:
            model_name: Name/identifier of the model
            dataset_hash: Hash of the dataset
            sample_size: Number of samples used

        Returns:
            Unique cache key string
        """
        return f"{model_name}_{dataset_hash}_{sample_size}"

    def save_shap_values(self, cache_key, shap_values, feature_names, sample_data):
        """
        Save SHAP values and metadata to cache.

        Args:
            cache_key: Unique identifier for this cache entry
            shap_values: Computed SHAP values
            feature_names: List of feature names
            sample_data: Sample data used for explanation
        """
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        cache_data = {
            'shap_values': shap_values,
            'feature_names': feature_names,
            'sample_data': sample_data,
            'timestamp': pd.Timestamp.now(),
            'shape': shap_values.shape
        }

        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            self.logger.info(f"SHAP values cached: {cache_file}")
        except Exception as e:
            self.logger.error(f"Failed to cache SHAP values: {str(e)}")

    def load_shap_values(self, cache_key):
        """
        Load SHAP values from cache.

        Args:
            cache_key: Unique identifier for cache entry

        Returns:
            Cached SHAP data or None if not found
        """
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if not cache_file.exists():
            return None

        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            self.logger.info(f"SHAP values loaded from cache: {cache_file}")
            return cache_data
        except Exception as e:
            self.logger.error(f"Failed to load cached SHAP values: {str(e)}")
            return None

    def clear_cache(self):
        """Clear all cached SHAP values."""
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()
        self.logger.info("SHAP cache cleared")


class SHAPVisualizer:
    """
    Custom visualization functions for SHAP analysis in real estate context.
    """

    def __init__(self, feature_names=None):
        """
        Initialize SHAP visualizer.

        Args:
            feature_names: List of feature names
        """
        self.feature_names = feature_names or []
        self.logger = logging.getLogger(__name__)

    def plot_top_features_impact(self, shap_values, feature_data, top_n=10, save_path=None):
        """
        Plot top features by impact with real estate context.

        Args:
            shap_values: SHAP values array
            feature_data: Feature data DataFrame
            top_n: Number of top features to show
            save_path: Path to save the plot
        """
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(0)
        top_indices = np.argsort(mean_shap)[::-1][:top_n]

        # Create subplot
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # Left plot: Mean absolute SHAP values
        axes[0].barh(range(top_n), mean_shap[top_indices][::-1], color='skyblue')
        axes[0].set_yticks(range(top_n))
        axes[0].set_yticklabels([self.feature_names[i] for i in top_indices[::-1]])
        axes[0].set_xlabel('Mean |SHAP Value|')
        axes[0].set_title('Top Features by SHAP Impact')

        # Add value labels
        for i, v in enumerate(mean_shap[top_indices][::-1]):
            axes[0].text(v + max(mean_shap) * 0.01, i, f'{v:.2e}', va='center', fontsize=10)

        # Right plot: Feature distributions for top features
        top_feature_idx = top_indices[0]
        top_feature_name = self.feature_names[top_feature_idx]

        if len(feature_data) > 0:
            # Create color mapping based on SHAP values
            colors = shap_values[:, top_feature_idx]
            scatter = axes[1].scatter(feature_data.iloc[:, top_feature_idx],
                                    shap_values[:, top_feature_idx],
                                    c=colors, cmap='RdBu_r', alpha=0.6)

            axes[1].set_xlabel(f'{top_feature_name} (Feature Value)')
            axes[1].set_ylabel(f'SHAP Value for {top_feature_name}')
            axes[1].set_title(f'SHAP Values vs Feature Values: {top_feature_name}')
            axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.3)

            # Add colorbar
            plt.colorbar(scatter, ax=axes[1], label='SHAP Value')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Top features impact plot saved to {save_path}")

        plt.show()
        return fig

    def plot_price_range_analysis(self, shap_values, feature_data, actual_prices, save_path=None):
        """
        Analyze SHAP values across different price ranges.

        Args:
            shap_values: SHAP values array
            feature_data: Feature data DataFrame
            actual_prices: Actual price values
            save_path: Path to save the plot
        """
        # Create price ranges
        price_ranges = pd.cut(actual_prices,
                            bins=[0, 100000, 250000, 500000, float('inf')],
                            labels=['Low (<$100k)', 'Medium ($100k-$250k)',
                                  'High ($250k-$500k)', 'Premium (>$500k)'])

        # Calculate mean SHAP values by price range
        df_analysis = pd.DataFrame({
            'price_range': price_ranges,
            **{f'shap_{self.feature_names[i]}': shap_values[:, i]
               for i in range(min(10, len(self.feature_names)))}
        })

        # Group by price range and calculate mean SHAP values
        shap_by_range = df_analysis.groupby('price_range').mean()

        # Create heatmap
        plt.figure(figsize=(14, 8))
        sns.heatmap(shap_by_range.T, annot=True, cmap='RdBu_r', center=0,
                   fmt='.2e', cbar_kws={'label': 'Mean SHAP Value'})
        plt.title('Feature SHAP Values by Price Range')
        plt.xlabel('Price Range')
        plt.ylabel('Features')
        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Price range analysis plot saved to {save_path}")

        plt.show()
        return shap_by_range

    def create_interactive_shap_plot(self, shap_values, feature_data, feature_names=None):
        """
        Create interactive SHAP plot using Plotly.

        Args:
            shap_values: SHAP values array
            feature_data: Feature data DataFrame
            feature_names: List of feature names

        Returns:
            Plotly figure object
        """
        if feature_names is None:
            feature_names = self.feature_names

        # Calculate feature importance
        importance = np.abs(shap_values).mean(0)
        top_indices = np.argsort(importance)[::-1][:15]

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Feature Importance', 'SHAP Values Distribution',
                          'Feature Correlation', 'Sample Predictions'],
            specs=[[{"type": "bar"}, {"type": "box"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )

        # 1. Feature importance bar chart
        fig.add_trace(
            go.Bar(
                x=importance[top_indices],
                y=[feature_names[i] for i in top_indices],
                orientation='h',
                name='Feature Importance'
            ),
            row=1, col=1
        )

        # 2. SHAP values distribution (box plot for top feature)
        top_feature_idx = top_indices[0]
        fig.add_trace(
            go.Box(
                y=shap_values[:, top_feature_idx],
                name=feature_names[top_feature_idx],
                boxpoints='outliers'
            ),
            row=1, col=2
        )

        # 3. Feature correlation (top 2 features)
        if len(top_indices) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=feature_data.iloc[:, top_indices[0]],
                    y=feature_data.iloc[:, top_indices[1]],
                    mode='markers',
                    marker=dict(
                        color=shap_values[:, top_indices[0]],
                        colorscale='RdBu',
                        showscale=True,
                        colorbar=dict(title="SHAP Value")
                    ),
                    name='Feature Correlation'
                ),
                row=2, col=1
            )

        # 4. Sample predictions (first 50 samples)
        sample_size = min(50, len(shap_values))
        prediction_contributions = shap_values[:sample_size].sum(axis=1)

        fig.add_trace(
            go.Scatter(
                x=list(range(sample_size)),
                y=prediction_contributions,
                mode='markers+lines',
                name='Prediction Contribution'
            ),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            height=800,
            title_text="Interactive SHAP Analysis Dashboard",
            showlegend=False
        )

        # Update axes labels
        fig.update_xaxes(title_text="Mean |SHAP Value|", row=1, col=1)
        fig.update_yaxes(title_text="Features", row=1, col=1)
        fig.update_yaxes(title_text="SHAP Value", row=1, col=2)
        fig.update_xaxes(title_text=feature_names[top_indices[0]], row=2, col=1)
        fig.update_yaxes(title_text=feature_names[top_indices[1]], row=2, col=1)
        fig.update_xaxes(title_text="Sample Index", row=2, col=2)
        fig.update_yaxes(title_text="Total SHAP Contribution", row=2, col=2)

        return fig


class SHAPInterpreter:
    """
    Business interpretation utilities for SHAP analysis.
    """

    def __init__(self, feature_names=None):
        """
        Initialize SHAP interpreter.

        Args:
            feature_names: List of feature names
        """
        self.feature_names = feature_names or []
        self.logger = logging.getLogger(__name__)

        # Real estate feature mappings for business interpretation
        self.feature_interpretations = {
            'surface_total': 'Total property area affects price significantly',
            'surface_covered': 'Covered area is a key price driver',
            'rooms': 'Number of rooms influences property value',
            'bedrooms': 'Bedroom count impacts family-oriented buyers',
            'bathrooms': 'Bathroom count is crucial for property valuation',
            'price_per_m2': 'Price per square meter indicates location value',
            'price_per_room': 'Price efficiency per room affects buyer decisions',
            'neighborhood_encoded': 'Location/neighborhood is fundamental to pricing',
            'lat': 'Latitude affects regional price variations',
            'lon': 'Longitude influences city zone pricing',
            'property_type': 'Property type significantly affects market value',
            'operation_type': 'Sale vs rent operation changes pricing dynamics',
            'rooms_per_bath': 'Room-bathroom ratio affects livability perception',
            'surface_ratio': 'Covered-to-total area ratio influences value',
            'bathroom_density': 'Bathroom density affects luxury perception'
        }

    def interpret_top_features(self, shap_values, top_n=5):
        """
        Generate business interpretations for top SHAP features.

        Args:
            shap_values: SHAP values array
            top_n: Number of top features to interpret

        Returns:
            Dictionary of interpretations
        """
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(0)
        top_indices = np.argsort(mean_shap)[::-1][:top_n]

        interpretations = {}

        for idx in top_indices:
            feature_name = self.feature_names[idx]
            shap_impact = mean_shap[idx]
            feature_values = shap_values[:, idx]

            # Basic statistics
            positive_impact = np.sum(feature_values > 0)
            negative_impact = np.sum(feature_values < 0)
            total_samples = len(feature_values)

            interpretation = {
                'feature_name': feature_name,
                'mean_abs_impact': float(shap_impact),
                'positive_impact_percentage': (positive_impact / total_samples) * 100,
                'negative_impact_percentage': (negative_impact / total_samples) * 100,
                'business_meaning': self.feature_interpretations.get(
                    feature_name, 'Feature impacts price but requires domain knowledge'),
                'interpretation': self._generate_feature_interpretation(
                    feature_name, shap_impact, positive_impact, negative_impact, total_samples)
            }

            interpretations[feature_name] = interpretation

        return interpretations

    def _generate_feature_interpretation(self, feature_name, shap_impact,
                                       positive_impact, negative_impact, total_samples):
        """
        Generate textual interpretation for a feature.

        Args:
            feature_name: Name of the feature
            shap_impact: Mean absolute SHAP impact
            positive_impact: Number of positive impacts
            negative_impact: Number of negative impacts
            total_samples: Total number of samples

        Returns:
            Textual interpretation string
        """
        pos_pct = (positive_impact / total_samples) * 100
        neg_pct = (negative_impact / total_samples) * 100

        base_interpretation = f"{feature_name} has a mean absolute impact of {shap_impact:.2e} on price predictions."

        if pos_pct > 70:
            direction = f"This feature predominantly increases prices ({pos_pct:.1f}% of cases)."
        elif neg_pct > 70:
            direction = f"This feature predominantly decreases prices ({neg_pct:.1f}% of cases)."
        else:
            direction = f"This feature has mixed effects: increases prices in {pos_pct:.1f}% of cases, decreases in {neg_pct:.1f}%."

        # Add domain-specific interpretation
        domain_context = self.feature_interpretations.get(feature_name, "")

        return f"{base_interpretation} {direction} {domain_context}"

    def generate_model_insights(self, shap_values, feature_data, actual_prices):
        """
        Generate comprehensive model insights from SHAP analysis.

        Args:
            shap_values: SHAP values array
            feature_data: Feature data DataFrame
            actual_prices: Actual price values

        Returns:
            Dictionary of insights
        """
        insights = {
            'overview': {},
            'feature_insights': {},
            'price_sensitivity': {},
            'model_behavior': {}
        }

        # Overview statistics
        insights['overview'] = {
            'total_samples': len(shap_values),
            'total_features': shap_values.shape[1],
            'mean_abs_contribution': float(np.mean(np.abs(shap_values))),
            'max_contribution': float(np.max(np.abs(shap_values))),
            'price_range': {
                'min': float(actual_prices.min()),
                'max': float(actual_prices.max()),
                'mean': float(actual_prices.mean()),
                'median': float(np.median(actual_prices))
            }
        }

        # Feature insights
        feature_interpretations = self.interpret_top_features(shap_values, top_n=10)
        insights['feature_insights'] = feature_interpretations

        # Price sensitivity analysis
        price_ranges = pd.cut(actual_prices,
                            bins=[0, 100000, 250000, 500000, float('inf')],
                            labels=['Low', 'Medium', 'High', 'Premium'])

        for price_range in price_ranges.cat.categories:
            mask = price_ranges == price_range
            if mask.sum() > 0:
                range_shap = shap_values[mask]
                insights['price_sensitivity'][price_range] = {
                    'sample_count': int(mask.sum()),
                    'mean_abs_contribution': float(np.mean(np.abs(range_shap))),
                    'top_feature_idx': int(np.argmax(np.abs(range_shap).mean(0))),
                    'top_feature_name': self.feature_names[np.argmax(np.abs(range_shap).mean(0))]
                }

        # Model behavior insights
        total_contributions = shap_values.sum(axis=1)
        insights['model_behavior'] = {
            'prediction_stability': float(np.std(total_contributions)),
            'feature_interaction_strength': float(np.mean(np.std(shap_values, axis=0))),
            'most_influential_samples': [int(i) for i in np.argsort(np.abs(total_contributions))[-5:]],
            'least_influential_samples': [int(i) for i in np.argsort(np.abs(total_contributions))[:5]]
        }

        return insights


def export_shap_to_html(shap_values, feature_data, feature_names, output_path):
    """
    Export SHAP analysis to interactive HTML report.

    Args:
        shap_values: SHAP values array
        feature_data: Feature data DataFrame
        feature_names: List of feature names
        output_path: Path to save HTML file
    """
    try:
        # Create interactive visualizations
        visualizer = SHAPVisualizer(feature_names)
        fig = visualizer.create_interactive_shap_plot(shap_values, feature_data, feature_names)

        # Save as HTML
        fig.write_html(output_path)
        logging.info(f"Interactive SHAP report saved to {output_path}")

    except Exception as e:
        logging.error(f"Failed to export SHAP to HTML: {str(e)}")


def export_shap_summary_json(shap_values, feature_names, output_path):
    """
    Export SHAP summary statistics to JSON.

    Args:
        shap_values: SHAP values array
        feature_names: List of feature names
        output_path: Path to save JSON file
    """
    try:
        summary = {
            'feature_importance': {},
            'statistics': {
                'mean_abs_shap': float(np.mean(np.abs(shap_values))),
                'max_abs_shap': float(np.max(np.abs(shap_values))),
                'min_shap': float(np.min(shap_values)),
                'max_shap': float(np.max(shap_values)),
                'std_shap': float(np.std(shap_values))
            },
            'shape': list(shap_values.shape),
            'feature_names': feature_names
        }

        # Calculate feature importance
        importance = np.abs(shap_values).mean(0)
        for i, feature_name in enumerate(feature_names):
            summary['feature_importance'][feature_name] = {
                'mean_abs_shap': float(importance[i]),
                'mean_shap': float(shap_values[:, i].mean()),
                'std_shap': float(shap_values[:, i].std()),
                'rank': int(np.argsort(importance)[::-1].tolist().index(i) + 1)
            }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logging.info(f"SHAP summary exported to {output_path}")

    except Exception as e:
        logging.error(f"Failed to export SHAP summary: {str(e)}")


# Example usage
if __name__ == "__main__":
    print("SHAP utilities module loaded successfully!")
    print("Available classes: SHAPCache, SHAPVisualizer, SHAPInterpreter")
    print("Available functions: export_shap_to_html, export_shap_summary_json")