"""
Random Forest models for real estate price prediction.

This module implements Random Forest regression with feature importance analysis
and out-of-bag scoring for robust baseline performance.

Author: Leonel Nicotra <leonelnicotra97@gmail.com>
GitHub: https://github.com/LeooNic/argentina-real-estate-prediction
Created: 2024-09-21
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error
import joblib
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RandomForestModels:
    """
    Random Forest regression models for real estate price prediction.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize Random Forest models.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.feature_importance = {}
        self.oob_scores = {}

    def create_default_random_forest(self) -> RandomForestRegressor:
        """
        Create Random Forest with default parameters optimized for real estate data.

        Returns:
            RandomForestRegressor with optimized defaults
        """
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=0
        )

        logger.info("Default Random Forest created")
        return model

    def create_fast_random_forest(self) -> RandomForestRegressor:
        """
        Create fast Random Forest for quick baseline.

        Returns:
            RandomForestRegressor with fewer trees for speed
        """
        model = RandomForestRegressor(
            n_estimators=50,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=0
        )

        logger.info("Fast Random Forest created")
        return model

    def tune_random_forest_grid(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> RandomForestRegressor:
        """
        Tune Random Forest using GridSearchCV.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best Random Forest model
        """
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [2, 5, 10],
            'max_features': ['sqrt', 'log2']
        }

        rf = RandomForestRegressor(
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=self.random_state
        )

        grid_search = GridSearchCV(
            rf,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        logger.info("Starting Random Forest GridSearchCV...")
        grid_search.fit(X_train, y_train)

        self.best_params['rf_grid'] = grid_search.best_params_
        logger.info(f"GridSearch completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {-grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def tune_random_forest_random(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_iter: int = 50,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> RandomForestRegressor:
        """
        Tune Random Forest using RandomizedSearchCV for faster exploration.

        Args:
            X_train: Training features
            y_train: Training target
            n_iter: Number of parameter settings sampled
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best Random Forest model
        """
        from scipy.stats import randint, uniform

        param_distributions = {
            'n_estimators': randint(50, 300),
            'max_depth': [5, 10, 15, 20, 25, None],
            'min_samples_split': randint(2, 20),
            'min_samples_leaf': randint(1, 15),
            'max_features': ['sqrt', 'log2', 0.3, 0.5, 0.7],
            'bootstrap': [True]
        }

        rf = RandomForestRegressor(
            oob_score=True,
            n_jobs=-1,
            random_state=self.random_state
        )

        random_search = RandomizedSearchCV(
            rf,
            param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1,
            random_state=self.random_state
        )

        logger.info(f"Starting Random Forest RandomizedSearchCV ({n_iter} iterations)...")
        random_search.fit(X_train, y_train)

        self.best_params['rf_random'] = random_search.best_params_
        logger.info(f"RandomizedSearch completed. Best params: {random_search.best_params_}")
        logger.info(f"Best CV score: {-random_search.best_score_:.4f}")

        return random_search.best_estimator_

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        tune_hyperparameters: bool = True,
        quick_tune: bool = True
    ) -> Dict[str, RandomForestRegressor]:
        """
        Train all Random Forest models.

        Args:
            X_train: Training features
            y_train: Training target
            tune_hyperparameters: Whether to tune hyperparameters
            quick_tune: Use RandomizedSearch instead of GridSearch

        Returns:
            Dictionary of trained models
        """
        logger.info("Training Random Forest models...")

        # Default model
        self.models['rf_default'] = self.create_default_random_forest()
        self.models['rf_default'].fit(X_train, y_train)
        self.oob_scores['rf_default'] = self.models['rf_default'].oob_score_

        # Fast model for comparison
        self.models['rf_fast'] = self.create_fast_random_forest()
        self.models['rf_fast'].fit(X_train, y_train)
        self.oob_scores['rf_fast'] = self.models['rf_fast'].oob_score_

        if tune_hyperparameters:
            if quick_tune:
                # Use RandomizedSearch for faster tuning
                self.models['rf_tuned'] = self.tune_random_forest_random(X_train, y_train)
            else:
                # Use GridSearch for thorough tuning
                self.models['rf_tuned'] = self.tune_random_forest_grid(X_train, y_train)

            self.oob_scores['rf_tuned'] = self.models['rf_tuned'].oob_score_

        # Log OOB scores
        for model_name, oob_score in self.oob_scores.items():
            logger.info(f"{model_name} OOB Score: {oob_score:.4f}")

        logger.info(f"Trained {len(self.models)} Random Forest models")
        return self.models

    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Extract feature importance from trained models.

        Args:
            feature_names: List of feature names

        Returns:
            Dictionary of feature importance DataFrames
        """
        importance_dfs = {}

        for model_name, model in self.models.items():
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_,
                'std': np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)
            })

            # Sort by importance
            importance_df = importance_df.sort_values(
                'importance', ascending=False
            ).reset_index(drop=True)

            importance_dfs[model_name] = importance_df
            logger.info(f"Feature importance extracted for {model_name}")

        self.feature_importance = importance_dfs
        return importance_dfs

    def plot_feature_importance(
        self,
        model_name: str = 'rf_default',
        top_n: int = 20,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot feature importance for specified model.

        Args:
            model_name: Name of model to plot
            top_n: Number of top features to show
            save_path: Path to save the plot
        """
        if model_name not in self.feature_importance:
            logger.error(f"Feature importance not available for {model_name}")
            return

        importance_df = self.feature_importance[model_name].head(top_n)

        plt.figure(figsize=(10, 8))
        plt.barh(range(len(importance_df)), importance_df['importance'])
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Feature Importance - {model_name}')
        plt.gca().invert_yaxis()

        # Add error bars if available
        if 'std' in importance_df.columns:
            plt.errorbar(
                importance_df['importance'],
                range(len(importance_df)),
                xerr=importance_df['std'],
                fmt='none',
                color='red',
                alpha=0.7
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")

        plt.show()

    def get_oob_predictions(self, model_name: str = 'rf_default') -> np.ndarray:
        """
        Get out-of-bag predictions for model evaluation.

        Args:
            model_name: Name of model to get OOB predictions from

        Returns:
            OOB predictions array
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")

        model = self.models[model_name]
        if not hasattr(model, 'oob_prediction_'):
            raise ValueError(f"Model {model_name} was not trained with oob_score=True")

        return model.oob_prediction_

    def analyze_tree_depth_distribution(self, model_name: str = 'rf_default') -> Dict[str, Any]:
        """
        Analyze the distribution of tree depths in the forest.

        Args:
            model_name: Name of model to analyze

        Returns:
            Dictionary with depth statistics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")

        model = self.models[model_name]
        tree_depths = [tree.tree_.max_depth for tree in model.estimators_]

        depth_stats = {
            'mean_depth': np.mean(tree_depths),
            'std_depth': np.std(tree_depths),
            'min_depth': np.min(tree_depths),
            'max_depth': np.max(tree_depths),
            'median_depth': np.median(tree_depths),
            'tree_depths': tree_depths
        }

        logger.info(f"Tree depth analysis for {model_name}:")
        logger.info(f"  Mean depth: {depth_stats['mean_depth']:.2f}")
        logger.info(f"  Depth range: {depth_stats['min_depth']} - {depth_stats['max_depth']}")

        return depth_stats

    def save_models(self, save_dir: str = "models/trained_models") -> None:
        """
        Save trained models to disk.

        Args:
            save_dir: Directory to save models
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        for model_name, model in self.models.items():
            model_file = save_path / f"{model_name}_v1.pkl"
            joblib.dump(model, model_file)
            logger.info(f"Saved {model_name} model to {model_file}")

        # Save best parameters
        if self.best_params:
            params_file = save_path / "rf_best_params_v1.pkl"
            joblib.dump(self.best_params, params_file)
            logger.info(f"Saved best parameters to {params_file}")

        # Save feature importance
        if self.feature_importance:
            importance_file = save_path / "rf_feature_importance_v1.pkl"
            joblib.dump(self.feature_importance, importance_file)
            logger.info(f"Saved feature importance to {importance_file}")

        # Save OOB scores
        if self.oob_scores:
            oob_file = save_path / "rf_oob_scores_v1.pkl"
            joblib.dump(self.oob_scores, oob_file)
            logger.info(f"Saved OOB scores to {oob_file}")

    def load_models(self, load_dir: str = "models/trained_models") -> None:
        """
        Load trained models from disk.

        Args:
            load_dir: Directory to load models from
        """
        load_path = Path(load_dir)

        for model_file in load_path.glob("rf_*_v1.pkl"):
            if any(keyword in model_file.name for keyword in ["params", "importance", "oob"]):
                continue

            model_name = model_file.name.replace("_v1.pkl", "")
            self.models[model_name] = joblib.load(model_file)
            logger.info(f"Loaded {model_name} model from {model_file}")

        # Load best parameters
        params_file = load_path / "rf_best_params_v1.pkl"
        if params_file.exists():
            self.best_params = joblib.load(params_file)

        # Load feature importance
        importance_file = load_path / "rf_feature_importance_v1.pkl"
        if importance_file.exists():
            self.feature_importance = joblib.load(importance_file)

        # Load OOB scores
        oob_file = load_path / "rf_oob_scores_v1.pkl"
        if oob_file.exists():
            self.oob_scores = joblib.load(oob_file)

    def predict(self, X: pd.DataFrame, model_name: str = 'rf_default') -> np.ndarray:
        """
        Make predictions using specified model.

        Args:
            X: Features for prediction
            model_name: Name of model to use

        Returns:
            Predictions array
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {list(self.models.keys())}")

        predictions = self.models[model_name].predict(X)
        logger.info(f"Predictions made using {model_name} model")

        return predictions

    def get_model_summary(self) -> pd.DataFrame:
        """
        Get summary of all trained models.

        Returns:
            DataFrame with model information
        """
        summary_data = []

        for model_name, model in self.models.items():
            model_info = {
                'model_name': model_name,
                'n_estimators': model.n_estimators,
                'max_depth': model.max_depth,
                'min_samples_split': model.min_samples_split,
                'min_samples_leaf': model.min_samples_leaf,
                'max_features': model.max_features,
                'oob_score': self.oob_scores.get(model_name, None)
            }

            # Add best parameters if available
            for param_key in ['rf_grid', 'rf_random']:
                if param_key in self.best_params and model_name.endswith('tuned'):
                    model_info.update(self.best_params[param_key])
                    break

            summary_data.append(model_info)

        return pd.DataFrame(summary_data)


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split

    # Generate sample data
    X, y = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y = pd.Series(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Initialize and train models
    rf_models = RandomForestModels(random_state=42)
    models = rf_models.train_all_models(X_train, y_train, tune_hyperparameters=False)

    # Get feature importance
    importance = rf_models.get_feature_importance(X.columns.tolist())

    # Make predictions
    predictions = rf_models.predict(X_test, 'rf_default')

    print(f"Trained {len(models)} Random Forest models")
    print(f"Default RF predictions shape: {predictions.shape}")
    print("\nModel summary:")
    print(rf_models.get_model_summary())