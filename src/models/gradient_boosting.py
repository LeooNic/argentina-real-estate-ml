"""
Gradient Boosting models for real estate price prediction.

This module implements Gradient Boosting regression including sklearn's
GradientBoostingRegressor and XGBoost with early stopping and validation curves.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Any, Union
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, validation_curve
from sklearn.metrics import mean_squared_error
import joblib
import logging
from pathlib import Path
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    logger.info("XGBoost is available")
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost is not available. Will use sklearn GradientBoosting only")


class GradientBoostingModels:
    """
    Gradient Boosting regression models for real estate price prediction.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize Gradient Boosting models.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.feature_importance = {}
        self.validation_curves = {}

    def create_default_gbr(self) -> GradientBoostingRegressor:
        """
        Create GradientBoostingRegressor with default parameters.

        Returns:
            GradientBoostingRegressor with optimized defaults
        """
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            max_features='sqrt',
            random_state=self.random_state,
            verbose=0,
            validation_fraction=0.1,
            n_iter_no_change=10,
            tol=1e-4
        )

        logger.info("Default GradientBoostingRegressor created")
        return model

    def create_fast_gbr(self) -> GradientBoostingRegressor:
        """
        Create fast GradientBoostingRegressor for quick baseline.

        Returns:
            GradientBoostingRegressor with fewer estimators
        """
        model = GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.15,
            max_depth=5,
            min_samples_split=15,
            min_samples_leaf=10,
            subsample=0.8,
            max_features='sqrt',
            random_state=self.random_state,
            verbose=0
        )

        logger.info("Fast GradientBoostingRegressor created")
        return model

    def create_default_xgboost(self):
        """
        Create XGBoost regressor with default parameters.

        Returns:
            XGBRegressor or None if XGBoost not available
        """
        if not XGBOOST_AVAILABLE:
            logger.warning("XGBoost not available, returning None")
            return None

        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0,
            reg_alpha=0,
            reg_lambda=1,
            random_state=self.random_state,
            verbosity=0,
            early_stopping_rounds=10,
            eval_metric='rmse'
        )

        logger.info("Default XGBRegressor created")
        return model

    def tune_gbr_grid(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> GradientBoostingRegressor:
        """
        Tune GradientBoostingRegressor using GridSearchCV.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best GradientBoostingRegressor model
        """
        param_grid = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1, 0.15],
            'max_depth': [4, 6, 8],
            'min_samples_split': [10, 20],
            'min_samples_leaf': [5, 10],
            'subsample': [0.8, 0.9]
        }

        gbr = GradientBoostingRegressor(
            max_features='sqrt',
            random_state=self.random_state,
            validation_fraction=0.1,
            n_iter_no_change=10
        )

        grid_search = GridSearchCV(
            gbr,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        logger.info("Starting GradientBoosting GridSearchCV...")
        grid_search.fit(X_train, y_train)

        self.best_params['gbr_grid'] = grid_search.best_params_
        logger.info(f"GBR GridSearch completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {-grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def tune_xgboost_random(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        n_iter: int = 50,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ):
        """
        Tune XGBoost using RandomizedSearchCV.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features for early stopping
            y_val: Validation target for early stopping
            n_iter: Number of parameter settings sampled
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best XGBRegressor model or None if XGBoost not available
        """
        if not XGBOOST_AVAILABLE:
            logger.warning("XGBoost not available for tuning")
            return None

        from scipy.stats import randint, uniform

        param_distributions = {
            'n_estimators': randint(100, 500),
            'learning_rate': uniform(0.05, 0.25),
            'max_depth': randint(3, 10),
            'min_child_weight': randint(1, 10),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'reg_alpha': uniform(0, 1),
            'reg_lambda': uniform(0.5, 1.5)
        }

        xgb_model = xgb.XGBRegressor(
            random_state=self.random_state,
            verbosity=0,
            early_stopping_rounds=10,
            eval_metric='rmse'
        )

        random_search = RandomizedSearchCV(
            xgb_model,
            param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1,
            random_state=self.random_state
        )

        logger.info(f"Starting XGBoost RandomizedSearchCV ({n_iter} iterations)...")

        # Fit with early stopping if validation set provided
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            random_search.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        else:
            random_search.fit(X_train, y_train)

        self.best_params['xgb_random'] = random_search.best_params_
        logger.info(f"XGBoost RandomizedSearch completed. Best params: {random_search.best_params_}")
        logger.info(f"Best CV score: {-random_search.best_score_:.4f}")

        return random_search.best_estimator_

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        tune_hyperparameters: bool = True,
        quick_tune: bool = True
    ) -> Dict[str, Any]:
        """
        Train all Gradient Boosting models.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features for early stopping
            y_val: Validation target for early stopping
            tune_hyperparameters: Whether to tune hyperparameters
            quick_tune: Use RandomizedSearch instead of GridSearch

        Returns:
            Dictionary of trained models
        """
        logger.info("Training Gradient Boosting models...")

        # Default GradientBoosting
        self.models['gbr_default'] = self.create_default_gbr()
        self.models['gbr_default'].fit(X_train, y_train)

        # Fast GradientBoosting
        self.models['gbr_fast'] = self.create_fast_gbr()
        self.models['gbr_fast'].fit(X_train, y_train)

        # Default XGBoost if available
        if XGBOOST_AVAILABLE:
            self.models['xgb_default'] = self.create_default_xgboost()
            if X_val is not None and y_val is not None:
                eval_set = [(X_val, y_val)]
                self.models['xgb_default'].fit(
                    X_train, y_train,
                    eval_set=eval_set,
                    verbose=False
                )
            else:
                self.models['xgb_default'].fit(X_train, y_train)

        # Tuned models
        if tune_hyperparameters:
            if not quick_tune:
                # Thorough GridSearch for GBR
                self.models['gbr_tuned'] = self.tune_gbr_grid(X_train, y_train)

            # XGBoost tuning if available
            if XGBOOST_AVAILABLE:
                self.models['xgb_tuned'] = self.tune_xgboost_random(
                    X_train, y_train, X_val, y_val
                )

        logger.info(f"Trained {len(self.models)} Gradient Boosting models")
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
            if hasattr(model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                })

                # Sort by importance
                importance_df = importance_df.sort_values(
                    'importance', ascending=False
                ).reset_index(drop=True)

                importance_dfs[model_name] = importance_df
                logger.info(f"Feature importance extracted for {model_name}")

        self.feature_importance = importance_dfs
        return importance_dfs

    def create_validation_curves(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        param_name: str,
        param_range: List,
        model_type: str = 'gbr',
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error',
        save_path: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Create validation curves for hyperparameter analysis.

        Args:
            X_train: Training features
            y_train: Training target
            param_name: Parameter to vary
            param_range: Range of parameter values
            model_type: Type of model ('gbr' or 'xgb')
            cv: Cross-validation folds
            scoring: Scoring metric
            save_path: Path to save the plot

        Returns:
            Dictionary with validation curve data
        """
        if model_type == 'gbr':
            estimator = self.create_default_gbr()
        elif model_type == 'xgb' and XGBOOST_AVAILABLE:
            estimator = self.create_default_xgboost()
        else:
            logger.error(f"Invalid model_type: {model_type}")
            return {}

        logger.info(f"Creating validation curves for {param_name} in {model_type}")

        train_scores, val_scores = validation_curve(
            estimator, X_train, y_train,
            param_name=param_name,
            param_range=param_range,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        # Convert to positive scores (remove negative from sklearn scoring)
        train_scores = -train_scores
        val_scores = -val_scores

        curve_data = {
            'param_range': param_range,
            'train_scores': train_scores,
            'val_scores': val_scores,
            'train_mean': np.mean(train_scores, axis=1),
            'train_std': np.std(train_scores, axis=1),
            'val_mean': np.mean(val_scores, axis=1),
            'val_std': np.std(val_scores, axis=1)
        }

        if save_path:
            plt.figure(figsize=(10, 6))
            plt.plot(param_range, curve_data['train_mean'], 'o-', label='Training Score')
            plt.fill_between(
                param_range,
                curve_data['train_mean'] - curve_data['train_std'],
                curve_data['train_mean'] + curve_data['train_std'],
                alpha=0.1
            )

            plt.plot(param_range, curve_data['val_mean'], 'o-', label='Validation Score')
            plt.fill_between(
                param_range,
                curve_data['val_mean'] - curve_data['val_std'],
                curve_data['val_mean'] + curve_data['val_std'],
                alpha=0.1
            )

            plt.xlabel(param_name)
            plt.ylabel('Score (MAPE)')
            plt.title(f'Validation Curve - {model_type} ({param_name})')
            plt.legend()
            plt.grid(True, alpha=0.3)

            if param_name in ['learning_rate', 'reg_alpha', 'reg_lambda']:
                plt.xscale('log')

            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Validation curve saved to {save_path}")

        self.validation_curves[f"{model_type}_{param_name}"] = curve_data
        return curve_data

    def plot_training_history(
        self,
        model_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training history for models that support it.

        Args:
            model_name: Name of model to plot
            save_path: Path to save the plot
        """
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found")
            return

        model = self.models[model_name]

        # Plot for sklearn GradientBoosting
        if hasattr(model, 'train_score_'):
            plt.figure(figsize=(12, 5))

            # Training loss
            plt.subplot(1, 2, 1)
            plt.plot(model.train_score_, label='Training Loss')
            if hasattr(model, 'validation_scores_'):
                plt.plot(model.validation_scores_, label='Validation Loss')
            plt.xlabel('Iteration')
            plt.ylabel('Loss')
            plt.title(f'Training History - {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Feature importance
            plt.subplot(1, 2, 2)
            if model_name in self.feature_importance:
                importance_df = self.feature_importance[model_name].head(10)
                plt.barh(range(len(importance_df)), importance_df['importance'])
                plt.yticks(range(len(importance_df)), importance_df['feature'])
                plt.xlabel('Feature Importance')
                plt.title('Top 10 Feature Importance')
                plt.gca().invert_yaxis()

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Training history plot saved to {save_path}")

            plt.show()

        # Plot for XGBoost
        elif model_name.startswith('xgb') and hasattr(model, 'evals_result_'):
            results = model.evals_result_
            plt.figure(figsize=(10, 6))

            for data_name, metrics in results.items():
                for metric_name, values in metrics.items():
                    plt.plot(values, label=f'{data_name} {metric_name}')

            plt.xlabel('Iteration')
            plt.ylabel('Metric Value')
            plt.title(f'XGBoost Training History - {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"XGBoost training history plot saved to {save_path}")

            plt.show()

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
            params_file = save_path / "gb_best_params_v1.pkl"
            joblib.dump(self.best_params, params_file)
            logger.info(f"Saved best parameters to {params_file}")

        # Save feature importance
        if self.feature_importance:
            importance_file = save_path / "gb_feature_importance_v1.pkl"
            joblib.dump(self.feature_importance, importance_file)
            logger.info(f"Saved feature importance to {importance_file}")

    def predict(self, X: pd.DataFrame, model_name: str = 'gbr_default') -> np.ndarray:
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
                'model_type': type(model).__name__
            }

            # Add model-specific parameters
            if hasattr(model, 'n_estimators'):
                model_info['n_estimators'] = model.n_estimators
            if hasattr(model, 'learning_rate'):
                model_info['learning_rate'] = model.learning_rate
            if hasattr(model, 'max_depth'):
                model_info['max_depth'] = model.max_depth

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
    gb_models = GradientBoostingModels(random_state=42)
    models = gb_models.train_all_models(X_train, y_train, tune_hyperparameters=False)

    # Get feature importance
    importance = gb_models.get_feature_importance(X.columns.tolist())

    # Make predictions
    predictions = gb_models.predict(X_test, 'gbr_default')

    print(f"Trained {len(models)} Gradient Boosting models")
    print(f"Default GBR predictions shape: {predictions.shape}")
    print(f"XGBoost available: {XGBOOST_AVAILABLE}")
    print("\nModel summary:")
    print(gb_models.get_model_summary())