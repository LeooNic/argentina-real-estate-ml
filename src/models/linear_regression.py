"""
Linear regression models for real estate price prediction.

This module implements various linear regression variants including
Linear Regression, Ridge, and Lasso for baseline model comparison.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Any
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LinearRegressionModels:
    """
    Collection of linear regression models for real estate price prediction.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize linear regression models.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.feature_importance = {}

    def create_linear_regression(self) -> Pipeline:
        """
        Create basic Linear Regression pipeline.

        Returns:
            Pipeline with StandardScaler and LinearRegression
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ])

        logger.info("Linear Regression pipeline created")
        return pipeline

    def create_ridge_regression(self, alpha: float = 1.0) -> Pipeline:
        """
        Create Ridge Regression pipeline.

        Args:
            alpha: Regularization strength

        Returns:
            Pipeline with StandardScaler and Ridge
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=alpha, random_state=self.random_state))
        ])

        logger.info(f"Ridge Regression pipeline created (alpha={alpha})")
        return pipeline

    def create_lasso_regression(self, alpha: float = 1.0) -> Pipeline:
        """
        Create Lasso Regression pipeline.

        Args:
            alpha: Regularization strength

        Returns:
            Pipeline with StandardScaler and Lasso
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Lasso(alpha=alpha, random_state=self.random_state, max_iter=2000))
        ])

        logger.info(f"Lasso Regression pipeline created (alpha={alpha})")
        return pipeline

    def create_elastic_net(self, alpha: float = 1.0, l1_ratio: float = 0.5) -> Pipeline:
        """
        Create ElasticNet Regression pipeline.

        Args:
            alpha: Regularization strength
            l1_ratio: Mix ratio between L1 and L2 penalty

        Returns:
            Pipeline with StandardScaler and ElasticNet
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', ElasticNet(
                alpha=alpha,
                l1_ratio=l1_ratio,
                random_state=self.random_state,
                max_iter=2000
            ))
        ])

        logger.info(f"ElasticNet Regression pipeline created (alpha={alpha}, l1_ratio={l1_ratio})")
        return pipeline

    def tune_ridge_regression(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> Pipeline:
        """
        Tune Ridge Regression hyperparameters.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best Ridge model pipeline
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(random_state=self.random_state))
        ])

        param_grid = {
            'regressor__alpha': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        }

        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        self.best_params['ridge'] = grid_search.best_params_
        logger.info(f"Ridge tuning completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {-grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def tune_lasso_regression(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> Pipeline:
        """
        Tune Lasso Regression hyperparameters.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best Lasso model pipeline
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Lasso(random_state=self.random_state, max_iter=2000))
        ])

        param_grid = {
            'regressor__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        }

        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        self.best_params['lasso'] = grid_search.best_params_
        logger.info(f"Lasso tuning completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {-grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def tune_elastic_net(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: str = 'neg_mean_absolute_percentage_error'
    ) -> Pipeline:
        """
        Tune ElasticNet hyperparameters.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric

        Returns:
            Best ElasticNet model pipeline
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', ElasticNet(random_state=self.random_state, max_iter=2000))
        ])

        param_grid = {
            'regressor__alpha': [0.01, 0.1, 1.0, 10.0, 100.0],
            'regressor__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        }

        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        self.best_params['elastic_net'] = grid_search.best_params_
        logger.info(f"ElasticNet tuning completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {-grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        tune_hyperparameters: bool = True
    ) -> Dict[str, Pipeline]:
        """
        Train all linear regression models.

        Args:
            X_train: Training features
            y_train: Training target
            tune_hyperparameters: Whether to tune hyperparameters

        Returns:
            Dictionary of trained models
        """
        logger.info("Training linear regression models...")

        # Linear Regression (no tuning needed)
        self.models['linear'] = self.create_linear_regression()
        self.models['linear'].fit(X_train, y_train)

        if tune_hyperparameters:
            # Tune and train regularized models
            self.models['ridge'] = self.tune_ridge_regression(X_train, y_train)
            self.models['lasso'] = self.tune_lasso_regression(X_train, y_train)
            self.models['elastic_net'] = self.tune_elastic_net(X_train, y_train)
        else:
            # Use default parameters
            self.models['ridge'] = self.create_ridge_regression()
            self.models['lasso'] = self.create_lasso_regression()
            self.models['elastic_net'] = self.create_elastic_net()

            self.models['ridge'].fit(X_train, y_train)
            self.models['lasso'].fit(X_train, y_train)
            self.models['elastic_net'].fit(X_train, y_train)

        logger.info(f"Trained {len(self.models)} linear regression models")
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
            regressor = model.named_steps['regressor']

            if hasattr(regressor, 'coef_'):
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'coefficient': regressor.coef_,
                    'abs_coefficient': np.abs(regressor.coef_)
                })

                # Sort by absolute coefficient value
                importance_df = importance_df.sort_values(
                    'abs_coefficient', ascending=False
                ).reset_index(drop=True)

                importance_dfs[model_name] = importance_df

                logger.info(f"Feature importance extracted for {model_name}")

        self.feature_importance = importance_dfs
        return importance_dfs

    def save_models(self, save_dir: str = "models/trained_models") -> None:
        """
        Save trained models to disk.

        Args:
            save_dir: Directory to save models
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        for model_name, model in self.models.items():
            model_file = save_path / f"linear_{model_name}_v1.pkl"
            joblib.dump(model, model_file)
            logger.info(f"Saved {model_name} model to {model_file}")

        # Save best parameters
        if self.best_params:
            params_file = save_path / "linear_best_params_v1.pkl"
            joblib.dump(self.best_params, params_file)
            logger.info(f"Saved best parameters to {params_file}")

        # Save feature importance
        if self.feature_importance:
            importance_file = save_path / "linear_feature_importance_v1.pkl"
            joblib.dump(self.feature_importance, importance_file)
            logger.info(f"Saved feature importance to {importance_file}")

    def load_models(self, load_dir: str = "models/trained_models") -> None:
        """
        Load trained models from disk.

        Args:
            load_dir: Directory to load models from
        """
        load_path = Path(load_dir)

        for model_file in load_path.glob("linear_*_v1.pkl"):
            if "params" in model_file.name or "importance" in model_file.name:
                continue

            model_name = model_file.name.replace("linear_", "").replace("_v1.pkl", "")
            self.models[model_name] = joblib.load(model_file)
            logger.info(f"Loaded {model_name} model from {model_file}")

        # Load best parameters
        params_file = load_path / "linear_best_params_v1.pkl"
        if params_file.exists():
            self.best_params = joblib.load(params_file)
            logger.info(f"Loaded best parameters from {params_file}")

        # Load feature importance
        importance_file = load_path / "linear_feature_importance_v1.pkl"
        if importance_file.exists():
            self.feature_importance = joblib.load(importance_file)
            logger.info(f"Loaded feature importance from {importance_file}")

    def predict(self, X: pd.DataFrame, model_name: str = 'ridge') -> np.ndarray:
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
            regressor = model.named_steps['regressor']

            model_info = {
                'model_name': model_name,
                'model_type': type(regressor).__name__,
                'n_features': len(regressor.coef_) if hasattr(regressor, 'coef_') else None,
                'intercept': regressor.intercept_ if hasattr(regressor, 'intercept_') else None
            }

            # Add hyperparameters
            if model_name in self.best_params:
                for param, value in self.best_params[model_name].items():
                    model_info[param] = value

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
    linear_models = LinearRegressionModels(random_state=42)
    models = linear_models.train_all_models(X_train, y_train, tune_hyperparameters=False)

    # Get feature importance
    importance = linear_models.get_feature_importance(X.columns.tolist())

    # Make predictions
    predictions = linear_models.predict(X_test, 'ridge')

    print(f"Trained {len(models)} linear models")
    print(f"Ridge predictions shape: {predictions.shape}")
    print("\nModel summary:")
    print(linear_models.get_model_summary())