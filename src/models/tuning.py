"""
Hyperparameter optimization with Optuna for real estate price prediction models.

This module implements a comprehensive hyperparameter optimization system using Optuna
for Random Forest and Gradient Boosting models. Features include:
- Objective function with GroupKFold cross-validation by neighborhood
- Intelligent hyperparameter search spaces optimized for real estate data
- Early stopping for gradient boosting models
- Support for pruning poor trials
- Ensemble creation with optimized models
- Model persistence with automatic versioning
"""

import logging
import optuna
import numpy as np
import pandas as pd
import joblib
import yaml
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_percentage_error
import warnings

# Import project modules
from evaluation.cross_validation import RealEstateDataSplitter
from evaluation.metrics import RealEstateMetrics
from models.preprocessing import RealEstatePreprocessor

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """
    Hyperparameter optimization system using Optuna for real estate prediction models.

    This class provides a comprehensive optimization framework with:
    - Model-specific objective functions
    - Intelligent search space definitions
    - Cross-validation with geographic grouping
    - Early stopping and pruning
    - Ensemble creation from best models
    """

    def __init__(self, config_path: str = "config/model_config.yaml"):
        """
        Initialize the optimizer with configuration.

        Args:
            config_path: Path to model configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.optuna_config = self.config.get('optuna', {})
        self.cv_config = self.config.get('cross_validation', {})
        self.models_config = self.config.get('models', {})

        # Initialize components
        self.splitter = RealEstateDataSplitter()
        self.metrics = RealEstateMetrics()
        self.preprocessor = RealEstatePreprocessor()

        # Storage for optimization results
        self.studies = {}
        self.best_models = {}
        self.optimization_history = {}

        logger.info("HyperparameterOptimizer initialized successfully")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            raise

    def _create_objective_function(self, model_type: str, X: pd.DataFrame, y: pd.Series) -> callable:
        """
        Create Optuna objective function for specific model type.

        Args:
            model_type: Type of model ('random_forest' or 'gradient_boosting')
            X: Feature matrix
            y: Target values

        Returns:
            Objective function for Optuna optimization
        """
        def objective(trial):
            try:
                # Get model with trial-suggested hyperparameters
                model = self._suggest_hyperparameters(trial, model_type)

                # Perform cross-validation with GroupKFold by neighborhood
                cv_scores = []
                from sklearn.model_selection import GroupKFold

                splitter = GroupKFold(n_splits=self.cv_config.get('n_splits', 5))

                # Create groups based on neighborhood
                groups = X['neighborhood_encoded'].values if 'neighborhood_encoded' in X.columns else None

                for train_idx, val_idx in splitter.split(X, y, groups=groups):
                    X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
                    y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]

                    # Robust preprocessing for NaN handling
                    X_train_clean, X_val_clean = self._preprocess_for_model(
                        X_train_fold, X_val_fold, model_type
                    )

                    # Fit and predict
                    model.fit(X_train_clean, y_train_fold)
                    y_pred = model.predict(X_val_clean)

                    # Calculate MAPE (primary metric)
                    mape = mean_absolute_percentage_error(y_val_fold, y_pred) * 100
                    cv_scores.append(mape)

                # Return mean MAPE across folds
                mean_mape = np.mean(cv_scores)

                # Report intermediate value for pruning
                trial.report(mean_mape, step=0)

                # Prune if trial is unpromising
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

                return mean_mape

            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return float('inf')  # Return worst possible score on failure

        return objective

    def _preprocess_for_model(self, X_train: pd.DataFrame, X_val: pd.DataFrame,
                             model_type: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Preprocess features for specific model types to handle NaN values.

        Args:
            X_train: Training features
            X_val: Validation features
            model_type: Type of model ('random_forest' or 'gradient_boosting')

        Returns:
            Tuple of (X_train_processed, X_val_processed)
        """
        if model_type == 'gradient_boosting':
            # HistGradientBoostingRegressor handles NaN natively, no preprocessing needed
            return X_train.copy(), X_val.copy()

        elif model_type == 'random_forest':
            # Random Forest needs NaN handling - use median imputation
            from sklearn.impute import SimpleImputer

            # Create imputer and fit on training data
            imputer = SimpleImputer(strategy='median')

            # Fit imputer on training data and transform both sets
            X_train_clean = pd.DataFrame(
                imputer.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )

            X_val_clean = pd.DataFrame(
                imputer.transform(X_val),
                columns=X_val.columns,
                index=X_val.index
            )

            return X_train_clean, X_val_clean

        else:
            # Default: return copies without modification
            return X_train.copy(), X_val.copy()

    def _suggest_hyperparameters(self, trial, model_type: str):
        """
        Suggest hyperparameters for specific model type using Optuna trial.

        Args:
            trial: Optuna trial object
            model_type: Type of model to optimize

        Returns:
            Model instance with suggested hyperparameters
        """
        if model_type == 'random_forest':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
                'max_depth': trial.suggest_int('max_depth', 10, 50, step=5),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.8, 0.9]),
                'random_state': 42,
                'n_jobs': -1,
                'oob_score': True
            }
            return RandomForestRegressor(**params)

        elif model_type == 'gradient_boosting':
            # Use HistGradientBoostingRegressor which handles NaN natively
            params = {
                'max_iter': trial.suggest_int('max_iter', 100, 1000, step=50),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
                'l2_regularization': trial.suggest_float('l2_regularization', 0.0, 0.1),
                'max_bins': trial.suggest_int('max_bins', 100, 255),
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 20,
                'tol': 1e-4,
                'random_state': 42
            }
            return HistGradientBoostingRegressor(**params)

        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def optimize_model(self, model_type: str, X: pd.DataFrame, y: pd.Series,
                      n_trials: int = None, timeout: int = None) -> optuna.Study:
        """
        Optimize hyperparameters for a specific model type.

        Args:
            model_type: Type of model to optimize
            X: Feature matrix
            y: Target values
            n_trials: Number of optimization trials (overrides config)
            timeout: Timeout in seconds (overrides config)

        Returns:
            Optuna study object with optimization results
        """
        logger.info(f"Starting hyperparameter optimization for {model_type}")

        # Get optimization parameters
        n_trials = n_trials or self.optuna_config.get('n_trials', 100)
        timeout = timeout or self.optuna_config.get('timeout', 3600)

        # Create study
        study_name = f"{model_type}_optimization"
        study = optuna.create_study(
            direction='minimize',  # Minimize MAPE
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
            sampler=optuna.samplers.TPESampler(seed=42),
            study_name=study_name
        )

        # Create objective function
        objective = self._create_objective_function(model_type, X, y)

        # Optimize
        try:
            study.optimize(
                objective,
                n_trials=n_trials,
                timeout=timeout,
                show_progress_bar=True
            )

            logger.info(f"Optimization completed for {model_type}")
            logger.info(f"Best MAPE: {study.best_value:.4f}%")
            logger.info(f"Best parameters: {study.best_params}")

            # Store study
            self.studies[model_type] = study

            return study

        except Exception as e:
            logger.error(f"Optimization failed for {model_type}: {e}")
            raise

    def create_optimized_model(self, model_type: str, best_params: Dict) -> Any:
        """
        Create model instance with optimized hyperparameters.

        Args:
            model_type: Type of model
            best_params: Best hyperparameters from optimization

        Returns:
            Model instance with optimized parameters
        """
        if model_type == 'random_forest':
            return RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
        elif model_type == 'gradient_boosting':
            return HistGradientBoostingRegressor(**best_params, random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def create_ensemble(self, models: Dict, weights: List[float] = None) -> VotingRegressor:
        """
        Create ensemble model from optimized individual models.

        Args:
            models: Dictionary of model_name -> model_instance
            weights: Weights for ensemble (None for uniform weights)

        Returns:
            VotingRegressor ensemble
        """
        logger.info("Creating ensemble from optimized models")

        # Convert to list of (name, estimator) tuples
        estimators = [(name, model) for name, model in models.items()]

        # Create ensemble
        ensemble = VotingRegressor(
            estimators=estimators,
            weights=weights,
            n_jobs=-1
        )

        logger.info(f"Ensemble created with {len(estimators)} models")
        return ensemble

    def optimize_and_ensemble(self, X: pd.DataFrame, y: pd.Series,
                             model_types: List[str] = None) -> Tuple[Dict, VotingRegressor]:
        """
        Complete optimization workflow: optimize individual models and create ensemble.

        Args:
            X: Feature matrix
            y: Target values
            model_types: List of model types to optimize

        Returns:
            Tuple of (optimized_models_dict, ensemble_model)
        """
        model_types = model_types or ['random_forest', 'gradient_boosting']

        logger.info("Starting complete optimization and ensemble workflow")

        # Dictionary to store optimized models
        optimized_models = {}
        model_performances = {}

        # Optimize each model type
        for model_type in model_types:
            if not self.models_config.get(model_type, {}).get('enabled', True):
                logger.info(f"Skipping {model_type} - disabled in config")
                continue

            logger.info(f"Optimizing {model_type}...")

            # Run optimization
            study = self.optimize_model(model_type, X, y)

            # Create optimized model
            optimized_model = self.create_optimized_model(model_type, study.best_params)
            optimized_models[model_type] = optimized_model
            model_performances[model_type] = study.best_value

            logger.info(f"{model_type} optimization completed - MAPE: {study.best_value:.4f}%")

        # Calculate ensemble weights based on performance (inverse MAPE)
        if len(model_performances) > 1:
            # Convert MAPE to weights (lower MAPE = higher weight)
            inverse_mape = {name: 1.0 / mape for name, mape in model_performances.items()}
            total_weight = sum(inverse_mape.values())
            weights = [inverse_mape[name] / total_weight for name in optimized_models.keys()]

            logger.info("Ensemble weights (performance-based):")
            for name, weight in zip(optimized_models.keys(), weights):
                logger.info(f"  {name}: {weight:.3f}")
        else:
            weights = None
            logger.info("Using uniform weights for ensemble")

        # Create ensemble
        ensemble = self.create_ensemble(optimized_models, weights)

        # Store results
        self.best_models = optimized_models
        self.optimization_history = {
            'model_performances': model_performances,
            'ensemble_weights': weights,
            'studies': {name: study.best_params for name, study in self.studies.items()}
        }

        logger.info("Complete optimization and ensemble workflow completed successfully")

        return optimized_models, ensemble

    def save_models(self, models: Dict, ensemble: VotingRegressor,
                   version: str = "v2", base_path: str = "models/trained_models") -> Dict[str, str]:
        """
        Save optimized models and ensemble with versioning.

        Args:
            models: Dictionary of optimized models
            ensemble: Ensemble model
            version: Version suffix for saved models
            base_path: Base directory for saving models

        Returns:
            Dictionary of model_name -> saved_file_path
        """
        base_path = Path(base_path)
        base_path.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        # Save individual optimized models
        for model_name, model in models.items():
            filename = f"optimized_{model_name}_{version}.pkl"
            filepath = base_path / filename

            joblib.dump(model, filepath)
            saved_files[f"optimized_{model_name}"] = str(filepath)
            logger.info(f"Saved optimized {model_name} to {filepath}")

        # Save ensemble
        ensemble_filename = f"ensemble_{version}.pkl"
        ensemble_filepath = base_path / ensemble_filename
        joblib.dump(ensemble, ensemble_filepath)
        saved_files["ensemble"] = str(ensemble_filepath)
        logger.info(f"Saved ensemble to {ensemble_filepath}")

        # Save optimization history
        history_filename = f"optimization_history_{version}.pkl"
        history_filepath = base_path / history_filename
        joblib.dump(self.optimization_history, history_filepath)
        saved_files["optimization_history"] = str(history_filepath)
        logger.info(f"Saved optimization history to {history_filepath}")

        # Save Optuna studies
        studies_filename = f"optuna_studies_{version}.pkl"
        studies_filepath = base_path / studies_filename
        joblib.dump(self.studies, studies_filepath)
        saved_files["optuna_studies"] = str(studies_filepath)
        logger.info(f"Saved Optuna studies to {studies_filepath}")

        return saved_files

    def load_models(self, version: str = "v2", base_path: str = "models/trained_models") -> Tuple[Dict, VotingRegressor]:
        """
        Load optimized models and ensemble.

        Args:
            version: Version suffix of saved models
            base_path: Base directory containing saved models

        Returns:
            Tuple of (optimized_models_dict, ensemble_model)
        """
        base_path = Path(base_path)

        # Load individual models
        models = {}
        for model_type in ['random_forest', 'gradient_boosting']:
            filename = f"optimized_{model_type}_{version}.pkl"
            filepath = base_path / filename

            if filepath.exists():
                models[model_type] = joblib.load(filepath)
                logger.info(f"Loaded optimized {model_type} from {filepath}")

        # Load ensemble
        ensemble_filename = f"ensemble_{version}.pkl"
        ensemble_filepath = base_path / ensemble_filename

        if ensemble_filepath.exists():
            ensemble = joblib.load(ensemble_filepath)
            logger.info(f"Loaded ensemble from {ensemble_filepath}")
        else:
            ensemble = None
            logger.warning(f"Ensemble file not found: {ensemble_filepath}")

        # Load optimization history
        history_filename = f"optimization_history_{version}.pkl"
        history_filepath = base_path / history_filename

        if history_filepath.exists():
            self.optimization_history = joblib.load(history_filepath)
            logger.info(f"Loaded optimization history from {history_filepath}")

        return models, ensemble

    def generate_optimization_report(self) -> Dict:
        """
        Generate comprehensive optimization report.

        Returns:
            Dictionary containing optimization results and analysis
        """
        report = {
            'optimization_summary': {},
            'model_performances': {},
            'best_hyperparameters': {},
            'ensemble_info': {},
            'improvement_analysis': {}
        }

        # Model performances
        if hasattr(self, 'optimization_history') and self.optimization_history:
            report['model_performances'] = self.optimization_history.get('model_performances', {})
            report['ensemble_info']['weights'] = self.optimization_history.get('ensemble_weights', [])
            report['best_hyperparameters'] = self.optimization_history.get('studies', {})

        # Study information
        for model_type, study in self.studies.items():
            report['optimization_summary'][model_type] = {
                'n_trials': len(study.trials),
                'best_value': study.best_value,
                'best_params': study.best_params,
                'optimization_directions': study.directions
            }

        logger.info("Optimization report generated successfully")
        return report


def main():
    """
    Main function for running hyperparameter optimization.

    This function loads the data, runs the complete optimization workflow,
    and saves the results.
    """
    logger.info("Starting hyperparameter optimization workflow")

    try:
        # Load preprocessed data
        data_path = "data/processed/features.parquet"
        logger.info(f"Loading data from {data_path}")

        df = pd.read_parquet(data_path)
        logger.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        # Load feature configuration
        with open("models/model_artifacts/feature_columns.pkl", "rb") as f:
            feature_columns = joblib.load(f)

        # Prepare features and target
        X = df[feature_columns].copy()
        y = df['price_usd'].copy()

        # Log transform target (as done in baseline models)
        y_log = np.log1p(y)

        logger.info(f"Features: {len(feature_columns)} columns")
        logger.info(f"Target: price_usd (log-transformed)")

        # Initialize optimizer
        optimizer = HyperparameterOptimizer()

        # Run complete optimization and ensemble creation
        optimized_models, ensemble = optimizer.optimize_and_ensemble(
            X, y_log,
            model_types=['random_forest', 'gradient_boosting']
        )

        # Save models
        saved_files = optimizer.save_models(optimized_models, ensemble, version="v2")

        # Generate and save report
        report = optimizer.generate_optimization_report()

        # Save report
        report_path = "reports/optimization_report.pkl"
        Path("reports").mkdir(exist_ok=True)
        joblib.dump(report, report_path)
        logger.info(f"Optimization report saved to {report_path}")

        # Log summary
        logger.info("=== OPTIMIZATION SUMMARY ===")
        for model_type, performance in report['model_performances'].items():
            logger.info(f"{model_type}: {performance:.4f}% MAPE")

        logger.info(f"Saved models: {list(saved_files.keys())}")
        logger.info("Hyperparameter optimization completed successfully!")

    except Exception as e:
        logger.error(f"Optimization workflow failed: {e}")
        raise


if __name__ == "__main__":
    main()