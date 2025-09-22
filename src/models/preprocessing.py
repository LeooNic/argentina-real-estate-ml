"""
Preprocessing pipeline for real estate price prediction models.

This module provides comprehensive preprocessing pipelines using sklearn's
ColumnTransformer for handling numeric and categorical features.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    OneHotEncoder,
    LabelEncoder,
    PowerTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealEstatePreprocessor:
    """
    Comprehensive preprocessing pipeline for real estate data.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the preprocessor.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.preprocessor = None
        self.feature_names = None
        self.numeric_features = None
        self.categorical_features = None
        self.target_transformer = None

    def identify_feature_types(
        self,
        df: pd.DataFrame,
        exclude_cols: List[str] = None
    ) -> Tuple[List[str], List[str]]:
        """
        Automatically identify numeric and categorical features.

        Args:
            df: Input dataframe
            exclude_cols: Columns to exclude from features

        Returns:
            Tuple of (numeric_features, categorical_features)
        """
        if exclude_cols is None:
            exclude_cols = [
                'id', 'ad_type', 'start_date', 'end_date', 'created_on',
                'currency', 'price_period', 'title', 'description',
                'price', 'price_usd',  # Exclude target variables
                'l1', 'l2', 'l3', 'l4', 'l5', 'l6'  # Exclude location text
            ]

        # Get all columns except excluded ones
        available_cols = [col for col in df.columns if col not in exclude_cols]

        # Identify numeric features
        numeric_features = []
        categorical_features = []

        for col in available_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Skip ID-like columns and binary encoded columns for categorical treatment
                if not col.startswith(('property_type_', 'operation_type_')):
                    numeric_features.append(col)
                else:
                    # These are already encoded categorical features
                    numeric_features.append(col)
            else:
                # True categorical features (non-numeric)
                if df[col].nunique() < 50:  # Reasonable number of categories
                    categorical_features.append(col)

        logger.info(f"Identified {len(numeric_features)} numeric features")
        logger.info(f"Identified {len(categorical_features)} categorical features")

        return numeric_features, categorical_features

    def create_numeric_pipeline(
        self,
        scaler_type: str = 'standard',
        handle_outliers: bool = False,
        power_transform: bool = False
    ) -> Pipeline:
        """
        Create pipeline for numeric features.

        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
            handle_outliers: Whether to apply outlier handling
            power_transform: Whether to apply power transformation

        Returns:
            Pipeline for numeric features
        """
        steps = []

        # Imputation
        steps.append(('imputer', SimpleImputer(strategy='median')))

        # Power transformation for skewed features
        if power_transform:
            steps.append(('power', PowerTransformer(method='yeo-johnson')))

        # Scaling
        if scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler_type: {scaler_type}")

        steps.append(('scaler', scaler))

        pipeline = Pipeline(steps)
        logger.info(f"Numeric pipeline created with {scaler_type} scaler")

        return pipeline

    def create_categorical_pipeline(
        self,
        encoding_type: str = 'onehot',
        handle_unknown: str = 'ignore',
        drop_first: bool = False
    ) -> Pipeline:
        """
        Create pipeline for categorical features.

        Args:
            encoding_type: Type of encoding ('onehot', 'label')
            handle_unknown: How to handle unknown categories
            drop_first: Whether to drop first category in one-hot encoding

        Returns:
            Pipeline for categorical features
        """
        steps = []

        # Imputation
        steps.append(('imputer', SimpleImputer(strategy='constant', fill_value='missing')))

        # Encoding
        if encoding_type == 'onehot':
            encoder = OneHotEncoder(
                handle_unknown=handle_unknown,
                drop='first' if drop_first else None,
                sparse_output=False
            )
            steps.append(('encoder', encoder))
        elif encoding_type == 'label':
            # Note: LabelEncoder doesn't handle unknown categories well
            encoder = LabelEncoder()
            steps.append(('encoder', encoder))
        else:
            raise ValueError(f"Unknown encoding_type: {encoding_type}")

        pipeline = Pipeline(steps)
        logger.info(f"Categorical pipeline created with {encoding_type} encoding")

        return pipeline

    def create_preprocessor(
        self,
        numeric_features: List[str],
        categorical_features: List[str],
        numeric_scaler: str = 'standard',
        categorical_encoding: str = 'onehot',
        power_transform_numeric: bool = False
    ) -> ColumnTransformer:
        """
        Create complete preprocessing pipeline.

        Args:
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
            numeric_scaler: Scaler for numeric features
            categorical_encoding: Encoding for categorical features
            power_transform_numeric: Apply power transformation to numeric features

        Returns:
            ColumnTransformer with complete preprocessing pipeline
        """
        transformers = []

        # Numeric features pipeline
        if numeric_features:
            numeric_pipeline = self.create_numeric_pipeline(
                scaler_type=numeric_scaler,
                power_transform=power_transform_numeric
            )
            transformers.append(('numeric', numeric_pipeline, numeric_features))

        # Categorical features pipeline
        if categorical_features:
            categorical_pipeline = self.create_categorical_pipeline(
                encoding_type=categorical_encoding
            )
            transformers.append(('categorical', categorical_pipeline, categorical_features))

        if not transformers:
            raise ValueError("No features provided for preprocessing")

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop',  # Drop any remaining columns
            sparse_threshold=0  # Return dense array
        )

        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

        logger.info(f"Preprocessor created with {len(transformers)} transformers")
        return preprocessor

    def fit_preprocessor(
        self,
        X: pd.DataFrame,
        exclude_cols: List[str] = None,
        **kwargs
    ) -> ColumnTransformer:
        """
        Fit preprocessing pipeline to training data.

        Args:
            X: Training features
            exclude_cols: Columns to exclude
            **kwargs: Additional arguments for create_preprocessor

        Returns:
            Fitted ColumnTransformer
        """
        # Identify feature types
        numeric_features, categorical_features = self.identify_feature_types(
            X, exclude_cols=exclude_cols
        )

        # Create preprocessor
        self.preprocessor = self.create_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            **kwargs
        )

        # Fit preprocessor
        logger.info("Fitting preprocessor to training data...")
        self.preprocessor.fit(X)

        # Store feature names for later use
        self.feature_names = self._get_feature_names()

        logger.info(f"Preprocessor fitted successfully. Output features: {len(self.feature_names)}")
        return self.preprocessor

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted preprocessor.

        Args:
            X: Data to transform

        Returns:
            Transformed feature matrix
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_preprocessor first.")

        return self.preprocessor.transform(X)

    def fit_transform(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """
        Fit preprocessor and transform data in one step.

        Args:
            X: Training data
            **kwargs: Additional arguments for fit_preprocessor

        Returns:
            Transformed feature matrix
        """
        self.fit_preprocessor(X, **kwargs)
        return self.transform(X)

    def _get_feature_names(self) -> List[str]:
        """
        Get feature names after preprocessing.

        Returns:
            List of feature names
        """
        feature_names = []

        for name, transformer, features in self.preprocessor.transformers_:
            if name == 'numeric':
                # Numeric features keep their original names
                feature_names.extend(features)
            elif name == 'categorical':
                # One-hot encoded features get new names
                if hasattr(transformer.named_steps['encoder'], 'get_feature_names_out'):
                    # For newer sklearn versions
                    encoded_names = transformer.named_steps['encoder'].get_feature_names_out(features)
                    feature_names.extend(encoded_names)
                else:
                    # Fallback for older versions
                    for feature in features:
                        n_categories = len(transformer.named_steps['encoder'].categories_[features.index(feature)])
                        for i in range(n_categories):
                            feature_names.append(f"{feature}_{i}")

        return feature_names

    def create_target_transformer(
        self,
        transform_type: str = 'log'
    ) -> Optional[PowerTransformer]:
        """
        Create transformer for target variable.

        Args:
            transform_type: Type of transformation ('log', 'box-cox', 'yeo-johnson')

        Returns:
            Target transformer or None if no transformation
        """
        if transform_type == 'log':
            # Manual log transformation (handled in feature preparation)
            self.target_transformer = None
            return None
        elif transform_type in ['box-cox', 'yeo-johnson']:
            self.target_transformer = PowerTransformer(method=transform_type)
            return self.target_transformer
        else:
            self.target_transformer = None
            return None

    def save_preprocessor(self, save_dir: str = "models/model_artifacts") -> None:
        """
        Save fitted preprocessor to disk.

        Args:
            save_dir: Directory to save preprocessor
        """
        if self.preprocessor is None:
            logger.warning("No preprocessor to save")
            return

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save preprocessor
        preprocessor_file = save_path / "preprocessor_v1.pkl"
        joblib.dump(self.preprocessor, preprocessor_file)

        # Save feature names
        feature_names_file = save_path / "feature_names_v1.pkl"
        joblib.dump(self.feature_names, feature_names_file)

        # Save feature type information
        feature_info = {
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features
        }
        feature_info_file = save_path / "feature_info_v1.pkl"
        joblib.dump(feature_info, feature_info_file)

        # Save target transformer if exists
        if self.target_transformer is not None:
            target_transformer_file = save_path / "target_transformer_v1.pkl"
            joblib.dump(self.target_transformer, target_transformer_file)

        logger.info(f"Preprocessor saved to {save_dir}")

    def load_preprocessor(self, load_dir: str = "models/model_artifacts") -> None:
        """
        Load fitted preprocessor from disk.

        Args:
            load_dir: Directory to load preprocessor from
        """
        load_path = Path(load_dir)

        # Load preprocessor
        preprocessor_file = load_path / "preprocessor_v1.pkl"
        if preprocessor_file.exists():
            self.preprocessor = joblib.load(preprocessor_file)

        # Load feature names
        feature_names_file = load_path / "feature_names_v1.pkl"
        if feature_names_file.exists():
            self.feature_names = joblib.load(feature_names_file)

        # Load feature type information
        feature_info_file = load_path / "feature_info_v1.pkl"
        if feature_info_file.exists():
            feature_info = joblib.load(feature_info_file)
            self.numeric_features = feature_info['numeric_features']
            self.categorical_features = feature_info['categorical_features']

        # Load target transformer if exists
        target_transformer_file = load_path / "target_transformer_v1.pkl"
        if target_transformer_file.exists():
            self.target_transformer = joblib.load(target_transformer_file)

        logger.info(f"Preprocessor loaded from {load_dir}")


def create_simple_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str] = None
) -> ColumnTransformer:
    """
    Create a simple preprocessor for quick baseline models.

    Args:
        numeric_features: List of numeric feature names
        categorical_features: List of categorical feature names

    Returns:
        Simple ColumnTransformer
    """
    transformers = [
        ('numeric', StandardScaler(), numeric_features)
    ]

    if categorical_features:
        transformers.append(
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder='drop',
        sparse_threshold=0
    )


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification
    import pandas as pd

    # Create sample data with mixed types
    X_numeric, _ = make_classification(n_samples=1000, n_features=10, random_state=42)
    X_categorical = pd.DataFrame({
        'category_1': np.random.choice(['A', 'B', 'C'], 1000),
        'category_2': np.random.choice(['X', 'Y'], 1000)
    })

    X = pd.concat([
        pd.DataFrame(X_numeric, columns=[f'num_{i}' for i in range(10)]),
        X_categorical
    ], axis=1)

    # Initialize preprocessor
    preprocessor = RealEstatePreprocessor(random_state=42)

    # Fit and transform
    X_transformed = preprocessor.fit_transform(X)

    print(f"Original shape: {X.shape}")
    print(f"Transformed shape: {X_transformed.shape}")
    print(f"Feature names: {preprocessor.feature_names}")
    print(f"Numeric features: {preprocessor.numeric_features}")
    print(f"Categorical features: {preprocessor.categorical_features}")