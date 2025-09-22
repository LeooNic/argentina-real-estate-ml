"""
Cross-validation strategies for the real estate price prediction project.

This module implements various cross-validation strategies to prevent data leakage
and ensure robust model evaluation in the real estate domain.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Generator, List, Optional
from sklearn.model_selection import (
    train_test_split,
    GroupKFold,
    TimeSeriesSplit,
    StratifiedKFold
)
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealEstateDataSplitter:
    """
    Handles data splitting strategies for real estate data to prevent geographic
    and temporal data leakage.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the data splitter.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state

    def create_stratified_split(
        self,
        df: pd.DataFrame,
        target_col: str = 'price_usd',
        test_size: float = 0.2,
        val_size: float = 0.15,
        stratify_cols: List[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create stratified train/validation/test splits.

        Args:
            df: Input dataframe
            target_col: Target variable column name
            test_size: Proportion for test set
            val_size: Proportion for validation set (from remaining data)
            stratify_cols: Columns to use for stratification

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if stratify_cols is None:
            stratify_cols = ['property_type', 'operation_type']

        # Create stratification variable by combining categorical columns
        stratify_var = df[stratify_cols].apply(
            lambda x: '_'.join(x.astype(str)), axis=1
        )

        # First split: separate test set
        train_val_df, test_df, _, _ = train_test_split(
            df, stratify_var,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_var
        )

        # Second split: separate train and validation
        stratify_var_train_val = train_val_df[stratify_cols].apply(
            lambda x: '_'.join(x.astype(str)), axis=1
        )

        train_df, val_df, _, _ = train_test_split(
            train_val_df, stratify_var_train_val,
            test_size=val_size,
            random_state=self.random_state,
            stratify=stratify_var_train_val
        )

        logger.info(f"Data split completed:")
        logger.info(f"  Train: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
        logger.info(f"  Validation: {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
        logger.info(f"  Test: {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")

        return train_df, val_df, test_df

    def create_geographic_split(
        self,
        df: pd.DataFrame,
        group_col: str = 'neighborhood',
        n_splits: int = 5
    ) -> GroupKFold:
        """
        Create GroupKFold cross-validation split by geographic regions.

        Args:
            df: Input dataframe
            group_col: Column to use for grouping (e.g., neighborhood)
            n_splits: Number of CV splits

        Returns:
            GroupKFold object ready for splitting
        """
        # Handle missing neighborhoods
        groups = df[group_col].fillna('unknown')

        gkf = GroupKFold(n_splits=n_splits)

        logger.info(f"Geographic GroupKFold created:")
        logger.info(f"  Splits: {n_splits}")
        logger.info(f"  Unique groups: {groups.nunique()}")
        logger.info(f"  Group column: {group_col}")

        return gkf, groups

    def create_temporal_split(
        self,
        df: pd.DataFrame,
        date_col: str = 'created_on',
        n_splits: int = 5
    ) -> TimeSeriesSplit:
        """
        Create time-based cross-validation split for temporal validation.

        Args:
            df: Input dataframe
            date_col: Date column for temporal ordering
            n_splits: Number of temporal splits

        Returns:
            TimeSeriesSplit object and sorted indices
        """
        # Convert date column to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            dates = pd.to_datetime(df[date_col])
        else:
            dates = df[date_col]

        # Sort by date to ensure temporal order
        sorted_indices = dates.argsort()

        tscv = TimeSeriesSplit(n_splits=n_splits)

        logger.info(f"Temporal TimeSeriesSplit created:")
        logger.info(f"  Splits: {n_splits}")
        logger.info(f"  Date range: {dates.min()} to {dates.max()}")
        logger.info(f"  Date column: {date_col}")

        return tscv, sorted_indices

    def train_test_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        stratify_column: str = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple train-test split compatible with the optimization script.

        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion for test set
            stratify_column: Column name for stratification (if exists in X)

        Returns:
            Tuple of (train_indices, test_indices)
        """
        # Check if stratify column exists and create stratification variable
        stratify = None
        if stratify_column and stratify_column in X.columns:
            stratify = X[stratify_column]
            logger.info(f"Using {stratify_column} for stratification")

        # Create train-test split
        train_indices, test_indices = train_test_split(
            np.arange(len(X)),
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify
        )

        logger.info(f"Train-test split completed:")
        logger.info(f"  Train: {len(train_indices):,} samples ({len(train_indices)/len(X)*100:.1f}%)")
        logger.info(f"  Test: {len(test_indices):,} samples ({len(test_indices)/len(X)*100:.1f}%)")

        return train_indices, test_indices


class CrossValidationEvaluator:
    """
    Performs cross-validation evaluation with different splitting strategies.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the cross-validation evaluator.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.splitter = RealEstateDataSplitter(random_state)

    def evaluate_with_geographic_cv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model,
        scorer,
        group_col: str = 'neighborhood',
        n_splits: int = 5
    ) -> dict:
        """
        Evaluate model using geographic cross-validation.

        Args:
            X: Feature matrix
            y: Target variable
            model: Sklearn-compatible model
            scorer: Scoring function
            group_col: Column for geographic grouping
            n_splits: Number of CV folds

        Returns:
            Dictionary with CV results
        """
        from sklearn.model_selection import cross_validate

        # Prepare geographic groups
        gkf, groups = self.splitter.create_geographic_split(
            pd.concat([X, y], axis=1),
            group_col=group_col,
            n_splits=n_splits
        )

        # Perform cross-validation
        cv_results = cross_validate(
            model, X, y,
            cv=gkf.split(X, y, groups=groups),
            scoring=scorer,
            return_train_score=True,
            n_jobs=-1
        )

        results = {
            'test_scores': cv_results['test_score'],
            'train_scores': cv_results['train_score'],
            'test_mean': cv_results['test_score'].mean(),
            'test_std': cv_results['test_score'].std(),
            'train_mean': cv_results['train_score'].mean(),
            'train_std': cv_results['train_score'].std(),
            'cv_type': 'geographic',
            'n_splits': n_splits
        }

        logger.info(f"Geographic CV completed - Test score: {results['test_mean']:.4f} ± {results['test_std']:.4f}")

        return results

    def evaluate_with_temporal_cv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model,
        scorer,
        date_col: str = 'created_on',
        n_splits: int = 5
    ) -> dict:
        """
        Evaluate model using temporal cross-validation.

        Args:
            X: Feature matrix
            y: Target variable
            model: Sklearn-compatible model
            scorer: Scoring function
            date_col: Date column for temporal ordering
            n_splits: Number of temporal splits

        Returns:
            Dictionary with CV results
        """
        from sklearn.model_selection import cross_validate

        # Prepare temporal splits
        tscv, sorted_indices = self.splitter.create_temporal_split(
            pd.concat([X, y], axis=1),
            date_col=date_col,
            n_splits=n_splits
        )

        # Reorder data by temporal sequence
        X_sorted = X.iloc[sorted_indices]
        y_sorted = y.iloc[sorted_indices]

        # Perform cross-validation
        cv_results = cross_validate(
            model, X_sorted, y_sorted,
            cv=tscv,
            scoring=scorer,
            return_train_score=True,
            n_jobs=-1
        )

        results = {
            'test_scores': cv_results['test_score'],
            'train_scores': cv_results['train_score'],
            'test_mean': cv_results['test_score'].mean(),
            'test_std': cv_results['test_score'].std(),
            'train_mean': cv_results['train_score'].mean(),
            'train_std': cv_results['train_score'].std(),
            'cv_type': 'temporal',
            'n_splits': n_splits
        }

        logger.info(f"Temporal CV completed - Test score: {results['test_mean']:.4f} ± {results['test_std']:.4f}")

        return results


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str = 'price_usd',
    feature_cols: List[str] = None,
    log_transform_target: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target for modeling.

    Args:
        df: Input dataframe
        target_col: Target variable column name
        feature_cols: List of feature columns to use
        log_transform_target: Whether to apply log transformation to target

    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    if feature_cols is None:
        # Select numeric features (excluding non-feature columns)
        exclude_cols = [
            'id', 'ad_type', 'start_date', 'end_date', 'created_on',
            'currency', 'price_period', 'title', 'description',
            'property_type', 'operation_type', 'neighborhood',
            'price', target_col  # Exclude price and target
        ]

        feature_cols = [col for col in df.columns
                       if col not in exclude_cols and
                       pd.api.types.is_numeric_dtype(df[col])]

    # Prepare features
    X = df[feature_cols].copy()

    # Handle missing values for features
    X = X.fillna(X.median())

    # Prepare target
    y = df[target_col].copy()

    # Apply log transformation if requested
    if log_transform_target:
        y = np.log1p(y)
        logger.info(f"Applied log transformation to target variable")

    logger.info(f"Features prepared: {len(feature_cols)} columns")
    logger.info(f"Target prepared: {target_col} (log-transformed: {log_transform_target})")
    logger.info(f"Sample size: {len(X):,} rows")

    return X, y


if __name__ == "__main__":
    # Example usage
    import pandas as pd

    # Load data
    df = pd.read_parquet('../data/processed/features.parquet')

    # Initialize splitter
    splitter = RealEstateDataSplitter(random_state=42)

    # Create basic train/val/test split
    train_df, val_df, test_df = splitter.create_stratified_split(df)

    print(f"Split completed successfully:")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")