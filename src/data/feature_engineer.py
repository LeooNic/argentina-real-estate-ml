"""
Feature engineering pipeline for real estate price prediction.
Creates comprehensive feature set from clean property data.
"""

import os
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from rich.console import Console
from rich.progress import Progress, TimeElapsedColumn, MofNCompleteColumn

# Import our custom utilities
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.geocoding import fill_missing_coordinates, validate_coordinates
from utils.geospatial_enrichment import GeospatialEnricher, get_argentina_bbox

# Setup logging and console
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()


class PropertyFeatureEngineeer:
    """Comprehensive feature engineering for real estate data."""

    def __init__(self, cache_dir: str = "data/cache"):
        """Initialize the feature engineer.

        Args:
            cache_dir: Directory for caching intermediate results
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.feature_columns = []
        self.encoders = {}
        self.scaler = None
        self.geospatial_enricher = GeospatialEnricher(cache_dir)

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features from date columns.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with temporal features added
        """
        result_df = df.copy()

        # Parse dates if not already datetime
        date_columns = ['start_date', 'end_date', 'created_on']
        for col in date_columns:
            if col in result_df.columns:
                if not pd.api.types.is_datetime64_any_dtype(result_df[col]):
                    result_df[col] = pd.to_datetime(result_df[col], errors='coerce')

        # Use start_date as primary publication date, fallback to created_on
        if 'start_date' in result_df.columns:
            pub_date = result_df['start_date'].fillna(result_df.get('created_on'))
        else:
            pub_date = result_df.get('created_on')

        if pub_date is not None:
            # Extract temporal features
            result_df['publish_year'] = pub_date.dt.year
            result_df['publish_month'] = pub_date.dt.month

            # Create cyclical encoding for month (seasonality)
            result_df['month_sin'] = np.sin(2 * np.pi * result_df['publish_month'] / 12)
            result_df['month_cos'] = np.cos(2 * np.pi * result_df['publish_month'] / 12)

            console.print("Created temporal features: publish_year, publish_month, month_sin, month_cos")
        else:
            console.print("Warning: No date columns found for temporal features")

        return result_df

    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived numerical features.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with derived features added
        """
        result_df = df.copy()

        # Rooms per bathroom ratio
        if 'rooms' in result_df.columns and 'bathrooms' in result_df.columns:
            result_df['rooms_per_bath'] = (
                result_df['rooms'] / result_df['bathrooms'].replace(0, np.nan)
            )

        # Surface ratio (covered/total)
        if 'surface_covered' in result_df.columns and 'surface_total' in result_df.columns:
            result_df['surface_ratio'] = (
                result_df['surface_covered'] / result_df['surface_total'].replace(0, np.nan)
            )

        # Price per room (for rent properties)
        if 'price_usd' in result_df.columns and 'rooms' in result_df.columns:
            result_df['price_per_room'] = (
                result_df['price_usd'] / result_df['rooms'].replace(0, np.nan)
            )

        # Bathroom density (bathrooms per area)
        if 'bathrooms' in result_df.columns and 'surface_total' in result_df.columns:
            result_df['bathroom_density'] = (
                result_df['bathrooms'] / result_df['surface_total'].replace(0, np.nan)
            )

        console.print("Created derived features: rooms_per_bath, surface_ratio, price_per_room, bathroom_density")
        return result_df

    def create_location_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create location-based categorical features.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with location features added
        """
        result_df = df.copy()

        # Create neighborhood feature from available location columns
        location_cols = [col for col in ['l1', 'l2', 'l3', 'l4', 'l5', 'l6'] if col in result_df.columns]

        if location_cols:
            # Use the most specific non-null location
            result_df['neighborhood'] = None

            for _, row in result_df.iterrows():
                for col in reversed(location_cols):  # Start from most specific
                    if pd.notna(row[col]) and str(row[col]).strip():
                        result_df.loc[row.name, 'neighborhood'] = str(row[col]).strip()
                        break

            # Fill missing neighborhoods with 'Unknown'
            result_df['neighborhood'] = result_df['neighborhood'].fillna('Unknown')

            console.print(f"Created neighborhood feature from {location_cols}")
            console.print(f"Found {result_df['neighborhood'].nunique()} unique neighborhoods")

        return result_df

    def encode_categorical_features(self, df: pd.DataFrame,
                                  fit: bool = True) -> pd.DataFrame:
        """Encode categorical features using various strategies.

        Args:
            df: Input DataFrame
            fit: Whether to fit encoders or use existing ones

        Returns:
            DataFrame with encoded categorical features
        """
        result_df = df.copy()

        # Define categorical columns and their encoding strategies
        categorical_configs = {
            'property_type': 'onehot',
            'operation_type': 'onehot',
            'neighborhood': 'target',  # Target encoding for high cardinality
        }

        for col, encoding_type in categorical_configs.items():
            if col not in result_df.columns:
                continue

            if encoding_type == 'onehot':
                self._apply_onehot_encoding(result_df, col, fit)
            elif encoding_type == 'target':
                self._apply_target_encoding(result_df, col, fit)

        return result_df

    def _apply_onehot_encoding(self, df: pd.DataFrame, column: str, fit: bool):
        """Apply one-hot encoding to a categorical column."""
        if fit:
            # Get unique values and create encoder
            unique_values = df[column].fillna('missing').unique()
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoder.fit(unique_values.reshape(-1, 1))
            self.encoders[f'{column}_onehot'] = encoder

            # Get feature names
            feature_names = [f'{column}_{val}' for val in encoder.categories_[0]]
            self.encoders[f'{column}_onehot_features'] = feature_names
        else:
            encoder = self.encoders[f'{column}_onehot']
            feature_names = self.encoders[f'{column}_onehot_features']

        # Transform the data
        filled_data = df[column].fillna('missing').values.reshape(-1, 1)
        encoded_data = encoder.transform(filled_data)

        # Add encoded columns to dataframe
        for i, feature_name in enumerate(feature_names):
            df[feature_name] = encoded_data[:, i]

        console.print(f"One-hot encoded {column} into {len(feature_names)} features")

    def _apply_target_encoding(self, df: pd.DataFrame, column: str, fit: bool):
        """Apply target encoding to a high-cardinality categorical column."""
        if 'price_usd' not in df.columns:
            console.print(f"Warning: Cannot apply target encoding to {column} - no target variable")
            return

        if fit:
            # Calculate mean target value for each category
            target_means = df.groupby(column)['price_usd'].mean()
            overall_mean = df['price_usd'].mean()

            # Store encoder
            self.encoders[f'{column}_target'] = {
                'target_means': target_means,
                'overall_mean': overall_mean
            }
        else:
            encoder_data = self.encoders[f'{column}_target']
            target_means = encoder_data['target_means']
            overall_mean = encoder_data['overall_mean']

        # Apply encoding with fallback to overall mean
        encoded_col = f'{column}_encoded'
        df[encoded_col] = df[column].map(target_means).fillna(overall_mean)

        console.print(f"Target encoded {column} to {encoded_col}")

    def add_geospatial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add geospatial features using OSM data.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with geospatial features added
        """
        console.print("Starting geospatial feature enrichment...")

        # First, fill missing coordinates if needed
        missing_coords = df['lat'].isna() | df['lon'].isna()
        if missing_coords.sum() > 0:
            console.print(f"Attempting to fill {missing_coords.sum()} missing coordinates...")
            df = fill_missing_coordinates(df)

        # Fix coordinate swap issue first (it appears lat/lon are swapped)
        coords_swapped = (
            (df['lat'] < -55.0) | (df['lat'] > -21.0) |  # lat out of Argentina bounds
            (df['lon'] < -73.5) | (df['lon'] > -53.0)    # lon out of Argentina bounds
        ) & df['lat'].notna() & df['lon'].notna()

        if coords_swapped.sum() > len(df) * 0.5:  # More than 50% are "invalid"
            console.print("Detected coordinate swap issue - swapping lat and lon columns")
            df['lat'], df['lon'] = df['lon'].copy(), df['lat'].copy()

        # Validate coordinates
        df = validate_coordinates(df)

        # Enrich with POI features for Argentina
        # Use Argentina bounding box to limit POI extraction
        bbox = get_argentina_bbox()
        df = self.geospatial_enricher.enrich_with_pois(
            df,
            area_name="Argentina",
            bbox=bbox
        )

        console.print("Geospatial feature enrichment completed!")
        return df

    def create_feature_pipeline(self) -> ColumnTransformer:
        """Create a sklearn pipeline for feature preprocessing.

        Returns:
            ColumnTransformer pipeline
        """
        # Define feature groups
        numeric_features = [
            'surface_total', 'surface_covered', 'rooms', 'bedrooms', 'bathrooms',
            'lat', 'lon', 'publish_year', 'publish_month', 'month_sin', 'month_cos',
            'rooms_per_bath', 'surface_ratio', 'price_per_room', 'bathroom_density'
        ]

        # Add geospatial distance features
        geospatial_features = [
            'dist_metro_min', 'dist_train_min', 'dist_hospitals_min',
            'dist_parks_min', 'dist_schools_min',
            'poi_parks_density', 'poi_schools_density'
        ]

        all_numeric = numeric_features + geospatial_features

        # Categorical features (after encoding)
        categorical_features = []

        # Add one-hot encoded features
        for col in ['property_type', 'operation_type']:
            if f'{col}_onehot_features' in self.encoders:
                categorical_features.extend(self.encoders[f'{col}_onehot_features'])

        # Add target encoded features
        for col in ['neighborhood']:
            categorical_features.append(f'{col}_encoded')

        # Create preprocessing pipeline
        numeric_transformer = StandardScaler()

        # Combine all features
        all_features = []
        transformers = []

        if all_numeric:
            transformers.append(('num', numeric_transformer, all_numeric))
            all_features.extend(all_numeric)

        if categorical_features:
            transformers.append(('cat', 'passthrough', categorical_features))
            all_features.extend(categorical_features)

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )

        self.feature_columns = all_features
        console.print(f"Created feature pipeline with {len(all_features)} features")

        return preprocessor

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the complete feature engineering pipeline.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with all engineered features
        """
        console.print("Starting comprehensive feature engineering...")

        result_df = df.copy()

        # Step 1: Create temporal features
        result_df = self.create_temporal_features(result_df)

        # Step 2: Create derived numerical features
        result_df = self.create_derived_features(result_df)

        # Step 3: Create location features
        result_df = self.create_location_features(result_df)

        # Step 4: Encode categorical features
        result_df = self.encode_categorical_features(result_df, fit=True)

        # Step 5: Add geospatial features
        result_df = self.add_geospatial_features(result_df)

        # Step 6: Create preprocessing pipeline
        self.scaler = self.create_feature_pipeline()

        # Step 7: Apply final preprocessing (optional - for ML-ready data)
        # This would scale features but we'll keep original values for interpretability

        console.print(f"Feature engineering completed! Dataset shape: {result_df.shape}")

        # Log feature summary
        self._log_feature_summary(result_df)

        return result_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted encoders.

        Args:
            df: Input DataFrame

        Returns:
            Transformed DataFrame
        """
        console.print("Transforming data with fitted pipeline...")

        result_df = df.copy()

        # Apply all transformations using existing encoders
        result_df = self.create_temporal_features(result_df)
        result_df = self.create_derived_features(result_df)
        result_df = self.create_location_features(result_df)
        result_df = self.encode_categorical_features(result_df, fit=False)
        result_df = self.add_geospatial_features(result_df)

        return result_df

    def _log_feature_summary(self, df: pd.DataFrame):
        """Log summary of created features."""
        feature_counts = {
            'Original numeric': ['surface_total', 'surface_covered', 'rooms', 'bedrooms', 'bathrooms', 'lat', 'lon'],
            'Temporal': ['publish_year', 'publish_month', 'month_sin', 'month_cos'],
            'Derived': ['rooms_per_bath', 'surface_ratio', 'price_per_room', 'bathroom_density'],
            'Geospatial distances': ['dist_metro_min', 'dist_train_min', 'dist_hospitals_min', 'dist_parks_min', 'dist_schools_min'],
            'Geospatial density': ['poi_parks_density', 'poi_schools_density'],
            'Categorical encoded': []
        }

        # Count categorical features
        for col in ['property_type', 'operation_type']:
            if f'{col}_onehot_features' in self.encoders:
                feature_counts['Categorical encoded'].extend(self.encoders[f'{col}_onehot_features'])

        for col in ['neighborhood']:
            if f'{col}_encoded' in df.columns:
                feature_counts['Categorical encoded'].append(f'{col}_encoded')

        # Log summary
        total_features = 0
        for category, features in feature_counts.items():
            existing_features = [f for f in features if f in df.columns]
            if existing_features:
                console.print(f"{category}: {len(existing_features)} features")
                total_features += len(existing_features)

        console.print(f"Total engineered features: {total_features}")

    def save_artifacts(self, output_dir: str):
        """Save feature engineering artifacts.

        Args:
            output_dir: Directory to save artifacts
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save feature columns
        with open(output_path / 'feature_columns.pkl', 'wb') as f:
            pickle.dump(self.feature_columns, f)

        # Save encoders
        with open(output_path / 'encoders.pkl', 'wb') as f:
            pickle.dump(self.encoders, f)

        # Save scaler
        if self.scaler is not None:
            with open(output_path / 'scaler.pkl', 'wb') as f:
                pickle.dump(self.scaler, f)

        console.print(f"Saved feature engineering artifacts to {output_dir}")

    def load_artifacts(self, input_dir: str):
        """Load feature engineering artifacts.

        Args:
            input_dir: Directory containing artifacts
        """
        input_path = Path(input_dir)

        # Load feature columns
        if (input_path / 'feature_columns.pkl').exists():
            with open(input_path / 'feature_columns.pkl', 'rb') as f:
                self.feature_columns = pickle.load(f)

        # Load encoders
        if (input_path / 'encoders.pkl').exists():
            with open(input_path / 'encoders.pkl', 'rb') as f:
                self.encoders = pickle.load(f)

        # Load scaler
        if (input_path / 'scaler.pkl').exists():
            with open(input_path / 'scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)

        console.print(f"Loaded feature engineering artifacts from {input_dir}")


def run_feature_engineering(input_file: str, output_file: str, artifacts_dir: str):
    """Run the complete feature engineering pipeline.

    Args:
        input_file: Path to input parquet file
        output_file: Path to output parquet file
        artifacts_dir: Directory to save artifacts
    """
    console.print("=== Real Estate Feature Engineering Pipeline ===")

    # Load clean data
    console.print(f"Loading data from {input_file}...")
    df = pd.read_parquet(input_file)
    console.print(f"Loaded {len(df)} records")

    # Initialize feature engineer
    feature_engineer = PropertyFeatureEngineeer()

    # Run feature engineering
    features_df = feature_engineer.fit_transform(df)

    # Save results
    console.print(f"Saving features to {output_file}...")
    features_df.to_parquet(output_file, compression='snappy')

    # Save artifacts
    feature_engineer.save_artifacts(artifacts_dir)

    console.print("Feature engineering pipeline completed successfully!")
    return features_df


if __name__ == "__main__":
    # Run feature engineering pipeline
    input_file = "data/processed/clean.parquet"
    output_file = "data/processed/features.parquet"
    artifacts_dir = "models/model_artifacts"

    features_df = run_feature_engineering(input_file, output_file, artifacts_dir)