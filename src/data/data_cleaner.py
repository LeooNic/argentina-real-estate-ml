"""
Data cleaning module for real estate dataset.
Handles deduplication, outlier removal, currency normalization, and data standardization.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
import warnings
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataCleaner:
    """
    Comprehensive data cleaning for real estate dataset.

    Handles:
    - Duplicate removal with tolerance for coordinates and numerical values
    - Outlier detection and removal using statistical methods
    - Currency normalization to USD
    - Property and operation type standardization
    - Surface coherence validation
    - Price per square meter calculation
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataCleaner with configuration.

        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.cleaning_stats = {}

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from YAML file or use defaults."""
        default_config = {
            'data_filters': {
                'min_price_usd': 10000,
                'max_price_usd': 5000000,
                'min_surface_total': 20,
                'max_surface_total': 2000
            },
            'currency': {
                'target_currency': 'USD',
                'default_ars_to_usd': 0.001
            },
            'property_types': {
                'allowed': ['apartment', 'house', 'PH', 'office', 'commercial', 'land'],
                'default': 'apartment'
            },
            'operation_types': {
                'allowed': ['sale', 'rent'],
                'default': 'sale'
            },
            'duplicate_detection': {
                'coordinate_tolerance': 0.001,  # ~100m tolerance
                'surface_tolerance': 0.05,      # 5% tolerance
                'price_tolerance': 0.02         # 2% tolerance
            },
            'outlier_detection': {
                'method': 'iqr',  # 'zscore' or 'iqr'
                'zscore_threshold': 3.0,
                'iqr_multiplier': 1.5
            }
        }

        if config_path and Path(config_path).exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    file_config = yaml.safe_load(f)
                # Merge with defaults
                default_config.update(file_config)
                logger.info(f"Loaded configuration from {config_path}")
            except Exception as e:
                logger.warning(f"Error loading config file: {e}. Using defaults.")

        return default_config

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply comprehensive data cleaning pipeline.

        Args:
            df: Raw DataFrame to clean

        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning pipeline...")
        initial_rows = len(df)

        # Reset cleaning stats
        self.cleaning_stats = {
            'initial_rows': initial_rows,
            'steps': {}
        }

        # Create a copy to avoid modifying original
        df_clean = df.copy()

        # Step 1: Remove completely empty rows
        df_clean = self._remove_empty_rows(df_clean)

        # Step 2: Handle missing critical values
        df_clean = self._handle_missing_critical_values(df_clean)

        # Step 3: Normalize currency and convert to USD
        df_clean = self._normalize_currency(df_clean)

        # Step 4: Clean and standardize property types
        df_clean = self._clean_property_types(df_clean)

        # Step 5: Clean and standardize operation types
        df_clean = self._clean_operation_types(df_clean)

        # Step 6: Clean geographical coordinates
        df_clean = self._clean_coordinates(df_clean)

        # Step 7: Clean surface data and check coherence
        df_clean = self._clean_surface_data(df_clean)

        # Step 8: Remove duplicates
        df_clean = self._remove_duplicates(df_clean)

        # Step 9: Remove outliers
        df_clean = self._remove_outliers(df_clean)

        # Step 10: Calculate derived fields
        df_clean = self._calculate_derived_fields(df_clean)

        # Step 11: Final validation and filtering
        df_clean = self._apply_final_filters(df_clean)

        final_rows = len(df_clean)
        removed_rows = initial_rows - final_rows
        removal_rate = removed_rows / initial_rows * 100

        logger.info(f"Data cleaning completed:")
        logger.info(f"- Initial rows: {initial_rows:,}")
        logger.info(f"- Final rows: {final_rows:,}")
        logger.info(f"- Removed rows: {removed_rows:,} ({removal_rate:.1f}%)")

        self.cleaning_stats['final_rows'] = final_rows
        self.cleaning_stats['removed_rows'] = removed_rows
        self.cleaning_stats['removal_rate'] = removal_rate

        return df_clean

    def _remove_empty_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove completely empty rows."""
        initial_count = len(df)
        df = df.dropna(how='all')
        removed = initial_count - len(df)

        self.cleaning_stats['steps']['empty_rows_removed'] = removed
        if removed > 0:
            logger.info(f"Removed {removed:,} completely empty rows")

        return df

    def _handle_missing_critical_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows with missing critical values."""
        initial_count = len(df)

        # Critical columns that must have values
        critical_columns = ['price', 'lat', 'lon']

        for col in critical_columns:
            if col in df.columns:
                before = len(df)
                df = df.dropna(subset=[col])
                removed = before - len(df)
                if removed > 0:
                    logger.info(f"Removed {removed:,} rows with missing {col}")

        total_removed = initial_count - len(df)
        self.cleaning_stats['steps']['missing_critical_removed'] = total_removed

        return df

    def _normalize_currency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize currency to USD."""
        if 'currency' not in df.columns or 'price' not in df.columns:
            logger.warning("Currency or price column not found, skipping currency normalization")
            return df

        initial_count = len(df)

        # Create price_usd column
        df['price_usd'] = df['price'].copy()

        # Handle different currencies
        currency_stats = df['currency'].value_counts()
        logger.info(f"Currency distribution: {currency_stats.to_dict()}")

        # Convert ARS to USD if needed
        ars_to_usd = self.config['currency']['default_ars_to_usd']

        # Filter for USD only or convert ARS
        target_currency = self.config['currency']['target_currency']

        if target_currency == 'USD':
            # Option 1: Keep only USD prices
            usd_mask = df['currency'].str.upper() == 'USD'
            ars_mask = df['currency'].str.upper() == 'ARS'

            # Convert ARS to USD
            df.loc[ars_mask, 'price_usd'] = df.loc[ars_mask, 'price'] * ars_to_usd

            # Keep USD and converted ARS
            df = df[usd_mask | ars_mask].copy()

            # Update currency to USD for all
            df['currency'] = 'USD'

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['currency_filtered'] = removed

        if removed > 0:
            logger.info(f"Removed {removed:,} rows with unsupported currencies")

        logger.info(f"Currency normalization completed. Converted prices to USD.")

        return df

    def _clean_property_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize property types."""
        if 'property_type' not in df.columns:
            logger.warning("property_type column not found")
            return df

        initial_count = len(df)
        allowed_types = self.config['property_types']['allowed']
        default_type = self.config['property_types']['default']

        # Show current distribution
        type_counts = df['property_type'].value_counts()
        logger.info(f"Property type distribution before cleaning: {type_counts.head(10).to_dict()}")

        # Normalize property types (case insensitive mapping)
        type_mapping = {
            # Standard mappings
            'departamento': 'apartment',
            'depto': 'apartment',
            'apartment': 'apartment',
            'casa': 'house',
            'house': 'house',
            'ph': 'PH',
            'oficina': 'office',
            'office': 'office',
            'local': 'commercial',
            'comercial': 'commercial',
            'commercial': 'commercial',
            'terreno': 'land',
            'lote': 'land',
            'land': 'land',
            # Additional common variations
            'dpto': 'apartment',
            'duplex': 'house',
            'chalet': 'house',
            'quinta': 'house',
            'galpón': 'commercial',
            'galpon': 'commercial',
            'depósito': 'commercial',
            'deposito': 'commercial'
        }

        # Apply mapping
        df['property_type_clean'] = df['property_type'].str.lower().str.strip()
        df['property_type_clean'] = df['property_type_clean'].map(type_mapping)

        # Fill unmapped values with default
        unmapped_mask = df['property_type_clean'].isnull()
        unmapped_count = unmapped_mask.sum()

        if unmapped_count > 0:
            unmapped_types = df[unmapped_mask]['property_type'].value_counts()
            logger.info(f"Unmapped property types ({unmapped_count:,} rows): {unmapped_types.head(10).to_dict()}")
            df.loc[unmapped_mask, 'property_type_clean'] = default_type

        # Replace original column
        df['property_type'] = df['property_type_clean']
        df = df.drop('property_type_clean', axis=1)

        # Filter to allowed types only
        df = df[df['property_type'].isin(allowed_types)].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['property_type_cleaned'] = removed

        # Show final distribution
        final_counts = df['property_type'].value_counts()
        logger.info(f"Property type distribution after cleaning: {final_counts.to_dict()}")

        return df

    def _clean_operation_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize operation types."""
        if 'operation_type' not in df.columns:
            logger.warning("operation_type column not found")
            return df

        initial_count = len(df)
        allowed_types = self.config['operation_types']['allowed']
        default_type = self.config['operation_types']['default']

        # Show current distribution
        op_counts = df['operation_type'].value_counts()
        logger.info(f"Operation type distribution before cleaning: {op_counts.to_dict()}")

        # Normalize operation types
        operation_mapping = {
            'venta': 'sale',
            'sale': 'sale',
            'sell': 'sale',
            'alquiler': 'rent',
            'rent': 'rent',
            'rental': 'rent',
            'arriendo': 'rent'
        }

        # Apply mapping
        df['operation_type_clean'] = df['operation_type'].str.lower().str.strip()
        df['operation_type_clean'] = df['operation_type_clean'].map(operation_mapping)

        # Fill unmapped values with default
        unmapped_mask = df['operation_type_clean'].isnull()
        unmapped_count = unmapped_mask.sum()

        if unmapped_count > 0:
            unmapped_ops = df[unmapped_mask]['operation_type'].value_counts()
            logger.info(f"Unmapped operation types ({unmapped_count:,} rows): {unmapped_ops.to_dict()}")
            df.loc[unmapped_mask, 'operation_type_clean'] = default_type

        # Replace original column
        df['operation_type'] = df['operation_type_clean']
        df = df.drop('operation_type_clean', axis=1)

        # Filter to allowed types only
        df = df[df['operation_type'].isin(allowed_types)].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['operation_type_cleaned'] = removed

        # Show final distribution
        final_counts = df['operation_type'].value_counts()
        logger.info(f"Operation type distribution after cleaning: {final_counts.to_dict()}")

        return df

    def _clean_coordinates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate geographical coordinates."""
        if 'lat' not in df.columns or 'lon' not in df.columns:
            logger.warning("Coordinate columns not found")
            return df

        initial_count = len(df)

        # Remove rows with invalid coordinates
        valid_coords = (
            (df['lat'].between(-90, 90)) &
            (df['lon'].between(-180, 180)) &
            (df['lat'].notna()) &
            (df['lon'].notna())
        )

        df = df[valid_coords].copy()

        # For Argentina, additional coordinate validation
        # Argentina bounds: lat ~ -55 to -21, lon ~ -73 to -53
        argentina_coords = (
            (df['lat'].between(-55, -21)) &
            (df['lon'].between(-73, -53))
        )

        non_argentina = (~argentina_coords).sum()
        if non_argentina > 0:
            logger.info(f"Found {non_argentina:,} properties outside Argentina bounds (keeping them)")

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['invalid_coordinates_removed'] = removed

        if removed > 0:
            logger.info(f"Removed {removed:,} rows with invalid coordinates")

        return df

    def _clean_surface_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean surface data and check coherence."""
        initial_count = len(df)

        # Clean surface_total
        if 'surface_total' in df.columns:
            # Remove negative or zero surfaces
            df = df[df['surface_total'] > 0].copy()

        # Clean surface_covered if available
        if 'surface_covered' in df.columns:
            # Surface covered should be <= surface_total
            if 'surface_total' in df.columns:
                # Fix cases where covered > total (swap values if reasonable)
                swap_mask = (
                    (df['surface_covered'] > df['surface_total']) &
                    (df['surface_covered'].notna()) &
                    (df['surface_total'].notna())
                )

                swap_count = swap_mask.sum()
                if swap_count > 0:
                    logger.info(f"Swapping surface_covered and surface_total for {swap_count:,} rows")
                    df.loc[swap_mask, ['surface_total', 'surface_covered']] = df.loc[swap_mask, ['surface_covered', 'surface_total']].values

            # Remove rows where covered is still > total
            if 'surface_total' in df.columns:
                invalid_surface = (
                    (df['surface_covered'] > df['surface_total']) &
                    (df['surface_covered'].notna()) &
                    (df['surface_total'].notna())
                )
                invalid_count = invalid_surface.sum()
                if invalid_count > 0:
                    logger.info(f"Removing {invalid_count:,} rows with surface_covered > surface_total")
                    df = df[~invalid_surface].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['surface_data_cleaned'] = removed

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates with tolerance for coordinates and numerical values."""
        initial_count = len(df)

        # Define tolerance values
        coord_tol = self.config['duplicate_detection']['coordinate_tolerance']
        surface_tol = self.config['duplicate_detection']['surface_tolerance']
        price_tol = self.config['duplicate_detection']['price_tolerance']

        # Strategy: Round coordinates and numerical values for duplicate detection
        df_temp = df.copy()

        # Round coordinates for duplicate detection
        df_temp['lat_rounded'] = (df_temp['lat'] / coord_tol).round() * coord_tol
        df_temp['lon_rounded'] = (df_temp['lon'] / coord_tol).round() * coord_tol

        # Round surface for duplicate detection
        if 'surface_total' in df_temp.columns:
            df_temp['surface_rounded'] = (
                (df_temp['surface_total'] * (1 + surface_tol)).round()
            )

        # Round price for duplicate detection
        if 'price_usd' in df_temp.columns:
            df_temp['price_rounded'] = (
                (df_temp['price_usd'] * (1 + price_tol)).round()
            )

        # Define columns for duplicate detection
        duplicate_cols = ['lat_rounded', 'lon_rounded']

        if 'surface_rounded' in df_temp.columns:
            duplicate_cols.append('surface_rounded')

        if 'price_rounded' in df_temp.columns:
            duplicate_cols.append('price_rounded')

        # Remove duplicates
        df_deduplicated = df_temp.drop_duplicates(subset=duplicate_cols, keep='first')

        # Remove the temporary rounded columns
        temp_cols = [col for col in df_deduplicated.columns if col.endswith('_rounded')]
        df_deduplicated = df_deduplicated.drop(temp_cols, axis=1)

        # Map back to original indices
        df = df.loc[df_deduplicated.index].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['duplicates_removed'] = removed

        if removed > 0:
            logger.info(f"Removed {removed:,} duplicate rows")

        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using statistical methods."""
        initial_count = len(df)
        method = self.config['outlier_detection']['method']

        # Columns to check for outliers
        outlier_columns = []
        if 'price_usd' in df.columns:
            outlier_columns.append('price_usd')
        if 'surface_total' in df.columns:
            outlier_columns.append('surface_total')

        outlier_mask = pd.Series(False, index=df.index)

        for col in outlier_columns:
            if method == 'zscore':
                z_threshold = self.config['outlier_detection']['zscore_threshold']
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                col_outliers = z_scores > z_threshold
            else:  # IQR method
                iqr_multiplier = self.config['outlier_detection']['iqr_multiplier']
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - iqr_multiplier * IQR
                upper_bound = Q3 + iqr_multiplier * IQR
                col_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)

            outlier_count = col_outliers.sum()
            logger.info(f"Found {outlier_count:,} outliers in {col} using {method} method")

            outlier_mask = outlier_mask | col_outliers

        # Remove outliers
        df = df[~outlier_mask].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['outliers_removed'] = removed

        if removed > 0:
            logger.info(f"Removed {removed:,} outlier rows")

        return df

    def _calculate_derived_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate derived fields like price per square meter."""
        # Calculate price per square meter
        if 'price_usd' in df.columns and 'surface_total' in df.columns:
            df['price_per_m2'] = df['price_usd'] / df['surface_total']

            # Remove properties with unrealistic price per m2
            valid_price_per_m2 = (
                (df['price_per_m2'] > 100) &  # Minimum $100/m2
                (df['price_per_m2'] < 50000)   # Maximum $50,000/m2
            )

            invalid_count = (~valid_price_per_m2).sum()
            if invalid_count > 0:
                logger.info(f"Removing {invalid_count:,} rows with unrealistic price_per_m2")
                df = df[valid_price_per_m2].copy()

        # Calculate surface ratio if both surfaces are available
        if 'surface_covered' in df.columns and 'surface_total' in df.columns:
            df['surface_ratio'] = df['surface_covered'] / df['surface_total']

        # Calculate rooms per bathroom ratio
        if 'rooms' in df.columns and 'bathrooms' in df.columns:
            df['rooms_per_bath'] = df['rooms'] / df['bathrooms'].replace(0, np.nan)

        logger.info("Calculated derived fields")
        return df

    def _apply_final_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply final filtering based on configuration."""
        initial_count = len(df)

        # Apply price filters
        if 'price_usd' in df.columns:
            min_price = self.config['data_filters']['min_price_usd']
            max_price = self.config['data_filters']['max_price_usd']

            price_filter = (
                (df['price_usd'] >= min_price) &
                (df['price_usd'] <= max_price)
            )

            df = df[price_filter].copy()

        # Apply surface filters
        if 'surface_total' in df.columns:
            min_surface = self.config['data_filters']['min_surface_total']
            max_surface = self.config['data_filters']['max_surface_total']

            surface_filter = (
                (df['surface_total'] >= min_surface) &
                (df['surface_total'] <= max_surface)
            )

            df = df[surface_filter].copy()

        removed = initial_count - len(df)
        self.cleaning_stats['steps']['final_filters_applied'] = removed

        if removed > 0:
            logger.info(f"Removed {removed:,} rows in final filtering")

        return df

    def get_cleaning_report(self) -> Dict[str, Any]:
        """Generate a comprehensive cleaning report."""
        return {
            'cleaning_statistics': self.cleaning_stats,
            'configuration_used': self.config
        }


def clean_real_estate_data(df: pd.DataFrame, config_path: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convenience function to clean real estate data.

    Args:
        df: Raw DataFrame to clean
        config_path: Path to configuration file

    Returns:
        Tuple of (cleaned DataFrame, cleaning report)
    """
    cleaner = DataCleaner(config_path)
    cleaned_df = cleaner.clean_data(df)
    report = cleaner.get_cleaning_report()

    return cleaned_df, report


if __name__ == "__main__":
    # Example usage
    from data_loader import load_real_estate_data

    # Load raw data
    df_raw = load_real_estate_data("../../data/raw/properties_argentina.csv")

    # Clean data
    df_clean, report = clean_real_estate_data(df_raw, "../../config/feature_config.yaml")

    print(f"Cleaning completed:")
    print(f"- Initial rows: {report['cleaning_statistics']['initial_rows']:,}")
    print(f"- Final rows: {report['cleaning_statistics']['final_rows']:,}")
    print(f"- Removal rate: {report['cleaning_statistics']['removal_rate']:.1f}%")

    # Save cleaned data
    output_path = "../../data/processed/clean.parquet"
    df_clean.to_parquet(output_path, compression='snappy')
    print(f"Cleaned data saved to: {output_path}")