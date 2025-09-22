"""
Data loading module for real estate dataset.
Handles efficient loading of large CSV files with proper data types and validation.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Handles loading and initial validation of real estate data from CSV files.

    Optimized for large files with proper memory management and data type specification.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize DataLoader with configuration.

        Args:
            config: Configuration dictionary for data loading parameters
        """
        self.config = config or {}

        # Define explicit data types for efficient loading
        self.dtype_mapping = {
            'id': 'int64',
            'ad_type': 'category',
            'lat': 'float64',
            'lon': 'float64',
            'l1': 'category',  # Country
            'l2': 'category',  # Province/State
            'l3': 'category',  # City/Locality
            'l4': 'category',  # Neighborhood
            'l5': 'float64',  # Additional location data
            'l6': 'float64',  # Additional location data
            'rooms': 'float64',
            'bedrooms': 'float64',
            'bathrooms': 'float64',
            'surface_total': 'float64',
            'surface_covered': 'float64',
            'currency': 'category',
            'price_period': 'category',
            'title': 'string',
            'description': 'string',
            'property_type': 'category',
            'operation_type': 'category',
            'price': 'float64'
        }

        # Date columns for parsing
        self.date_columns = ['start_date', 'end_date', 'created_on']

        # Required columns for validation
        self.required_columns = [
            'price', 'currency', 'surface_total', 'lat', 'lon',
            'property_type', 'operation_type', 'created_on'
        ]

        # Optional but preferred columns
        self.preferred_columns = [
            'surface_covered', 'rooms', 'bedrooms', 'bathrooms',
            'l2', 'l3', 'description'
        ]

    def load_data(self, file_path: str,
                  chunk_size: Optional[int] = None,
                  sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load CSV data with optimized memory usage and proper data types.

        Args:
            file_path: Path to the CSV file
            chunk_size: If specified, load data in chunks (for very large files)
            sample_size: If specified, load only a sample of the data

        Returns:
            pandas.DataFrame: Loaded and validated dataset
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from: {file_path}")
        logger.info(f"File size: {file_path.stat().st_size / (1024**2):.1f} MB")

        try:
            # Load data with optimized settings
            if chunk_size:
                logger.info(f"Loading data in chunks of {chunk_size:,} rows")
                return self._load_chunked(file_path, chunk_size)
            elif sample_size:
                logger.info(f"Loading sample of {sample_size:,} rows")
                return self._load_sample(file_path, sample_size)
            else:
                logger.info("Loading full dataset")
                return self._load_full(file_path)

        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def _load_full(self, file_path: Path) -> pd.DataFrame:
        """Load the complete dataset."""
        # First, read a small sample to understand the actual data types
        sample_df = pd.read_csv(file_path, nrows=1000)
        available_columns = sample_df.columns.tolist()

        logger.info(f"Available columns: {available_columns}")

        # Load with minimal dtype specification to avoid conversion errors
        # Only specify safe categorical columns
        safe_dtypes = {
            'id': 'int64',
            'ad_type': 'category',
            'currency': 'category',
            'price_period': 'category'
        }

        # Only use dtypes for columns that actually exist and are safe
        available_safe_dtypes = {col: dtype for col, dtype in safe_dtypes.items()
                                if col in available_columns}

        # Load full dataset with flexible typing
        df = pd.read_csv(
            file_path,
            dtype=available_safe_dtypes,
            parse_dates=self.date_columns,
            low_memory=False,
            na_values=['', 'NULL', 'null', 'NaN', 'nan', 'N/A', 'n/a']
        )

        logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")

        # Post-process data types after loading
        df = self._optimize_data_types(df)

        # Validate the loaded data
        self._validate_data(df)

        return df

    def _optimize_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize data types after loading to improve memory usage."""
        logger.info("Optimizing data types...")

        # Convert numeric columns
        numeric_columns = ['lat', 'lon', 'rooms', 'bedrooms', 'bathrooms',
                          'surface_total', 'surface_covered', 'price', 'l5', 'l6']

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Convert categorical columns
        categorical_columns = ['l1', 'l2', 'l3', 'l4', 'property_type', 'operation_type']

        for col in categorical_columns:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = df[col].astype('category')

        # Convert string columns
        string_columns = ['title', 'description']
        for col in string_columns:
            if col in df.columns:
                df[col] = df[col].astype('string')

        logger.info("Data types optimized")
        return df

    def _load_sample(self, file_path: Path, sample_size: int) -> pd.DataFrame:
        """Load a random sample of the dataset."""
        # Get total number of lines first
        with open(file_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f) - 1  # Subtract header

        if sample_size >= total_lines:
            logger.warning(f"Sample size {sample_size} >= total rows {total_lines}, loading full dataset")
            return self._load_full(file_path)

        # Calculate skip probability
        skip_prob = 1 - (sample_size / total_lines)

        # Load with random sampling
        df = pd.read_csv(
            file_path,
            dtype=self.dtype_mapping,
            parse_dates=self.date_columns,
            skiprows=lambda i: i > 0 and np.random.random() < skip_prob,
            low_memory=False
        )

        logger.info(f"Loaded sample of {len(df):,} rows")
        return df

    def _load_chunked(self, file_path: Path, chunk_size: int) -> pd.DataFrame:
        """Load data in chunks and combine."""
        chunks = []

        chunk_reader = pd.read_csv(
            file_path,
            dtype=self.dtype_mapping,
            parse_dates=self.date_columns,
            chunksize=chunk_size,
            low_memory=False
        )

        for i, chunk in enumerate(chunk_reader):
            logger.info(f"Processing chunk {i+1} with {len(chunk):,} rows")
            chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"Combined {len(chunks)} chunks into {len(df):,} total rows")

        return df

    def _validate_data(self, df: pd.DataFrame) -> None:
        """
        Validate that the loaded data contains required columns and basic quality checks.

        Args:
            df: DataFrame to validate
        """
        logger.info("Validating loaded data...")

        # Check for required columns
        missing_required = [col for col in self.required_columns if col not in df.columns]
        if missing_required:
            raise ValueError(f"Missing required columns: {missing_required}")

        # Check for preferred columns
        missing_preferred = [col for col in self.preferred_columns if col not in df.columns]
        if missing_preferred:
            logger.warning(f"Missing preferred columns: {missing_preferred}")

        # Basic data quality checks
        total_rows = len(df)

        # Check for completely empty rows
        empty_rows = df.isnull().all(axis=1).sum()
        if empty_rows > 0:
            logger.warning(f"Found {empty_rows:,} completely empty rows ({empty_rows/total_rows*100:.1f}%)")

        # Check critical columns for missing values
        for col in ['price', 'lat', 'lon']:
            if col in df.columns:
                missing_count = df[col].isnull().sum()
                missing_pct = missing_count / total_rows * 100
                logger.info(f"Column '{col}': {missing_count:,} missing values ({missing_pct:.1f}%)")

                if missing_pct > 50:
                    logger.warning(f"Column '{col}' has >50% missing values - data quality issue")

        # Check for duplicate IDs
        if 'id' in df.columns:
            duplicate_ids = df['id'].duplicated().sum()
            if duplicate_ids > 0:
                logger.warning(f"Found {duplicate_ids:,} duplicate IDs")

        # Check coordinate validity
        if 'lat' in df.columns and 'lon' in df.columns:
            valid_coords = ((df['lat'].between(-90, 90)) &
                           (df['lon'].between(-180, 180))).sum()
            invalid_coords = total_rows - valid_coords
            if invalid_coords > 0:
                logger.warning(f"Found {invalid_coords:,} rows with invalid coordinates")

        # Check price validity
        if 'price' in df.columns:
            negative_prices = (df['price'] < 0).sum()
            zero_prices = (df['price'] == 0).sum()
            if negative_prices > 0:
                logger.warning(f"Found {negative_prices:,} rows with negative prices")
            if zero_prices > 0:
                logger.info(f"Found {zero_prices:,} rows with zero prices")

        logger.info("Data validation completed")

    def get_data_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get comprehensive information about the loaded dataset.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with dataset information
        """
        info = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024**2),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict(),
            'numeric_columns': df.select_dtypes(include=['number']).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['category', 'object']).columns.tolist(),
            'date_columns': df.select_dtypes(include=['datetime']).columns.tolist()
        }

        # Add value counts for categorical columns with few unique values
        for col in info['categorical_columns']:
            unique_count = df[col].nunique()
            if unique_count <= 20:  # Only for columns with few categories
                info[f'{col}_value_counts'] = df[col].value_counts().to_dict()

        return info


def load_real_estate_data(file_path: str, **kwargs) -> pd.DataFrame:
    """
    Convenience function to load real estate data with default settings.

    Args:
        file_path: Path to the CSV file
        **kwargs: Additional arguments for DataLoader.load_data()

    Returns:
        pandas.DataFrame: Loaded dataset
    """
    loader = DataLoader()
    return loader.load_data(file_path, **kwargs)


if __name__ == "__main__":
    # Example usage
    import numpy as np

    # Load data
    data_path = "../../data/raw/properties_argentina.csv"

    try:
        df = load_real_estate_data(data_path)

        # Print basic info
        loader = DataLoader()
        info = loader.get_data_info(df)

        print(f"Dataset loaded successfully:")
        print(f"- Rows: {info['total_rows']:,}")
        print(f"- Columns: {info['total_columns']}")
        print(f"- Memory usage: {info['memory_usage_mb']:.1f} MB")
        print(f"- Missing values in critical columns:")
        for col in ['price', 'lat', 'lon', 'property_type', 'operation_type']:
            if col in info['missing_values']:
                missing = info['missing_values'][col]
                pct = missing / info['total_rows'] * 100
                print(f"  - {col}: {missing:,} ({pct:.1f}%)")

    except Exception as e:
        print(f"Error loading data: {e}")