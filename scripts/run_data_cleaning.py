"""
Script to run the complete data cleaning pipeline.
Loads raw data, applies cleaning, and saves processed data to parquet format.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import logging
from datetime import datetime
import json

# Add src to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / 'src'))

from data.data_loader import DataLoader
from data.data_cleaner import DataCleaner

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(project_root / 'logs' / 'data_cleaning.log')
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Main function to execute data cleaning pipeline."""

    # Create directories if they don't exist
    (project_root / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
    (project_root / 'logs').mkdir(parents=True, exist_ok=True)

    # Define paths
    raw_data_path = project_root / 'data' / 'raw' / 'properties_argentina.csv'
    config_path = project_root / 'config' / 'feature_config.yaml'
    output_path = project_root / 'data' / 'processed' / 'clean.parquet'
    report_path = project_root / 'data' / 'processed' / 'cleaning_report.json'

    logger.info("Starting data cleaning pipeline...")
    logger.info(f"Input file: {raw_data_path}")
    logger.info(f"Output file: {output_path}")

    try:
        # Step 1: Load raw data
        logger.info("Step 1: Loading raw data...")
        loader = DataLoader()
        df_raw = loader.load_data(str(raw_data_path))

        # Get initial data info
        initial_info = loader.get_data_info(df_raw)
        logger.info(f"Loaded {initial_info['total_rows']:,} rows, {initial_info['total_columns']} columns")
        logger.info(f"Memory usage: {initial_info['memory_usage_mb']:.1f} MB")

        # Step 2: Clean data
        logger.info("Step 2: Cleaning data...")
        cleaner = DataCleaner(str(config_path))
        df_clean = cleaner.clean_data(df_raw)

        # Get cleaning statistics
        cleaning_report = cleaner.get_cleaning_report()

        # Step 3: Final data validation
        logger.info("Step 3: Final data validation...")
        final_info = loader.get_data_info(df_clean)

        # Step 4: Save cleaned data
        logger.info("Step 4: Saving cleaned data...")
        df_clean.to_parquet(output_path, compression='snappy', index=False)

        # Calculate compression ratio
        input_size = raw_data_path.stat().st_size / (1024**2)  # MB
        output_size = output_path.stat().st_size / (1024**2)   # MB
        compression_ratio = output_size / input_size

        logger.info(f"Data saved successfully:")
        logger.info(f"- Input size: {input_size:.1f} MB")
        logger.info(f"- Output size: {output_size:.1f} MB")
        logger.info(f"- Compression ratio: {compression_ratio:.2f}")

        # Step 5: Generate comprehensive report
        logger.info("Step 5: Generating comprehensive report...")

        comprehensive_report = {
            'pipeline_info': {
                'execution_date': datetime.now().isoformat(),
                'input_file': str(raw_data_path),
                'output_file': str(output_path),
                'config_file': str(config_path)
            },
            'data_summary': {
                'initial': {
                    'rows': initial_info['total_rows'],
                    'columns': initial_info['total_columns'],
                    'memory_mb': initial_info['memory_usage_mb']
                },
                'final': {
                    'rows': final_info['total_rows'],
                    'columns': final_info['total_columns'],
                    'memory_mb': final_info['memory_usage_mb']
                },
                'file_sizes': {
                    'input_mb': input_size,
                    'output_mb': output_size,
                    'compression_ratio': compression_ratio
                }
            },
            'cleaning_details': cleaning_report['cleaning_statistics'],
            'data_quality': {
                'final_missing_values': final_info['missing_values'],
                'final_data_types': final_info['data_types']
            }
        }

        # Add column statistics for key columns
        key_columns = ['price_usd', 'surface_total', 'price_per_m2', 'property_type', 'operation_type']
        column_stats = {}

        for col in key_columns:
            if col in df_clean.columns:
                if df_clean[col].dtype in ['int64', 'float64']:
                    column_stats[col] = {
                        'count': int(df_clean[col].count()),
                        'mean': float(df_clean[col].mean()),
                        'median': float(df_clean[col].median()),
                        'std': float(df_clean[col].std()),
                        'min': float(df_clean[col].min()),
                        'max': float(df_clean[col].max()),
                        'q25': float(df_clean[col].quantile(0.25)),
                        'q75': float(df_clean[col].quantile(0.75))
                    }
                else:
                    column_stats[col] = {
                        'count': int(df_clean[col].count()),
                        'unique': int(df_clean[col].nunique()),
                        'value_counts': df_clean[col].value_counts().head(10).to_dict()
                    }

        comprehensive_report['column_statistics'] = column_stats

        # Save report
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(comprehensive_report, f, indent=2, ensure_ascii=False)

        logger.info(f"Cleaning report saved to: {report_path}")

        # Step 6: Print summary
        print("\n" + "="*60)
        print("DATA CLEANING PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"Initial dataset: {comprehensive_report['data_summary']['initial']['rows']:,} rows")
        print(f"Final dataset: {comprehensive_report['data_summary']['final']['rows']:,} rows")
        print(f"Rows removed: {comprehensive_report['cleaning_details']['removed_rows']:,} ({comprehensive_report['cleaning_details']['removal_rate']:.1f}%)")
        print(f"File size: {input_size:.1f} MB -> {output_size:.1f} MB (compression: {compression_ratio:.2f})")
        print(f"\nKey metrics:")

        if 'price_usd' in column_stats:
            stats = column_stats['price_usd']
            print(f"- Price (USD): ${stats['mean']:,.0f} avg, ${stats['median']:,.0f} median")
            print(f"- Price range: ${stats['min']:,.0f} - ${stats['max']:,.0f}")

        if 'surface_total' in column_stats:
            stats = column_stats['surface_total']
            print(f"- Surface: {stats['mean']:.1f} m² avg, {stats['median']:.1f} m² median")

        if 'price_per_m2' in column_stats:
            stats = column_stats['price_per_m2']
            print(f"- Price/m²: ${stats['mean']:,.0f} avg, ${stats['median']:,.0f} median")

        if 'property_type' in column_stats:
            print(f"- Property types: {list(column_stats['property_type']['value_counts'].keys())}")

        if 'operation_type' in column_stats:
            print(f"- Operations: {list(column_stats['operation_type']['value_counts'].keys())}")

        print(f"\nOutput files:")
        print(f"- Clean data: {output_path}")
        print(f"- Report: {report_path}")
        print("="*60)

        return True

    except Exception as e:
        logger.error(f"Error in data cleaning pipeline: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)