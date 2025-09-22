"""
Script to run the complete feature engineering pipeline.
Executes Phase 3 of the real estate project.
"""

import sys
import os
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from data.feature_engineer import run_feature_engineering

def main():
    """Main execution function."""
    # Define paths
    input_file = project_root / "data" / "processed" / "clean.parquet"
    output_file = project_root / "data" / "processed" / "features.parquet"
    artifacts_dir = project_root / "models" / "model_artifacts"

    # Ensure artifacts directory exists
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Run feature engineering
    features_df = run_feature_engineering(
        str(input_file),
        str(output_file),
        str(artifacts_dir)
    )

    print(f"\nFeature engineering completed!")
    print(f"Output saved to: {output_file}")
    print(f"Artifacts saved to: {artifacts_dir}")
    print(f"Final dataset shape: {features_df.shape}")

if __name__ == "__main__":
    main()