"""
Execute fast baseline model training and evaluation for real estate price prediction.

This script provides a streamlined version for quick baseline evaluation.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import joblib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error, r2_score

# Add src to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_and_prepare_data():
    """Load and prepare data for modeling."""
    logger.info("Loading data...")
    df = pd.read_parquet(project_root / "data" / "processed" / "features.parquet")

    # Define features
    exclude_cols = [
        'id', 'ad_type', 'start_date', 'end_date', 'created_on',
        'currency', 'price_period', 'title', 'description',
        'property_type', 'operation_type', 'neighborhood',
        'price', 'price_usd', 'l1', 'l2', 'l3', 'l4', 'l5', 'l6',
        # Remove features with too many missing values
        'dist_metro_min', 'dist_train_min', 'dist_hospitals_min',
        'dist_parks_min', 'dist_schools_min'
    ]

    feature_cols = [col for col in df.columns
                   if col not in exclude_cols and
                   pd.api.types.is_numeric_dtype(df[col])]

    # Prepare features and target
    X = df[feature_cols].copy()
    y = np.log1p(df['price_usd'])  # Log transform target

    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=feature_cols,
        index=X.index
    )

    logger.info(f"Data prepared: {X_imputed.shape[0]} samples, {X_imputed.shape[1]} features")
    return X_imputed, y, feature_cols


def create_models():
    """Create baseline models."""
    models = {
        'linear': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ]),
        'ridge': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=0.01, random_state=42))
        ]),
        'random_forest': RandomForestRegressor(
            n_estimators=50,
            max_depth=15,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        ),
        'gradient_boosting': GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
    }
    return models


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    # Convert back from log space for meaningful metrics
    y_true_exp = np.expm1(y_true)
    y_pred_exp = np.expm1(y_pred)

    return {
        'mape': mean_absolute_percentage_error(y_true_exp, y_pred_exp) * 100,
        'rmse': np.sqrt(mean_squared_error(y_true_exp, y_pred_exp)),
        'mae': mean_absolute_error(y_true_exp, y_pred_exp),
        'r2': r2_score(y_true, y_pred)  # R² in log space
    }


def main():
    """Main execution function."""
    logger.info("Starting fast baseline evaluation...")

    # Load and prepare data
    X, y, feature_names = load_and_prepare_data()

    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=None
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.67, random_state=42  # 0.67 of 0.3 = 0.2 total
    )

    logger.info(f"Data splits: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    # Create and train models
    models = create_models()
    results = []

    for model_name, model in models.items():
        logger.info(f"Training {model_name}...")

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)

        # Calculate metrics
        val_metrics = calculate_metrics(y_val, y_val_pred)
        test_metrics = calculate_metrics(y_test, y_test_pred)

        # Store results
        results.append({
            'model': model_name,
            'dataset': 'validation',
            **val_metrics
        })
        results.append({
            'model': model_name,
            'dataset': 'test',
            **test_metrics
        })

        logger.info(f"{model_name} - Val MAPE: {val_metrics['mape']:.2f}%, Test MAPE: {test_metrics['mape']:.2f}%")

    # Create results DataFrame
    results_df = pd.DataFrame(results)

    # Print summary
    print("\n" + "="*60)
    print("FAST BASELINE EVALUATION RESULTS")
    print("="*60)

    print("\nValidation Set Performance:")
    val_results = results_df[results_df['dataset'] == 'validation'].sort_values('mape')
    for _, row in val_results.iterrows():
        print(f"{row['model']:15s} MAPE: {row['mape']:5.2f}%  R²: {row['r2']:.3f}")

    print("\nTest Set Performance:")
    test_results = results_df[results_df['dataset'] == 'test'].sort_values('mape')
    for _, row in test_results.iterrows():
        print(f"{row['model']:15s} MAPE: {row['mape']:5.2f}%  R²: {row['r2']:.3f}")

    # Best model
    best_val = val_results.iloc[0]
    best_test = test_results[test_results['model'] == best_val['model']].iloc[0]

    print(f"\nBest Model: {best_val['model']}")
    print(f"Validation MAPE: {best_val['mape']:.2f}%")
    print(f"Test MAPE: {best_test['mape']:.2f}%")

    target_achieved = best_test['mape'] < 20
    print(f"Baseline Target (<20% MAPE): {'ACHIEVED' if target_achieved else 'NOT ACHIEVED'}")

    # Feature importance from Random Forest
    if 'random_forest' in models:
        rf_model = models['random_forest']
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\nTop 10 Features (Random Forest):")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:25s} {row['importance']:.4f}")

    # Save results
    output_dir = project_root / "models" / "trained_models"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save models
    for model_name, model in models.items():
        model_file = output_dir / f"fast_{model_name}_v1.pkl"
        joblib.dump(model, model_file)
        logger.info(f"Saved {model_name} to {model_file}")

    # Save results
    results_file = output_dir / "fast_baseline_results_v1.pkl"
    joblib.dump({
        'results_df': results_df,
        'feature_names': feature_names,
        'best_model': best_val['model']
    }, results_file)

    # Create simple report
    report_content = f"""# Fast Baseline Models Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Best Model Performance
- Model: {best_val['model']}
- Validation MAPE: {best_val['mape']:.2f}%
- Test MAPE: {best_test['mape']:.2f}%
- Target Achieved: {'Yes' if target_achieved else 'No'}

## All Models Performance (Test Set)
"""

    for _, row in test_results.iterrows():
        report_content += f"- {row['model']}: {row['mape']:.2f}% MAPE, {row['r2']:.3f} R²\n"

    report_file = project_root / "reports" / "fast_baseline_report.md"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, 'w') as f:
        f.write(report_content)

    logger.info(f"Report saved to {report_file}")
    logger.info("Fast baseline evaluation completed!")


if __name__ == "__main__":
    main()