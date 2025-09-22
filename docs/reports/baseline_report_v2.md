# Baseline Models Report - Clean Retrain
Generated: 2025-09-22 00:46:40.710525

## Best Model Performance
- Model: random_forest
- Test MAPE: 8.2199%
- Target (<15%): Yes

## All Models Performance (Test Set)
- random_forest: 8.22% MAPE, 0.922 R²
- gradient_boosting: 18.52% MAPE, 0.862 R²
- linear: 31.75% MAPE, 0.702 R²
- ridge: 31.55% MAPE, 0.702 R²

## Model Details
- Features used: 26
- Training samples: 107843
- Test samples: 26961

## Next Steps
- Use random_forest as primary model
- Proceed with SHAP analysis
- Deploy to FastAPI + Streamlit
