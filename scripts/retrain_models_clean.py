"""
Script para reentrenar modelos desde cero con features consistentes
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_percentage_error, r2_score, mean_absolute_error
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_data():
    """Preparar datos con features consistentes"""
    logger.info("Cargando y preparando datos...")

    # Cargar datos
    df = pd.read_parquet("data/processed/features.parquet")
    logger.info(f"Dataset cargado: {df.shape}")

    # Definir features a usar (excluyendo target y features problemáticas)
    exclude_cols = [
        'price_usd',           # Target
        'price_per_m2',        # Derivada del target (data leakage)
        'id',                  # Identificador
        'ad_type', 'start_date', 'end_date', 'created_on',  # Metadata
        'l1', 'l2', 'l3', 'l4', 'l5', 'l6',                # Location raw
        'currency', 'price_period', 'title', 'description',  # Text/metadata
        'price',               # Target en otra unidad
        'neighborhood',        # Raw (usamos encoded)
        # Features geoespaciales vacías
        'dist_metro_min', 'dist_train_min', 'dist_hospitals_min',
        'dist_parks_min', 'dist_schools_min'
    ]

    # Seleccionar features disponibles (solo numéricas para los modelos)
    all_cols = df.columns.tolist()
    potential_features = [col for col in all_cols if col not in exclude_cols]

    # Filtrar solo columnas numéricas
    numeric_features = df[potential_features].select_dtypes(include=[np.number]).columns.tolist()

    logger.info(f"Features potenciales: {len(potential_features)}")
    logger.info(f"Features numéricas: {len(numeric_features)}")
    logger.info(f"Features: {numeric_features}")

    # Crear X y y
    X = df[numeric_features].copy()
    y = df['price_usd'].copy()
    feature_cols = numeric_features

    # Manejar valores faltantes
    logger.info("Manejando valores faltantes...")
    nan_before = X.isnull().sum().sum()
    logger.info(f"NaN antes: {nan_before}")

    # Estrategia por tipo de columna
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns

    # Rellenar numéricos con mediana
    if len(numeric_cols) > 0:
        X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())

    # Rellenar categóricos con moda o valor por defecto
    if len(categorical_cols) > 0:
        for col in categorical_cols:
            if X[col].dtype.name == 'category':
                mode_val = X[col].mode().iloc[0] if not X[col].mode().empty else X[col].cat.categories[0]
                X[col] = X[col].fillna(mode_val)
            else:
                X[col] = X[col].fillna('unknown')

    nan_after = X.isnull().sum().sum()
    logger.info(f"NaN después: {nan_after}")

    # Verificar que no hay NaN
    if nan_after > 0:
        logger.warning(f"Aún hay {nan_after} valores NaN - rellenando con 0")
        X = X.fillna(0)

    logger.info(f"Dataset final: X={X.shape}, y={y.shape}")
    return X, y, feature_cols

def train_models(X, y, feature_cols):
    """Entrenar todos los modelos baseline"""
    logger.info("Iniciando entrenamiento de modelos...")

    # Split de datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None
    )

    logger.info(f"Split: Train={len(X_train)}, Test={len(X_test)}")

    # Crear directorios
    Path("models/trained_models").mkdir(parents=True, exist_ok=True)
    Path("models/model_artifacts").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    # Guardar feature columns
    joblib.dump(feature_cols, "models/model_artifacts/feature_columns.pkl")
    logger.info("Feature columns guardadas")

    # Modelos a entrenar
    models = {
        'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'linear': LinearRegression(),
        'ridge': Ridge(alpha=1.0, random_state=42)
    }

    results = {}

    for name, model in models.items():
        logger.info(f"Entrenando {name}...")

        # Entrenar
        model.fit(X_train, y_train)

        # Predicciones
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        # Métricas
        train_metrics = {
            'mape': mean_absolute_percentage_error(y_train, y_pred_train) * 100,
            'mae': mean_absolute_error(y_train, y_pred_train),
            'r2': r2_score(y_train, y_pred_train)
        }

        test_metrics = {
            'mape': mean_absolute_percentage_error(y_test, y_pred_test) * 100,
            'mae': mean_absolute_error(y_test, y_pred_test),
            'r2': r2_score(y_test, y_pred_test)
        }

        results[name] = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }

        # Guardar modelo
        model_path = f"models/trained_models/{name}_v2.pkl"
        joblib.dump(model, model_path)

        logger.info(f"{name} - Test MAPE: {test_metrics['mape']:.4f}%, R²: {test_metrics['r2']:.4f}")

    # Guardar resultados consolidados
    joblib.dump(results, "models/trained_models/baseline_results_v2.pkl")
    logger.info("Resultados guardados")

    return results, X_test, y_test

def generate_report(results):
    """Generar reporte de resultados"""
    logger.info("Generando reporte...")

    # Encontrar mejor modelo
    best_model = min(results.keys(), key=lambda x: results[x]['test_metrics']['mape'])
    best_mape = results[best_model]['test_metrics']['mape']

    # Crear reporte
    report = f"""# Baseline Models Report - Clean Retrain
Generated: {pd.Timestamp.now()}

## Best Model Performance
- Model: {best_model}
- Test MAPE: {best_mape:.4f}%
- Target (<15%): {'Yes' if best_mape < 15 else 'No'}

## All Models Performance (Test Set)
"""

    for name, result in results.items():
        metrics = result['test_metrics']
        report += f"- {name}: {metrics['mape']:.2f}% MAPE, {metrics['r2']:.3f} R²\n"

    report += f"""
## Model Details
- Features used: {len(joblib.load('models/model_artifacts/feature_columns.pkl'))}
- Training samples: {pd.read_parquet('data/processed/features.parquet').shape[0] * 0.8:.0f}
- Test samples: {pd.read_parquet('data/processed/features.parquet').shape[0] * 0.2:.0f}

## Next Steps
- Use {best_model} as primary model
- Proceed with SHAP analysis
- Deploy to FastAPI + Streamlit
"""

    # Guardar reporte
    with open("reports/baseline_report_v2.md", "w") as f:
        f.write(report)

    logger.info(f"Reporte guardado - Mejor modelo: {best_model} ({best_mape:.2f}% MAPE)")

def main():
    """Función principal"""
    logger.info("INICIANDO REENTRENAMIENTO LIMPIO")
    logger.info("="*50)

    try:
        # 1. Preparar datos
        X, y, feature_cols = prepare_data()

        # 2. Entrenar modelos
        results, X_test, y_test = train_models(X, y, feature_cols)

        # 3. Generar reporte
        generate_report(results)

        # 4. Resumen
        logger.info("ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
        logger.info("="*50)

        best_model = min(results.keys(), key=lambda x: results[x]['test_metrics']['mape'])
        best_mape = results[best_model]['test_metrics']['mape']

        logger.info(f"Mejor modelo: {best_model}")
        logger.info(f"MAPE: {best_mape:.4f}%")
        logger.info(f"Objetivo <15%: {'LOGRADO' if best_mape < 15 else 'NO LOGRADO'}")
        logger.info(f"Features: {len(feature_cols)}")

        # 5. Test rápido del mejor modelo
        logger.info("Verificando modelo...")
        best_model_obj = results[best_model]['model']
        test_pred = best_model_obj.predict(X_test[:100])  # Test con 100 muestras
        logger.info("Modelo verificado - Predicciones generadas exitosamente")

    except Exception as e:
        logger.error(f"Error en entrenamiento: {e}")
        raise

if __name__ == "__main__":
    main()