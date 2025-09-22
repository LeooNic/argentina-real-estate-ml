# 🏠 Proyecto #3 — Predicción de Precios Inmobiliarios (Argentina)

> **Objetivo:** construir un pipeline de ML reproducible para predecir precios de propiedades en Argentina a partir de listings (e.g., Properati), con _feature engineering_ geoespacial, evaluación robusta y una demo web (Streamlit) + servicio (FastAPI).

> **Stack sugerido:** Python 3.11, Pandas/NumPy, Scikit‑learn, Optuna, SHAP, Matplotlib/Plotly, GeoPandas/OSMnx, Geopy, FastAPI, Streamlit, Docker, GitHub Actions.

> **Estructura base:** ver árbol recomendado en la guía del portfolio (carpetas `data/`, `notebooks/`, `src/`, `api/`, `streamlit_app/`, `models/`, `tests/`, `config/`).

---

## ✅ Fase 0 — Supuestos, inputs y criterios de éxito

**Inputs esperados**  
- CSV principal: `data/raw/properties_argentina.csv` (descargado por vos).  
- Columnas mínimas: `price`, `currency`, `surface_total`, `surface_covered`, `rooms/ambientes`, `bedrooms`, `bathrooms`, `lat`, `lon`, `city`, `state/province`, `property_type`, `operation_type` (venta/alquiler), `created_on`/`publish_date`, `description` (opcional).  
- Archivos externos opcionales (para enriquecer):  
  - Transporte (subte/tren/colectivos) desde OpenStreetMap.  
  - Amenidades: hospitales, parques, escuelas (OSM).  
  - Indicadores socioeconómicos (INDEC/BCRA).

**Criterios de éxito (mínimos)**  
- MAPE < **15%** en _test_ para precios de **venta**.  
- 20+ _features_ ingenierizadas y documentadas.  
- Comparativa de 3+ modelos (LR, RF, XGBoost/GBM).  
- Demo Streamlit + endpoint FastAPI funcionales.  
- Explicabilidad con SHAP sobre el mejor modelo.

---

## 🧰 Fase 1 — Proyecto, entorno y estructura

1. **Crear repo** (Git) y estructura de carpetas:
   ```bash
   mkdir -p real-estate-prediction/{data/raw,data/processed,data/external,notebooks,src/{data,models,evaluation,utils},api,streamlit_app/{components,utils},models/{trained_models,model_artifacts},tests,config}
   ```
2. **Crear y fijar entorno** (Python 3.11):
   ```bash
   uv venv .venv && source .venv/bin/activate  # o con pyenv/conda
   pip install -U pip
   pip install pandas numpy scikit-learn matplotlib plotly optuna shap pyyaml joblib geopy geocoder geopandas osmnx pyproj fastapi uvicorn[standard] pydantic==2.* python-dotenv tqdm rich
   # si usás Apple Silicon o Windows, instalar geopandas/osmnx según docs oficiales
   ```
3. **Archivo `requirements.txt`** (export):
   ```bash
   pip freeze > requirements.txt
   ```
4. **Config básica** `config/feature_config.yaml` y `config/model_config.yaml` (placeholders para activar/desactivar features y hiperparámetros).

---

## 🧼 Fase 2 — Ingesta, limpieza y normalización

**Objetivo:** estandarizar moneda, filtrar outliers, consolidar ubicación y tipos.  

1. **Script `src/data/data_loader.py`**
   - Cargar CSV desde `data/raw/` con `dtype` explícitos y `parse_dates`.
2. **Script `src/data/data_cleaner.py`**
   - Eliminar duplicados por `(lat, lon, surface_total, price)` ± tolerancias.
   - Filtrar outliers por _z-score/IQR_ en `price`, `surface_total`, `price_per_m2` (luego de calcularlo).
   - Normalizar moneda (`USD`), convertir `price` a USD si hay ARS (usar tipo de cambio histórico *opcional* o filtrar ARS).
   - Completar `property_type` y `operation_type` a vocabulario controlado: `["apartment","house","PH","office","commercial","land"]`, `["sale","rent"]`.
   - Coherencia de superficies: si `surface_covered` > `surface_total`, intercambiar/descartar según reglas.
3. **Persistencia**  
   - Guardar `data/processed/clean.parquet` (parquet comprimido).

**Salida:** `data/processed/clean.parquet` con columnas limpias + `price_usd` y `price_per_m2` preliminar.

---

## 🗺️ Fase 3 — Enriquecimiento geoespacial (OSM) y features

**Objetivo:** agregar _features_ de barrio y proximidades.
1. **Geocoding (si faltan coords):** `src/utils/geocoding.py` con Geopy/OSM Nominatim (cuotas bajas) o OpenCage (API key). _Rate-limit y caché en disco (sqlite/json)_.
2. **POIs y transporte (OSMnx):**
   - Descargar nodos/ways de: estaciones de subte/tren, paradas BRT, hospitales, parques, escuelas.
   - Calcular distancias Haversine/`pyproj.Geod` y **distancia caminable** sobre grafo vial (opcional).
3. **Features sugeridas:**
   - `dist_subte_min`, `dist_tren_min`, `dist_hospital_min`, `dist_parque_min`, `dist_escuela_min`.
   - Densidad de POIs en radio 500m/1km: `poi_parks_density`, `poi_schools_density`.
   - _Neighborhood encoding_: one‑hot/target encoding por barrio/comuna (evitar fuga de información).
   - Temporales: `publish_month`, `publish_year`, estacionalidad (seno/coseno).
   - Derivadas: `rooms_per_bath`, `surface_ratio = surface_covered/surface_total`.
4. **Script** `src/data/feature_engineer.py` con `FeatureUnion`/`ColumnTransformer` de scikit‑learn, serializar columnas/transformers a `models/model_artifacts/`.

**Salida:** `data/processed/features.parquet` + `models/model_artifacts/{feature_columns.pkl,encoder.pkl,scaler.pkl}`.

---

## 🔎 Fase 4 — EDA y data quality

**Notebook** `notebooks/01_exploratory_data_analysis.ipynb`  
- Distribución de `price_usd`, `price_per_m2` por ciudad/barrio y tipo.  
- Correlaciones (numéricas).  
- Valores faltantes/atípicos (report).  
- Mapas coropléticos/simple scatter (lat/lon) con Plotly.  
- Guardar _insights_ en `README.md`/`reports/eda_summary.md` (opcional).

---

## 🤖 Fase 5 — Particionamiento y lineamientos de evaluación

1. **Definir target**: `price_usd` (o `price_per_m2` como alternativa si hay heterogeneidad fuerte de superficies).
2. **Split** `train/valid/test` estratificado por ciudad/barrio y tipo de propiedad para evitar _leakage_ geográfico. Alternativa temporal (por `publish_date`) para simular _forward validation_.
3. **Métricas**: `RMSE`, `MAE`, `MAPE`, `R²`. Reporte principal: **MAPE**.  
4. **Cross‑validation** `GroupKFold` agrupando por barrio/ciudad.

Implementar en `src/evaluation/cross_validation.py` y `src/evaluation/metrics.py`.

---

## 🌲 Fase 6 — Modelos baseline y _feature selection_

1. **Baselines** en `src/models/`:
   - `linear_regression.py` (con/ sin regularización Ridge/Lasso).
   - `random_forest.py`.
   - `gradient_boosting.py` (sklearn) y/o `xgboost_model.py` (si se instala xgboost).
2. **Pipelines sklearn** con `ColumnTransformer` (numéricas: scaler, categóricas: OneHot/TargetEncoder).
3. **Feature importance** (Permutation Importance) + eliminación iterativa de ruido.  
4. **Outputs:** tablas de métricas, gráficos de residuales, curva de aprendizaje.

---

## 🎯 Fase 7 — Optimización con Optuna y _ensemble_

1. **Buscador de hiperparámetros** `optuna` (`src/models/tuning.py`):
   - Definir `objective(trial)` para RF/GBM/XGBoost con CV `GroupKFold`.
   - _Early stopping_ cuando aplique.
2. **Selección de mejor _trial_** según **MAPE valid**.  
3. **Ensemble** `VotingRegressor` (promedio ponderado de top‑3).  
4. **Persistencia** del mejor modelo y del ensemble en `models/trained_models/*.pkl` + `feature_columns.pkl`.

---

## 🧠 Fase 8 — Explicabilidad con SHAP y análisis de residuales

1. **SHAP**: `src/evaluation/model_explainer.py`  
   - fuerza global (`summary_plot`) y por predicción (force plot).  
   - Top‑10 features con mayor impacto.  
2. **Residuales**: detectar sesgos por zonas/segmentos de precio, mapear residuales en el espacio geográfico para _hotspots_ de error.  
3. **Reporte** `notebooks/05_model_interpretation.ipynb` con capturas y conclusiones.

---

## 🌐 Fase 9 — Serving: FastAPI + Streamlit

1. **API (serving):** `api/app.py`
   - Endpoint `POST /predict` que recibe payload con features mínimas y devuelve `price_pred_usd` + intervalos (opcional con quantile models).
   - Validación con Pydantic v2; cargar modelos y artefactos a demanda (singleton).
   ```python
   from fastapi import FastAPI
   from pydantic import BaseModel
   import joblib, pandas as pd
   app = FastAPI()
   model = joblib.load("models/trained_models/ensemble_v1.pkl")
   features = joblib.load("models/model_artifacts/feature_columns.pkl")
   class Request(BaseModel):
       city: str; state: str; property_type: str; surface_total: float
       rooms: int | None = None; bathrooms: int | None = None
       lat: float; lon: float
   @app.post("/predict")
   def predict(req: Request):
       df = pd.DataFrame([req.model_dump()])[features]
       yhat = model.predict(df)[0]
       return {"price_pred_usd": float(yhat)}
   ```
   - Correr: `uvicorn api.app:app --reload --port 8000`.
2. **Streamlit (demo):** `streamlit_app/app.py`
   - Form de entrada, mapa mini (Plotly), predicción + gráficos SHAP para esa instancia.
   - `streamlit run streamlit_app/app.py`.
3. **Docker** (opcional): `Dockerfile` multi‑stage para API y/o Streamlit.

---

## 🔁 Fase 10 — CI/CD, versionado y retraining

1. **Serialización controlada** con `joblib` + versión en nombre de archivo (`*_v1.pkl`).  
2. **GitHub Actions**  
   - Workflow: ejecutar tests, linting, EDA mínima (data sample), entrenar modelo pequeño (smoke) y publicar artefactos.  
3. **Retraining programado** (manual al principio): script `scripts/train.py` con flags para re‑entrenar y _push_ de artefactos a `models/`.  
4. **Tracking** (opcional): MLflow o simple logging + CHANGELOG en el repo.

---

## 🧪 Fase 11 — Testing

- **Unit tests**: `tests/test_data_processing.py`, `tests/test_feature_engineering.py`, `tests/test_models.py`, `tests/test_api.py`.  
- **Integration**: flujo end‑to‑end con subset (1000 filas).  
- **Performance**: latencia del endpoint y de predicción por lote.

---

## 🔒 Fase 12 — Calidad de datos y ética

- Detección de **_drift_** por zona/tiempo.  
- Revisión de **sesgos**: por barrio o tipo de propiedad (no sobre‑ajustar a micro‑zonas con pocos datos).  
- Documentación de **limitaciones**: el precio de publicación no siempre refleja precio de cierre; desbalances por ciudades; datos faltantes.  

---

## 📦 Artefactos finales esperados

- `models/trained_models/ensemble_v1.pkl` (+ baselines).  
- `models/model_artifacts/{feature_columns.pkl,encoder.pkl,scaler.pkl}`.  
- `data/processed/{clean.parquet,features.parquet}`.  
- `api/app.py` (FastAPI), `streamlit_app/app.py` (demo).  
- `config/*.yaml`, `requirements.txt`.  
- `README.md` con instrucciones y métricas.

---

## 📝 Backlog (orden sugerido para Claude Code)

1. **Bootstrap repo y entorno** (Fase 1).  
2. **Implementar limpieza y normalización** (Fase 2) + pruebas rápidas.  
3. **Agregar geofeatures OSM** (Fase 3) con caché local.  
4. **EDA y validación de supuestos** (Fase 4).  
5. **Baselines + CV por barrio** (Fase 5–6).  
6. **Optuna + Ensemble** (Fase 7).  
7. **SHAP + Residuales** (Fase 8).  
8. **FastAPI + Streamlit** (Fase 9).  
9. **CI/CD + empaquetado** (Fase 10–11).

---

### Extras útiles

**Makefile** (atajos):
```makefile
setup:
\tpip install -r requirements.txt
data:
\tpython -m src.data.data_loader
\tpython -m src.data.data_cleaner
features:
\tpython -m src.data.feature_engineer
train:
\tpython -m src.models.train --algo rf --cv groupkfold
tune:
\tpython -m src.models.tuning --algo xgb --trials 50
serve:
\tuvicorn api.app:app --port 8000 --reload
demo:
\tstreamlit run streamlit_app/app.py
```

**Convenciones**  
- Guardar todo en UTC; `publish_date` → `YYYY-MM-DD`.  
- No usar ID de listing como grupo de CV; usar barrio/ciudad/tiempo.  
- Documentar todas las decisiones de limpieza (_WHY logs_).

---

**Fuente de arquitectura/stack**: guía del portfolio cargada por vos (estructura `real-estate-prediction/`, uso de scikit‑learn, Optuna, SHAP, Streamlit/FastAPI).

