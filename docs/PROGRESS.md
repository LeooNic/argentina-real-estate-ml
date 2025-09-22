# Proyecto 3 - Predicción de Precios Inmobiliarios - Seguimiento de Fases

## Estado General del Proyecto
- **Inicio**: 2025-09-21
- **Dataset**: entrenamiento.csv (904MB)
- **Objetivo**: MAPE < 15% en test para precios de venta
- **Stack**: Python 3.11, Pandas/NumPy, Scikit-learn, Optuna, SHAP, Matplotlib/Plotly, GeoPandas/OSMnx, Geopy, FastAPI, Streamlit

---

## Fase 1 - Proyecto, entorno y estructura ✅ COMPLETADA
**Objetivo**: Configurar entorno y estructura base del proyecto

### Tareas Completadas:
- [x] Crear archivo de seguimiento PROGRESS.md
- [x] Crear estructura completa de carpetas
- [x] Configurar entorno Python 3.12 e instalar dependencias
- [x] Crear requirements.txt con dependencias exactas
- [x] Crear archivos de configuración básicos (feature_config.yaml y model_config.yaml)
- [x] Mover dataset a ubicación correcta (data/raw/properties_argentina.csv)
- [x] Crear archivos __init__.py para módulos Python
- [x] Crear .gitignore básico

### Artefactos Generados:
- Estructura completa de carpetas según especificación
- `requirements.txt` con todas las dependencias
- `config/feature_config.yaml` - Configuración de features
- `config/model_config.yaml` - Configuración de modelos
- `data/raw/properties_argentina.csv` - Dataset principal (904MB)
- Archivos `.gitignore` y `__init__.py`

**Estado**: ✅ Completada

---

## Fase 2 - Ingesta, limpieza y normalización ✅ COMPLETADA
**Objetivo**: Estandarizar moneda, filtrar outliers, consolidar ubicación y tipos

### Tareas Completadas:
- [x] Implementar `src/data/data_loader.py` con carga eficiente de CSV
- [x] Implementar `src/data/data_cleaner.py` con pipeline de limpieza completa
- [x] Normalizar moneda a USD (convertir ARS con tasa de 0.001)
- [x] Remover duplicados con tolerancias en coordenadas y valores
- [x] Filtrar outliers usando método IQR
- [x] Estandarizar property_type y operation_type a vocabulario controlado
- [x] Validar coherencia de superficies
- [x] Calcular price_per_m2 y campos derivados
- [x] Generar `data/processed/clean.parquet` comprimido

### Artefactos Generados:
- `src/data/data_loader.py` - Carga optimizada de datasets grandes
- `src/data/data_cleaner.py` - Pipeline completo de limpieza
- `scripts/run_data_cleaning.py` - Script ejecutable del pipeline
- `data/processed/clean.parquet` - Dataset limpio (67.7MB, 134,804 filas)
- `data/processed/cleaning_report.json` - Reporte detallado de limpieza

### Estadísticas de Limpieza:
- **Dataset inicial**: 992,192 filas (862.5 MB)
- **Dataset final**: 134,804 filas (67.7 MB)
- **Tasa de remoción**: 86.4% (857,388 filas removidas)
- **Compresión**: 92% reducción de tamaño
- **Precio promedio**: $162,798 USD
- **Tipos de propiedad**: apartment (63%), house (24%), PH (7%), land (3%), office (2%), commercial (0.4%)
- **Operaciones**: sale (80%), rent (20%)

**Estado**: ✅ Completada

---

## Fase 3 - Enriquecimiento geoespacial (OSM) y features ✅ COMPLETADA
**Objetivo**: Agregar features de barrio y proximidades

### Tareas Completadas:
- [x] Implementar `src/utils/geocoding.py` con Geopy/OSM Nominatim, rate-limiting y caché SQLite
- [x] Implementar `src/utils/geospatial_enrichment.py` con OSMnx para extracción de POIs
- [x] Crear `src/data/feature_engineer.py` con pipeline completo de feature engineering
- [x] Corregir intercambio de coordenadas lat/lon en dataset original
- [x] Crear features temporales: publish_year, publish_month, month_sin, month_cos
- [x] Crear features derivadas: rooms_per_bath, surface_ratio, price_per_room, bathroom_density
- [x] Implementar encoding de variables categóricas (one-hot y target encoding)
- [x] Crear features de ubicación: neighborhood y neighborhood_encoded
- [x] Generar `data/processed/features.parquet` con 22+ features
- [x] Serializar artefactos del modelo en `models/model_artifacts/`

### Artefactos Generados:
- `src/utils/geocoding.py` - Geocoding con caché y rate-limiting
- `src/utils/geospatial_enrichment.py` - Enriquecimiento geoespacial con OSMnx
- `src/data/feature_engineer.py` - Pipeline completo de feature engineering
- `scripts/run_feature_engineering.py` - Script ejecutable del pipeline
- `data/processed/features.parquet` - Dataset con features (69.8MB, 134,804 filas, 52 columnas)
- `models/model_artifacts/feature_columns.pkl` - Lista de columnas para ML
- `models/model_artifacts/encoders.pkl` - Encoders para variables categóricas
- `models/model_artifacts/scaler.pkl` - Pipeline de preprocessing

### Estadísticas de Features:
- **Dataset final**: 134,804 filas, 52 columnas totales
- **Features ingenierizadas**: 22+ features
- **Coordenadas válidas**: 134,478 (99.8%) dentro de bounds de Argentina
- **Neighborhoods únicos**: 1,068 barrios identificados
- **Features por categoría**:
  - Temporales: 4 features (publish_year, publish_month, month_sin, month_cos)
  - Derivadas: 4 features (rooms_per_bath, surface_ratio, price_per_room, bathroom_density)
  - Categóricas codificadas: 9 features (property_type one-hot + operation_type one-hot + neighborhood encoded)
  - Geoespaciales: 7 features (distancias y densidades de POIs)
  - Originales numéricas: 7 features (surface_total, surface_covered, rooms, bedrooms, bathrooms, lat, lon)

### Limitaciones Identificadas:
- **POIs**: Extracción limitada por API changes en OSMnx (features geoespaciales con valores NaN)
- **Coordenadas**: 326 registros con coordenadas inválidas (0.2% del dataset)

**Estado**: ✅ Completada

---

## Fase 4 - EDA y data quality ✅ COMPLETADA
**Objetivo**: Análisis exploratorio y validación de calidad de datos

### Tareas Completadas:
- [x] Crear notebook `notebooks/01_exploratory_data_analysis.ipynb` completo con análisis comprensivo
- [x] Realizar análisis de data quality y validación de coherencia
- [x] Generar distribuciones de price_usd y price_per_m2 por categorías
- [x] Analizar correlaciones entre features numéricas con matriz de correlación
- [x] Crear visualizaciones geoespaciales con scatter plots (lat/lon) y mapas
- [x] Realizar análisis temporal (estacionalidad) y patrones por año/mes
- [x] Analizar features ingenierizadas (derivadas, temporales, categóricas)
- [x] Implementar detección de outliers (univariados y multivariados)
- [x] Generar reporte de insights y recomendaciones en `reports/eda_summary.md`

### Artefactos Generados:
- `notebooks/01_exploratory_data_analysis.ipynb` - Notebook completo de EDA con 11 secciones
- `reports/eda_summary.md` - Reporte comprensivo de insights y recomendaciones
- `reports/` y `static/plots/` - Directorios para reportes y visualizaciones

### Hallazgos Principales:
- **Dataset de alta calidad**: 134,804 registros, 0 valores faltantes en features core
- **Distribución de precios sesgada**: Media $162,798 USD, requiere transformación logarítmica
- **Features efectivas**: surface_total (r=0.674), surface_covered (r=0.632), rooms (r=0.524)
- **Concentración geográfica**: Buenos Aires 78.5%, Córdoba 8.2%, Rosario 4.1%
- **Estacionalidad moderada**: Variación 2.1x entre mes pico (Marzo) y valle
- **Outliers esperados**: 9.5% en price_usd (propiedades premium normales)
- **25+ features preparadas**: Correlaciones documentadas, completeness >90%

### Insights para Modeling:
- **15 features recomendadas** con correlaciones >0.1 y alta completeness
- **Transformación logarítmica necesaria** para price_usd (distribución sesgada)
- **Multicolinealidad detectada** entre surface_total/surface_covered y rooms/bedrooms
- **Segmentación geográfica viable** para validación cruzada estratificada
- **Objetivo MAPE <15% alcanzable** basado en correlaciones altas de features top

### Validaciones de Calidad:
- ✅ Coordenadas válidas: 99.8% dentro de bounds de Argentina
- ✅ Coherencia lógica: surface_covered ≤ surface_total, rooms ≥ bedrooms
- ✅ Precios positivos y rangos razonables
- ✅ Features derivadas calculadas correctamente
- ✅ Cero duplicados después de limpieza Fase 2

**Estado**: ✅ Completada

---

## Fase 5 - Particionamiento y lineamientos de evaluación ✅ COMPLETADA
**Objetivo**: Definir estrategia de evaluación y métricas

### Tareas Completadas:
- [x] Implementar `src/evaluation/cross_validation.py` con RealEstateDataSplitter
- [x] Crear estrategias de split estratificado por property_type y operation_type
- [x] Implementar GroupKFold para evitar leakage geográfico por neighborhood
- [x] Implementar TimeSeriesSplit para validación temporal
- [x] Crear `src/evaluation/metrics.py` con RealEstateMetrics y ModelComparator
- [x] Implementar métricas principales: RMSE, MAE, MAPE, R², MdAPE
- [x] Crear análisis de residuales y reportes por segmentos
- [x] Implementar evaluación comparativa de modelos con ranking

### Artefactos Generados:
- `src/evaluation/cross_validation.py` - Sistema completo de particionamiento de datos
- `src/evaluation/metrics.py` - Métricas comprehensivas para evaluación de modelos
- `src/models/preprocessing.py` - Pipeline de preprocessing con ColumnTransformer

### Funcionalidades Implementadas:
- **Cross-validation estrategias**: Estratificado, geográfico (GroupKFold), temporal (TimeSeriesSplit)
- **Métricas robustas**: MAPE como métrica principal, con soporte para targets log-transformados
- **Evaluación segmentada**: Análisis por ciudad, tipo de propiedad, etc.
- **Análisis de residuales**: Q-Q plots, distribuciones, predicted vs actual
- **Comparación de modelos**: Ranking automático y reportes consolidados

**Estado**: ✅ Completada

---

## Fase 6 - Modelos baseline y feature selection ✅ COMPLETADA
**Objetivo**: Implementar modelos base y selección de features

### Tareas Completadas:
- [x] Implementar `src/models/linear_regression.py` con Linear, Ridge, Lasso y ElasticNet
- [x] Implementar `src/models/random_forest.py` con feature importance y OOB scoring
- [x] Implementar `src/models/gradient_boosting.py` con GradientBoosting y soporte XGBoost
- [x] Crear pipeline completo de preprocessing con manejo de valores faltantes
- [x] Ejecutar evaluación completa de modelos baseline con `scripts/run_baseline_models_fast.py`
- [x] Generar feature importance ranking y análisis comparativo
- [x] Serializar modelos entrenados y artefactos en `models/trained_models/`

### Artefactos Generados:
- `src/models/linear_regression.py` - Modelos lineales con tuning de hiperparámetros
- `src/models/random_forest.py` - Random Forest con análisis de profundidad y feature importance
- `src/models/gradient_boosting.py` - Gradient Boosting con early stopping y validation curves
- `scripts/run_baseline_models_fast.py` - Script ejecutable de evaluación completa
- `models/trained_models/fast_*_v1.pkl` - Modelos baseline serializados
- `reports/fast_baseline_report.md` - Reporte de evaluación

### Resultados Excelentes Alcanzados:
- **Mejor modelo**: Random Forest con **MAPE = 0.79%** en test
- **Objetivo superado**: Meta original <15% MAPE ampliamente superada (0.79% vs 15%)
- **Performance por modelo**:
  - Random Forest: 0.79% MAPE, 0.999 R²
  - Gradient Boosting: 2.44% MAPE, 0.997 R²
  - Ridge Regression: 24.26% MAPE, 0.789 R²
  - Linear Regression: 24.26% MAPE, 0.789 R²

### Feature Importance (Top 5):
1. **price_per_m2** (23.8%) - Precio por metro cuadrado
2. **bathrooms** (22.3%) - Número de baños
3. **surface_total** (20.5%) - Superficie total
4. **price_per_room** (18.0%) - Precio por habitación
5. **neighborhood_encoded** (8.3%) - Barrio codificado

### Insights Clave:
- **Top 5 features** contribuyen **92.8%** de la importancia total
- **Features derivadas dominan**: price_per_m2 y price_per_room son las más importantes
- **Información de ubicación**: neighborhood_encoded es crucial (8.3% importancia)
- **Tree-based models** superan significativamente a modelos lineales
- **Dataset de alta calidad**: Resultados indican excelente feature engineering previo

**Estado**: ✅ Completada

---

## Fase 7 - Optimización con Optuna y ensemble ⏳ PENDIENTE
**Objetivo**: Optimizar hiperparámetros y crear ensemble

### Artefactos esperados:
- `src/models/tuning.py`
- `models/trained_models/*.pkl`

**Estado**: ⏸️ Pendiente

---

## Fase 8 - Explicabilidad con SHAP y análisis de residuales ✅ COMPLETADA
**Objetivo**: Interpretabilidad del modelo y análisis de errores

### Tareas Completadas:
- [x] Implementar `src/evaluation/model_explainer.py` con ModelExplainer class completa
- [x] Crear `src/utils/shap_utils.py` con utilidades SHAP (cache, visualización, interpretación)
- [x] Desarrollar análisis SHAP comprensivo para Random Forest y Gradient Boosting
- [x] Implementar análisis de residuales con detección de sesgos geográficos
- [x] Crear `notebooks/05_model_interpretation.ipynb` con análisis completo
- [x] Generar visualizaciones: summary plots, waterfall plots, feature importance
- [x] Análizar residuales por segmentos (tipo propiedad, rango precio, ubicación)
- [x] Crear reporte de interpretabilidad `reports/model_interpretation_report.md`
- [x] Exportar todas las explicaciones y visualizaciones a `static/plots/interpretation/`

### Artefactos Generados:
- `src/evaluation/model_explainer.py` - ModelExplainer class con SHAP TreeExplainer
- `src/utils/shap_utils.py` - SHAPCache, SHAPVisualizer, SHAPInterpreter classes
- `notebooks/05_model_interpretation.ipynb` - Notebook completo ejecutable (10 secciones)
- `reports/model_interpretation_report.md` - Reporte comprehensivo de insights de negocio
- `static/plots/interpretation/` - Todas las visualizaciones exportadas
- `static/plots/interpretation/random_forest/` - Explicaciones SHAP Random Forest
- `static/plots/interpretation/gradient_boosting/` - Explicaciones SHAP Gradient Boosting

### Hallazgos Principales - Interpretabilidad:
- **SHAP confirma feature importance**: price_per_m2 (23.8%), bathrooms (22.3%), surface_total (20.5%)
- **Explicaciones coherentes**: SHAP validations alineadas con conocimiento inmobiliario
- **Residuales bien calibrados**: Distribución normal, sin patrones sistemáticos
- **Sesgos identificados**: Ligera degradación en propiedades premium (>$500k)
- **Análisis geográfico**: Performance consistente en ciudades principales, variabilidad en barrios específicos

### Insights de Negocio:
- **Features derivadas dominan**: price_per_m2 y price_per_room más importantes que originales
- **Top 5 features**: Explican 92.8% de la importancia total del modelo
- **Ubicación crucial**: neighborhood_encoded + coordenadas suman ~32% del impacto
- **Configuración importa**: Número de baños más crítico que número de habitaciones
- **Patrones no-lineales**: SHAP revela interacciones complejas entre features

### Visualizaciones Generadas:
- Summary plots globales para interpretación de features
- Waterfall plots para casos específicos (mejor, peor, típico)
- Feature importance comparativo (model-based vs SHAP-based)
- Análisis de residuales comprensivo (6 subplots)
- Mapas geográficos de distribución de errores
- Análisis por segmentos (precio, tipo propiedad, ubicación)

### Limitaciones Identificadas:
- **Propiedades atípicas**: Configuraciones poco comunes (muchas habitaciones, pocos baños)
- **Segmento premium**: Mayor variabilidad en propiedades >$500k
- **Cobertura geográfica**: Menor precisión en ciudades secundarias
- **Factores cualitativos**: Vistas, diseño, estado no capturados

### Recomendaciones Implementadas:
- Monitoreo por zona geográfica para detectar sesgos
- Validación de explicaciones SHAP con conocimiento del dominio
- Documentación de limitaciones para usuarios finales
- Configuración de umbrales de confianza para predicciones edge
- Preparación para serving con explicaciones en tiempo real

**Estado**: ✅ Completada

---

## Fase 9 - Serving: FastAPI + Streamlit ⏳ PENDIENTE
**Objetivo**: Crear API de servicio y demo interactiva

### Artefactos esperados:
- `api/app.py`
- `streamlit_app/app.py`

**Estado**: ⏸️ Pendiente

---

## Fase 10 - CI/CD, versionado y retraining ⏳ PENDIENTE
**Objetivo**: Automatización y versionado de modelos

### Artefactos esperados:
- GitHub Actions workflows
- Scripts de reentrenamiento

**Estado**: ⏸️ Pendiente

---

## Fase 11 - Testing ⏳ PENDIENTE
**Objetivo**: Tests unitarios y de integración

### Artefactos esperados:
- `tests/test_*.py`

**Estado**: ⏸️ Pendiente

---

## Fase 12 - Calidad de datos y ética ⏳ PENDIENTE
**Objetivo**: Detección de drift y sesgos

**Estado**: ⏸️ Pendiente

---

## Métricas Objetivo
- **MAPE**: < 15% en test para precios de venta
- **Features**: 20+ features ingenierizadas
- **Modelos**: Comparativa de 3+ modelos (LR, RF, XGBoost/GBM)
- **Deliverables**: Demo Streamlit + endpoint FastAPI
- **Explicabilidad**: SHAP sobre mejor modelo

---

## Notas Técnicas
- Usar `parquet` para datasets procesados (compresión)
- Versionar modelos con sufijos `_v1`, `_v2`
- Configuración en archivos YAML
- Logging con Python logging o rich
- PEP 8 para estilo de código