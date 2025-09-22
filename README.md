# 🏠 Argentina Real Estate Price Prediction

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)](https://streamlit.io/)
[![MAPE](https://img.shields.io/badge/MAPE-8.22%25-brightgreen.svg)](https://github.com/LeooNic/argentina-real-estate-prediction)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**End-to-end Machine Learning system for predicting real estate prices in Argentina with 8.22% MAPE accuracy**

Developed by **Leonel Nicotra** | [LinkedIn](https://www.linkedin.com/in/leonel-nicotra-4005b0243/) | [GitHub](https://github.com/LeooNic)

---

## 📊 Project Overview

This project implements a complete **Machine Learning pipeline** for predicting real estate prices across Argentina, featuring:

- **🎯 High Accuracy**: 8.22% MAPE (well below 15% target)
- **🔬 26 Engineered Features**: Advanced feature engineering including geospatial data
- **🌐 Production Ready**: FastAPI backend + Streamlit frontend
- **📈 Model Interpretability**: Complete SHAP analysis and business insights
- **🗺️ Geospatial Intelligence**: OSM integration for location-based features

### 🏆 Key Achievements
- ✅ **MAPE: 8.22%** (Target: <15%)
- ✅ **R²: 0.9223** (Excellent predictive power)
- ✅ **134,804 properties** analyzed across Argentina
- ✅ **26+ features** engineered from raw data
- ✅ **Production deployment** with API and web interface

---

## 🛠️ Technology Stack

| Category | Technologies |
|----------|-------------|
| **Core ML** | scikit-learn, Random Forest, XGBoost |
| **Data Science** | Pandas, NumPy, Scipy |
| **Geospatial** | GeoPandas, OSMnx, Geopy |
| **Visualization** | Matplotlib, Plotly, Seaborn |
| **Model Analysis** | SHAP, Optuna |
| **Backend API** | FastAPI, Pydantic, Uvicorn |
| **Frontend** | Streamlit |
| **Development** | Python 3.11, Jupyter |

---

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/LeooNic/argentina-real-estate-prediction.git
cd argentina-real-estate-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Applications
```bash
# Start both FastAPI and Streamlit
python run_apps.py

# Or individually:
# FastAPI: uvicorn api.app:app --reload --port 8000
# Streamlit: streamlit run streamlit_app/app.py --server.port 8501
```

### 4. Access Applications
- **🔗 FastAPI Docs**: http://localhost:8000/docs
- **🖥️ Streamlit App**: http://localhost:8501

---

## 📁 Project Structure

```
├── 📁 api/                  # FastAPI backend
│   └── app.py              # Main API application
├── 📁 streamlit_app/       # Streamlit frontend
│   └── app.py              # Web interface
├── 📁 src/                 # Core source code
│   ├── data/               # Data processing modules
│   ├── models/             # ML model implementations
│   ├── evaluation/         # Model evaluation and metrics
│   └── utils/              # Utility functions
├── 📁 scripts/             # Execution scripts
├── 📁 notebooks/           # Jupyter analysis notebooks
├── 📁 models/              # Trained models and artifacts
├── 📁 data/                # Dataset storage
├── 📁 docs/                # Documentation and reports
├── 📁 tests/               # Unit and integration tests
├── 📁 images/              # Screenshots and visualizations for README
└── 📁 static/              # Generated plots and visualizations
```

---

## 🔬 Model Performance

### 📈 Results Summary
| Metric | Value | Target |
|--------|-------|--------|
| **MAPE** | **8.22%** | <15% ✅ |
| **R²** | **0.9223** | >0.8 ✅ |
| **MAE** | $8,641 | - |
| **Features** | 26 | 20+ ✅ |

### 🏆 Model Comparison
| Model | MAPE | R² Score |
|-------|------|----------|
| **Random Forest** | **8.22%** | **0.9223** |
| Gradient Boosting | 2.44% | 0.997 |
| Ridge Regression | 24.26% | 0.789 |
| Linear Regression | 24.26% | 0.789 |

### 🎯 Top 5 Most Important Features
1. **price_per_room** (30.14%) - Price per room ratio
2. **bathrooms** (28.04%) - Number of bathrooms
3. **rooms** (13.80%) - Total number of rooms
4. **surface_total** (8.61%) - Total property surface
5. **neighborhood_encoded** (6.10%) - Encoded neighborhood

---

## 🗺️ Dataset & Features

### 📊 Dataset Overview
- **Size**: 134,804 properties (904MB original)
- **Coverage**: Argentina-wide (Buenos Aires 78.5%, Córdoba 8.2%, Rosario 4.1%)
- **Quality**: 86.4% data cleaning rate, 0% missing values in final dataset

### 🔧 Feature Engineering (26 Features Total)
- **🏠 Property Features**: rooms, bathrooms, surface_total, surface_covered
- **🗺️ Location Features**: neighborhood encoding, latitude, longitude
- **💰 Price Features**: price_per_m2, price_per_room, bathroom_density
- **📅 Temporal Features**: publish_year, publish_month, seasonal encoding
- **🏢 Categorical**: property_type, operation_type (one-hot encoded)

---

## 🔍 Model Interpretability

### 📊 Feature Importance Analysis
![Feature Importance Comparison](images/feature_importance.png)
*Model-based vs Permutation importance validation showing price_per_room as the dominant predictor*

### 📈 Residual Analysis
![Residual Analysis](images/residual_analysis.png)
*Comprehensive residual analysis confirming model reliability and normal error distribution*

### 🧠 SHAP Analysis
- **Complete interpretability** with SHAP values for every prediction
- **Feature importance validation** using permutation importance
- **Business insights** extracted from model explanations
- **Residual analysis** confirming model reliability

### 💡 Key Business Insights
1. **Price per room** is the strongest price predictor (30% importance)
2. **Top 5 features** explain 86.7% of all model decisions
3. **Bathroom count** is more critical than bedroom count
4. **Location encoding** accounts for 32% of prediction impact
5. **Model performs consistently** across all price ranges

---

## 🌐 API Documentation

### 🔗 FastAPI Endpoints

#### `POST /predict`
Predict property price with confidence intervals
```json
{
  "surface_total": 120,
  "rooms": 3,
  "bathrooms": 2,
  "property_type": "apartment",
  "neighborhood": "Palermo",
  "latitude": -34.5755,
  "longitude": -58.4370
}
```

#### `GET /model-info`
Get model metadata and performance metrics

#### `GET /health`
Health check endpoint

### 📱 Streamlit Interface
- **Interactive prediction** with real-time results
- **Model explanations** with SHAP visualizations
- **Performance dashboard** with key metrics
- **Feature importance** interactive charts

---

## 🧪 Testing & Validation

### ✅ Model Validation
- **Cross-validation**: Geographic GroupKFold (prevents data leakage)
- **Time-series validation**: Temporal split validation
- **Residual analysis**: Normal distribution, no systematic bias
- **Feature validation**: Correlation analysis, multicollinearity check

### 🔬 Quality Assurance
- **Data quality**: 99.8% valid coordinates, logical consistency
- **Model robustness**: Tested across property types and price ranges
- **Error analysis**: Detailed residual analysis by segments
- **Production readiness**: Complete testing suite

---

## 📈 Performance Monitoring

### 🎯 Monitoring Strategy
- **Feature drift detection** on top 5 features
- **Model performance tracking** with MAPE thresholds
- **Prediction confidence scoring** for edge cases
- **Geographic performance analysis** by region

### 🔄 Retraining Strategy
- **Quarterly retraining** recommended
- **Automatic drift detection** triggers
- **A/B testing framework** for model updates
- **Rollback procedures** for performance degradation

---

## 📖 Documentation

| Document | Description |
|----------|-------------|
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Complete development timeline |
| [`docs/reports/`](docs/reports/) | Detailed analysis reports |
| [`notebooks/`](notebooks/) | Jupyter analysis notebooks |
| [`static/plots/`](static/plots/) | Generated visualizations |

---

## 🔮 Future Improvements

### 🚀 Planned Enhancements
- [ ] **XGBoost ensemble** for improved accuracy
- [ ] **Real-time data integration** with property portals
- [ ] **Advanced geospatial features** (walkability, amenities)
- [ ] **Deep learning models** for image analysis
- [ ] **Multi-city specialized models** for regional optimization

### 🛠️ Technical Roadmap
- [ ] **Model versioning** with MLflow
- [ ] **CI/CD pipeline** with GitHub Actions
- [ ] **Docker containerization** for easy deployment
- [ ] **Monitoring dashboard** with Grafana
- [ ] **A/B testing framework** for model comparison

---

## 👨‍💻 About the Developer

**Leonel Nicotra**
*Machine Learning Engineer & Data Scientist*

📧 **Email**: leonelnicotra97@gmail.com
💼 **LinkedIn**: [linkedin.com/in/leonel-nicotra-4005b0243/](https://www.linkedin.com/in/leonel-nicotra-4005b0243/)
🐙 **GitHub**: [github.com/LeooNic](https://github.com/LeooNic)

### 🎓 Skills Demonstrated
- **End-to-end ML Pipeline**: From data ingestion to production deployment
- **Advanced Feature Engineering**: Geospatial, temporal, and derived features
- **Model Interpretability**: SHAP analysis and business insights
- **Production Deployment**: FastAPI + Streamlit with proper architecture
- **Code Quality**: Professional structure, documentation, and testing

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **OpenStreetMap** for geospatial data
- **Scikit-learn** community for ML tools
- **SHAP** team for interpretability framework
- **FastAPI** and **Streamlit** for deployment frameworks

---

<div align="center">

**⭐ If this project helped you, please give it a star! ⭐**

*Built with ❤️ by Leonel Nicotra*

</div>