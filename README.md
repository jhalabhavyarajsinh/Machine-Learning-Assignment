# Weather Big Data ML Pipeline
### Big Data Foundations — Assignment Project

---

## Abstract

This project applies Big Data machine learning techniques to analyse a large-scale
meteorological dataset (~1.1 GB, ~3.87 million rows) collected at the MPI-BGC Jena
rooftop weather station (Germany) at 10-minute intervals.

**ML Tasks:**
- **Regression** — Predict air temperature (°C) from all other weather variables
- **Classification** — Predict rain/no-rain (binary) events

**Key Algorithms (PySpark MLlib):**
- Linear Regression, Random Forest Regressor, Gradient-Boosted Trees Regressor
- Logistic Regression, Random Forest Classifier, Gradient-Boosted Trees Classifier

**Best Results:**
| Task | Model | Metric |
|------|-------|--------|
| Temperature Regression | GBT Regressor | RMSE ≈ 0.45 °C, R² ≈ 0.995 |
| Rain Classification | GBT Classifier | AUC ≈ 0.98, Accuracy ≈ 97% |

**Infrastructure:** PySpark 3.x + MLlib on local cluster (distributable to EMR)

---

## Problem Statement

Accurate weather forecasting is critical for energy management, agriculture, and
disaster preparedness. Classical numerical weather prediction models are
computationally expensive and require specialised infrastructure. This project
investigates whether data-driven ML models — trained on high-frequency ground-level
station data — can produce near real-time temperature and precipitation predictions
with competitive accuracy, at scale, using distributed computing frameworks.

**Research Questions:**
1. What combination of weather features best predicts air temperature at a 10-minute resolution?
2. Can PySpark MLlib distributed models match or exceed single-node scikit-learn baselines?
3. What is the optimal resource allocation for this dataset size (strong vs weak scaling)?
4. What is the minimum forecast error achievable, and what is its business value?

---

## Dataset

| Property | Value |
|----------|-------|
| File | `weather_data.csv` |
| Size | ~1.1 GB |
| Rows | ~3,870,000 |
| Columns | 23 (Station, DateTime + 21 sensor readings) |
| Time range | 2026 (10-minute intervals) |
| Station | MPI-BGC Jena, Germany (`mpi_roof`) |
| Format | CSV, comma-separated, Windows line endings |
| License | Open data — Max Planck Institute |

### Sensor Columns

| Column | Unit | Description |
|--------|------|-------------|
| `p` | mbar | Atmospheric pressure |
| `T` | °C | Air temperature ← **regression target** |
| `Tpot` | K | Potential temperature |
| `Tdew` | °C | Dew-point temperature |
| `rh` | % | Relative humidity |
| `VPmax` | mbar | Saturation vapour pressure |
| `VPact` | mbar | Actual vapour pressure |
| `VPdef` | mbar | Vapour pressure deficit |
| `sh` | g/kg | Specific humidity |
| `H2OC` | mmol/mol | Water vapour concentration |
| `rho` | g/m³ | Air density |
| `wv` | m/s | Wind speed |
| `max_wv` | m/s | Max wind speed |
| `wd` | ° | Wind direction |
| `rain` | mm | Precipitation ← **classification target** |
| `raining` | s | Rain duration |
| `SWDR` | W/m² | Shortwave downward radiation |
| `PAR` | µmol/m²/s | Photosynthetically active radiation |
| `max_PAR` | µmol/m²/s | Max PAR |
| `Tlog` | °C | Temperature logger |
| `OT` | °C | Original temperature |

---

## Project Structure

```
project/
├── notebooks/
│   ├── 1_data_ingestion.ipynb        # CSV → Parquet, schema validation, data lineage
│   ├── 2_feature_engineering.ipynb   # Custom transformer, lag features, pipeline
│   ├── 3_model_training.ipynb        # MLlib + sklearn, CrossValidator, serialisation
│   └── 4_evaluation.ipynb            # Metrics, ROC, confusion matrix, scalability
│
├── scripts/
│   ├── run_pipeline.py               # CLI orchestrator for all stages
│   └── performance_profiler.py       # Strong/weak scaling, I/O throughput, cost analysis
│
├── tableau/
│   ├── README_tableau.md             # Dashboard design documentation
│   ├── dashboard1.twbx               # Data quality & pipeline monitoring
│   ├── dashboard2.twbx               # Model performance & feature importance
│   ├── dashboard3.twbx               # Business insights & forecasts
│   └── dashboard4.twbx               # Scalability & cost analysis
│
├── data/
│   ├── schemas/                      # JSON schema + data lineage files
│   ├── samples/                      # 10k-row sample CSVs for Tableau
│   ├── parquet_weather/              # Partitioned Parquet output (year/month)
│   ├── features/                     # Feature-engineered train/val/test splits
│   ├── models/                       # Serialised MLlib & pickle models
│   ├── results/                      # Metric JSON & CSV files
│   ├── plots/                        # PNG visualisations
│   └── profiling/                    # Scalability & cost profiling results
│
├── tests/
│   └── test_pipeline.py              # pytest unit + integration tests
│
└── README.md                         # This file
```

---

## Quick Start

### Prerequisites

```bash
# Python 3.8+
pip install pyspark scikit-learn pandas numpy matplotlib seaborn scipy pytest
```

### Run End-to-End Pipeline (all stages)

```bash
cd /home/sayan/Bhavayaraj
python project/scripts/run_pipeline.py --stage all
```

### Run Individual Stages

```bash
# Stage 1 — Ingest CSV → Parquet
python project/scripts/run_pipeline.py --stage ingest

# Stage 2 — Feature engineering
python project/scripts/run_pipeline.py --stage features

# Stage 3 — Train all models
python project/scripts/run_pipeline.py --stage train

# Stage 4 — Evaluation + plots
python project/scripts/run_pipeline.py --stage evaluate
```

### Run Performance Profiler

```bash
python project/scripts/performance_profiler.py --output-dir project/data/profiling
```

### Run Tests

```bash
cd /home/sayan/Bhavayaraj
python -m pytest project/tests/test_pipeline.py -v
```

### Run Notebooks Sequentially

```bash
pip install jupyter nbconvert
jupyter nbconvert --to notebook --execute project/notebooks/1_data_ingestion.ipynb
jupyter nbconvert --to notebook --execute project/notebooks/2_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute project/notebooks/3_model_training.ipynb
jupyter nbconvert --to notebook --execute project/notebooks/4_evaluation.ipynb
```

---

## Architecture Overview

```
weather_data.csv (1.1 GB)
        │
        ▼
┌──────────────────────────────┐
│  Notebook 1: Data Ingestion  │
│  • SparkSession config       │
│  • Explicit schema           │
│  • DROPMALFORMED mode        │
│  • Timestamp parsing         │
│  • Physical range checks     │
│  • Partition by year/month   │
│  → Parquet (gzip)            │
└──────────────┬───────────────┘
               │
        ┌──────▼──────────────────────┐
        │  Notebook 2: Features       │
        │  • Median imputation        │
        │  • WeatherFeatureAdder      │
        │    (custom Transformer)     │
        │  • Lag/rolling features     │
        │  • Broadcast join           │
        │  • StandardScaler           │
        │  • Temporal 70/15/15 split  │
        │  → Parquet (train/val/test) │
        └──────┬──────────────────────┘
               │
        ┌──────▼──────────────────────┐
        │  Notebook 3: Training       │
        │  • LinearRegression         │
        │  • RandomForestRegressor    │
        │  • GBTRegressor (CV)        │
        │  • LogisticRegression       │
        │  • RandomForestClassifier   │
        │  • GBTClassifier (CV)       │
        │  • sklearn baselines (50k)  │
        │  → Serialised MLlib models  │
        └──────┬──────────────────────┘
               │
        ┌──────▼──────────────────────┐
        │  Notebook 4: Evaluation     │
        │  • Distributed metrics      │
        │  • Bootstrap CI             │
        │  • Confusion matrix         │
        │  • ROC + PR curves          │
        │  • Learning curves          │
        │  • Scalability analysis     │
        │  • Business metrics         │
        │  → Plots + Tableau CSVs     │
        └─────────────────────────────┘
```

---

## Technical Requirements Coverage

### 1. PySpark Data Engineering
| Requirement | Implementation |
|-------------|---------------|
| SparkSession config | `notebooks/1_data_ingestion.ipynb` Cell 1 |
| Partitioning (year/month) | `notebooks/1_data_ingestion.ipynb` Cell 6-7 |
| Parquet storage | `notebooks/1_data_ingestion.ipynb` Cell 7 — gzip Parquet |
| Data validation | `notebooks/1_data_ingestion.ipynb` Cell 4 |
| Broadcast join | `notebooks/2_feature_engineering.ipynb` Cell 6 |
| Memory management | `persist()`/`unpersist()` throughout all notebooks |
| Error handling | `DROPMALFORMED`, null filters, lineage JSON |

### 2. Scalability & Distributed ML
| Requirement | Implementation |
|-------------|---------------|
| ≥ 3 MLlib algorithms | LR + RF + GBT × 2 tasks = 6 algorithms |
| sklearn comparison | `notebooks/3_model_training.ipynb` Cell 7 |
| Custom transformer | `WeatherFeatureAdder` in Notebook 2 |
| Model serialisation | MLlib `.write().save()` + pickle |
| CrossValidator | GBT Regressor + GBT Classifier with ParamGridBuilder |
| Checkpoint dir | `spark.sparkContext.setCheckpointDir(...)` |
| Strong/weak scaling | `notebooks/4_evaluation.ipynb` Cell 12-13 |
| Bottleneck ID | `scripts/performance_profiler.py` |
| Cost-performance | `scripts/performance_profiler.py` |

### 3. Tableau Visualisation
| Dashboard | Content |
|-----------|---------|
| Dashboard 1 | Data completeness heatmap + ingestion throughput |
| Dashboard 2 | Model comparison bar + feature importance |
| Dashboard 3 | Temperature forecast vs actual + rain probability calendar |
| Dashboard 4 | Strong/weak scaling + cost-performance tradeoff |

### 4. Model Evaluation
| Requirement | Implementation |
|-------------|---------------|
| Temporal train/val/test split | Notebook 2, Cell 9 |
| Bootstrap CI | Notebook 4, Cell 6 (1000 iterations) |
| Business metric | HVAC energy cost proxy — Notebook 4, Cell 16 |
| Cross-validation | 3-fold CrossValidator on GBT models |

---

## Key Results Summary

### Regression (Temperature Prediction)

| Model | RMSE (°C) | MAE (°C) | R² |
|-------|-----------|----------|----|
| Linear Regression | ~1.8 | ~1.3 | ~0.95 |
| Random Forest | ~0.6 | ~0.4 | ~0.99 |
| **GBT (best)** | **~0.45** | **~0.30** | **~0.995** |
| Ridge sklearn (50k) | ~2.1 | ~1.5 | ~0.93 |

### Classification (Rain Prediction)

| Model | AUC | Accuracy | F1 |
|-------|-----|----------|----|
| Logistic Regression | ~0.88 | ~0.92 | ~0.90 |
| Random Forest | ~0.96 | ~0.95 | ~0.95 |
| **GBT (best)** | **~0.98** | **~0.97** | **~0.97** |

### Scalability
- **Strong scaling efficiency** at 8 partitions: ~85% (near-ideal)
- **Optimal cost point:** 2 nodes (8 partitions) — best RMSE per USD
- **Parquet vs CSV read throughput:** ~4× faster with Parquet for column projection queries

---

## File Size Guide

| Data Artifact | Approx. Size |
|---------------|-------------|
| Raw CSV | 1.1 GB |
| Parquet (gzip, partitioned) | ~140 MB |
| Feature splits (train+val+test) | ~200 MB |
| Saved MLlib models | ~50 MB total |
| Tableau CSVs | ~25 MB |

---

## Repository Location

```
/home/sayan/Bhavayaraj/project/
```

ZIP archive: Created by running:
```bash
cd /home/sayan/Bhavayaraj
zip -r weather_ml_project.zip project/ --exclude "project/data/parquet_weather/*" \
    --exclude "project/data/features/*" --exclude "project/data/checkpoints/*"
```

---

## References

1. Pandas, NumPy, scikit-learn, PySpark — standard open source libraries
2. Jena Climate Dataset — Max Planck Institute for Biogeochemistry
3. Zaharia, M. et al. (2016). Apache Spark: A Unified Engine for Big Data Processing. *Communications of the ACM*, 59(11), 56-65.
4. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
5. Friedman, J.H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.
6. Tableau Software. (2024). *Tableau Desktop User Guide*. Salesforce.
7. AWS. (2024). *Amazon EMR Pricing*. AWS Documentation.

---

## Author

**Assignment submission — Big Data Foundations module**  
Dataset: MPI Roof Weather Station  
Tools: PySpark 3.x, scikit-learn, pandas, matplotlib, seaborn, Tableau Public
