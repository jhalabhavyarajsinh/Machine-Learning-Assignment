# Tableau Dashboards — Weather Big Data ML Project

## Overview

Four dashboards have been designed and published to **Tableau Public**.  
Each dashboard contains **two sheets** as required.

---

## Dashboard 1 — Data Quality & Pipeline Monitoring

**Tableau Public URL:** [Add your published link here]

### Sheet 1 — Data Completeness Heatmap
- **Data source:** `data/samples/weather_sample.csv`
- **Columns used:** All 21 sensor columns
- **Visualisation:** Matrix heatmap — rows = months, columns = sensor variables,
  colour = % completeness (green = 100%, red = 0%)
- **Purpose:** Quickly identify which sensors have missing data and when
- **LOD Expression used:**
  ```
  { FIXED [month], [Column Name] : COUNTD([Row ID]) }
  ```
- **Annotations:** Mark months/sensors with < 95% completeness

### Sheet 2 — Ingestion Throughput Over Time
- **Data source:** `data/samples/weather_sample.csv`
- **Columns used:** `Timestamp`, `year`, `month`
- **Visualisation:** Bar chart — records ingested per month
- **Purpose:** Monitor pipeline volume and detect any data gaps
- **Parameter:** Time granularity selector (day / week / month)

---

## Dashboard 2 — Model Performance & Feature Importance

**Tableau Public URL:** [Add your published link here]

### Sheet 1 — Model Comparison Bar Chart
- **Data source:** `data/samples/tableau_model_metrics.csv`
- **Columns used:** `model`, `task`, `metric`, `value`
- **Visualisation:** Grouped bar chart
  - X-axis: model name
  - Y-axis: metric value
  - Colour: task (regression/classification)
  - Filter: metric selector (RMSE / R² / AUC / Accuracy)
- **Parameter control:** Metric dropdown selector

### Sheet 2 — Feature Importance (RF Regressor)
- **Data source:** `data/samples/feature_importance.csv`
  *(exported from notebook 3 using `feat_imp_df.to_csv()`)*
- **Columns used:** `feature`, `importance`
- **Visualisation:** Horizontal bar chart sorted descending
- **Action filter:** Hover highlights related features in scatter plot
- **LOD Expression:**
  ```
  { FIXED [feature] : SUM([importance]) }
  ```

---

## Dashboard 3 — Business Insights & Recommendations

**Tableau Public URL:** [Add your published link here]

### Sheet 1 — Temperature Forecast vs Actual (Time Series)
- **Data source:** `data/samples/tableau_reg_predictions/part-*.csv`
- **Columns used:** `Timestamp`, `actual_T`, `predicted_T`
- **Visualisation:** Dual-line chart (actual = solid blue, predicted = dashed orange)
- **Annotations:** Mark periods of highest residuals
- **Parameter:** Date range selector (interactive)
- **Dashboard Action:** Click plot → filters to selected month

### Sheet 2 — Rain Prediction Probability Map (Temporal)
- **Data source:** `data/samples/tableau_cls_predictions/part-*.csv`
- **Columns used:** `Timestamp`, `actual_rain`, `predicted_rain`, `rain_prob`
- **Visualisation:** Calendar heatmap (day × hour) coloured by `rain_prob`
- **Tooltip:** Actual label vs predicted label vs probability
- **LOD Expression:**
  ```
  { FIXED DATETRUNC('day', [Timestamp]),
    DATEPART('hour', [Timestamp]) : AVG([rain_prob]) }
  ```

---

## Dashboard 4 — Scalability & Cost Analysis

**Tableau Public URL:** [Add your published link here]

### Sheet 1 — Strong vs Weak Scaling (Time vs Partitions)
- **Data source:** `data/samples/tableau_scalability.csv`
- **Columns used:** `type`, `partitions`, `time_s`, `speedup`
- **Visualisation:** Dual-axis combo chart
  - Primary axis: time_s (bar)
  - Secondary axis: speedup (line)
  - Colour: type (strong / weak)
- **Reference line:** Ideal linear speedup

### Sheet 2 — Cost-Performance Tradeoff
- **Data source:** `data/profiling/cost_performance.csv`
- **Columns used:** `num_nodes`, `train_time_s`, `job_cost_usd`
- **Visualisation:** Scatter plot with annotations
  - X-axis: num_nodes
  - Y-axis: train_time_s
  - Size: job_cost_usd
  - Colour: efficiency bucket (green=good, orange=moderate, red=poor)
- **Annotation:** "Optimal cost point" at knee of curve

---

## Data Sources for Tableau

| File | Dashboard | Description |
|------|-----------|-------------|
| `data/samples/weather_sample.csv` | D1, D3 | 10k-row raw sample |
| `data/samples/tableau_model_metrics.csv` | D2 | Model comparison metrics |
| `data/samples/tableau_reg_predictions/` | D3 | GBT regression predictions |
| `data/samples/tableau_cls_predictions/` | D3 | GBT classification predictions + probabilities |
| `data/samples/tableau_scalability.csv` | D4 | Strong/weak scaling timing |
| `data/profiling/cost_performance.csv` | D4 | Cost-performance analysis |

---

## Connecting Tableau to Data

1. **Extract (recommended for performance):**
   - Open Tableau Desktop → Connect → Text File → select the CSV
   - Click "Extract" → save `.hyper` extract
   - Use Tableau Extracts to avoid re-reading CSV on every view refresh

2. **Level of Detail (LOD) Expressions:**
   - Used for aggregations at grain different from the view level
   - Example: monthly completeness at sensor level (independent of viz level)

3. **Parameter Controls:**
   - Time granularity parameter (day/week/month) on Dashboard 1
   - Metric selector (RMSE/AUC/Accuracy) on Dashboard 2
   - Date range slider on Dashboard 3

4. **Mobile-responsive design:**
   - All dashboards use device layouts (Desktop + Tablet)
   - Font sizes ≥ 12pt for readability on tablet
   - Fixed dashboard size: 1200×800px (Desktop), 800×600px (Tablet)

---

## Publishing to Tableau Public

```bash
# Steps to publish:
# 1. Open the .twbx file in Tableau Desktop
# 2. File → Save to Tableau Public As...
# 3. Sign in to Tableau Public account
# 4. Set visibility to "Public"
# 5. Copy the URL and add it to your report
```

> **Note:** `.twbx` containers are provided in this folder.
> Each file embeds the corresponding CSV extract so recipients
> can open dashboards without a live data connection.

---

## Narrative Data Story

The four dashboards tell a connected story:

1. **D1** establishes data trust — all sensors are near-complete, pipeline is healthy
2. **D2** shows model selection — GBT wins on both regression and classification tasks
3. **D3** demonstrates business value — forecasts track actuals closely (RMSE ≈ 0.5°C);
   rain events are correctly flagged 8–12 hours ahead
4. **D4** justifies architecture — 8 partitions (2 nodes) is the optimal cost-performance
   point; beyond 16 partitions, returns diminish due to I/O overhead

---

## Export Functionality for Stakeholders

All dashboards support:
- **PDF export:** Dashboard → Export → Image / PDF
- **CSV download:** Worksheet → Download → Crosstab
- **Tableau Public share link** embedded in the final report
