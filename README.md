# Assignment 2 (Topic 23): Crowd Management to Crowd Safety, Risk-Based Planning and Organiser Accountability

**Student:** Manik  |  **Roll No.:** 12413028  
**Course:** UDS051 Data Mining and Visualization, IIIT Sonepat  
**Submitted to:** Dr. Mukesh Mann, Assistant Professor

The dataset is synthetic. It is generated in Python with `np.random.seed(12413028)` (my roll number), so every run produces the same numbers. The raw files deliberately contain realistic problems (missing values, impossible entries, duplicates, mismatched keys, conflicting records) so that the preprocessing has real work to do.

## How to run

```bash
pip install -r requirements.txt
python crowd_safety_analysis.py
```

The run writes `data/`, `figures/` (300 dpi PNGs, fig5 = executive dashboard) and prints the full log. The log from my run is saved in `outputs/console_output.txt`.

## What the script covers

1. Problem formulation, hypotheses, universe and sample
2. Exploring the CSV files and nested JSON (`pd.json_normalize`), plus a veracity audit
3. Preprocessing: mean, median, k-NN and regression imputation compared by RMSE; Z-score vs Tukey IQR outliers; smoothing by binning; schema integration; entity and conflict resolution; redundancy checks (Pearson r, chi-square, Cramer's V)
4. A leakage-free scikit-learn `Pipeline` + `ColumnTransformer`, compared against preprocessing before CV and against a post-outcome (leaky) variable
5. PCA, a hand-written Haar wavelet, parametric regression, k-Means, stratified vs simple random sampling, robust scaling, entropy-based supervised discretisation
6. An OLAP cube: roll-up, drill-down, slice, dice, pivot
7. Histograms, ECDF, box and violin plots, correlation heatmap, one-way ANOVA (with Levene and Kruskal-Wallis checks), and the executive dashboard

## Raw data sources

`venues.csv` (venue registry), `events.csv` (organiser filings), `incident_reports.json` (police and SDMA), `gate_sensor.csv` (minute-level density)
