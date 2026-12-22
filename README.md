# Spotify Recommendation with XGBoost

A notebook that predicts whether a listener will like a Spotify track from its audio features (danceability, energy, loudness, tempo, and so on). It is treated as a binary classification problem and solved with XGBoost, with logistic regression as a comparison.

Based on this Kaggle notebook:  
[Spotify Recommendation with XGBoost](https://www.kaggle.com/code/muneebullahmuneeb/spotify-recommendation-with-xgboost) by [muneebullahmuneeb](https://www.kaggle.com/muneebullahmuneeb).

## Data

`data.csv` has 195 tracks from a single listener: 100 liked (`liked = 1`) and 95 disliked (`liked = 0`), with audio features from the Spotify API. The file is not included in this repo.

## Result

Scores on the 20% stratified test split (`random_state=42`), copied from the notebook output:

| Model | Accuracy | F1 (weighted) | ROC-AUC |
|---|---|---|---|
| XGBoost | 0.974359 | 0.974325 | 0.989474 |
| Logistic Regression | 0.794872 | 0.794058 | 0.915789 |

The dataset is small and comes from one listener, so these numbers only describe that listener's taste.

## Approach

1. Drop `time_signature` and `duration_ms`.
2. EDA: tempo vs danceability scatterplot, correlation heatmap.
3. Cap outliers in `instrumentalness` and `liveness` with the IQR rule.
4. Quantile-transform `liveness`, `loudness`, `valence` and `tempo` to reduce skew.
5. Train XGBoost (200 trees, max depth 5, learning rate 0.1) and logistic regression, then compare.

## Files

| File | Description |
|---|---|
| `spotify_reccomendation(xgboost).ipynb` | The full notebook with outputs |

## How to run

Install `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` and `xgboost`, put `data.csv` next to the notebook, and run the cells in order.
