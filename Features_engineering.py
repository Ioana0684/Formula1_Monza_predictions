import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import joblib

# Încărcăm datele curățate
train = pd.read_csv("train_curatat.csv")

# target simplu
train['top10'] = (train['finish_position'] <= 10).astype(int)
#adaugam features extra
extra_features = [
    "rain_flag","avg_air_temp","avg_track_temp","avg_wind_speed",
    "fp_best_lap_seconds","fp_top3_mean_seconds","fp_lap_count","fp_pit_in_count"
]
for col in extra_features:
    if col not in train.columns:
        train[col] = 0  # fallback (că nu ai live data pentru trecut)

# features de bază
features = ['grid', 'last5_points', 'last5_avg_finish', 'last5_avg_grid', 'dnfs_pct'] + extra_features
X = train[features].fillna(train[features].median())
y = train['top10']

# split + model
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

proba = model.predict_proba(X_val)[:, 1]
print("AUC:", roc_auc_score(y_val, proba))

# salvăm pentru folosire în Predictii
import joblib
joblib.dump((model, features), "f1_model.pkl")
print("✅ Model salvat cu features extinse f1_model.pkl")