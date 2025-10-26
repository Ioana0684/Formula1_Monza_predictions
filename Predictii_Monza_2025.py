import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# încărcăm modelul și lista de features
model, base_features = joblib.load("f1_model.pkl")

# încărcăm fișierul țintă
target = pd.read_csv("f1_target_grid_2025_monza.csv")
# Adăugăm și features din weather + strategy
extra_features = [
    "rain_flag","avg_air_temp","avg_track_temp","avg_wind_speed",
    "fp_best_lap_seconds","fp_top3_mean_seconds","fp_lap_count","fp_pit_in_count"
]
features = [
    'grid','last5_points','last5_avg_finish','last5_avg_grid','dnfs_pct',
    'rain_flag','avg_air_temp','avg_track_temp','avg_wind_speed',
    'fp_best_lap_seconds','fp_top3_mean_seconds','fp_lap_count','fp_pit_in_count'
]

# Încărcăm fișierele
target = pd.read_csv("f1_target_grid_2025_monza.csv")
weather = pd.read_csv("live_weather.csv")
strategy = pd.read_csv("live_strategy.csv")

#  Feature engineering din weather
rain_flag = int(weather["Rainfall"].sum() > 0)
avg_air_temp = weather["AirTemp"].mean()
avg_track_temp = weather["TrackTemp"].mean()
avg_wind_speed = weather["WindSpeed"].mean()

target["rain_flag"] = rain_flag
target["avg_air_temp"] = avg_air_temp
target["avg_track_temp"] = avg_track_temp
target["avg_wind_speed"] = avg_wind_speed

#  Join cu strategia per pilot
target = target.merge(
    strategy,
    left_on="driver", right_on="Driver",
    how="left"
).drop(columns=["Driver"])

# completăm coloanele lipsă cu mediană
for col in features:
    if col not in target.columns:
        target[col] = target[col].median() if col in target else 0

Xt = target[features].fillna(0)

# predicții
target["proba_top10"] = model.predict_proba(Xt)[:, 1]

# grafic
plt.figure(figsize=(12,6))
target.sort_values("proba_top10", ascending=False, inplace=True)

plt.bar(target["driver"], target["proba_top10"])
plt.xticks(rotation=90)
plt.ylabel("Probabilitate Top10")
plt.title("Probabilitate Top10 – Monza 2025")

for i, v in enumerate(target["proba_top10"]):
    plt.text(i, v + 0.01, f"{v:.2f}", ha = "center", fontsize=8)

plt.tight_layout()
plt.show()

target.to_csv("predictions_monza2025.csv", index=False)
print("✅ Rezultatele salvate în predictions_monza2025.csv")