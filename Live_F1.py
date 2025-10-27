import fastf1
import pandas as pd
import os

os.makedirs("f1_cache", exist_ok=True)
fastf1.Cache.enable_cache("f1_cache")

#1.Activez cache-ul local pentru FastF1
fastf1.Cache.enable_cache('f1_cache') #salvez datele intr-un folder local

#Alegem sesiunea sesiunii
gp_name = 'Monza'
year = 2025
session_type = 'FP1'
print(f"Descarc datele meteo pentru {gp_name} {year} - {session_type}...")

#3. Descarcam datele sesiunii
session = fastf1.get_session(year, gp_name, session_type)
session.load(laps = True, telemetry = False)

#4.Extragem clasamentul
results = session.results
df_results = results[['DriverNumber','Abbreviation','FullName','TeamName',
                      'ClassifiedPosition','GridPosition','Status','Points']]
df_results.to_csv("live_results.csv", index=False)
print(" Clasament salvat: live_results.csv")



#5.Extragem timpii de tururi
laps = session.laps
df_laps = laps[['Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife', 'FreshTyre', 'PitOutTime']]
df_laps["LapTimeSeconds"] = df_laps["LapTime"].dt.total_seconds()
df_laps.to_csv("live_laps.csv", index=False)
print(" Timpi tururi salvați: live_laps.csv")

# 5.Feature engineering: strategie per pilot

def to_seconds(td):
    if pd.isna(td): return None
    return td.total_seconds() if hasattr(td, "total_seconds") else pd.to_timedelta(td).total_seconds()

features_list = []

for drv, group in df_laps.groupby("Driver"):
    best = group["LapTime"].min()
    best_sec = to_seconds(best)

    # top 3 laps average
    top3 = group["LapTime"].dropna().sort_values().head(3)
    top3_sec = top3.apply(to_seconds).mean() if not top3.empty else None

    lap_count = len(group)
    pit_in_count = group["PitOutTime"].notna().sum()

    features_list.append({
        "Driver": drv,
        "fp_best_lap_seconds": best_sec,
        "fp_top3_mean_seconds": top3_sec,
        "fp_lap_count": lap_count,
        "fp_pit_in_count": pit_in_count
    })

df_strategy = pd.DataFrame(features_list)
print("\n🔎 Strategie per pilot (primele rânduri):")
print(df_strategy.head())

# Salvăm și aceste features
df_strategy.to_csv("live_strategy.csv", index=False)
print(" Date strategie salvate: live_strategy.csv")

# Extragem datele meteo
weather = session.weather_data
print(" Coloane disponibile:", weather.columns)
print(weather.head())

# 5. Feature engineering simplu
rain_flag = int(weather["Rainfall"].sum() > 0)
avg_air_temp = weather["AirTemp"].mean()
avg_track_temp = weather["TrackTemp"].mean()
avg_wind_speed = weather["WindSpeed"].mean()

print("\nRain flag:", rain_flag)
print(" Avg air temp:", avg_air_temp)
print(" Avg track temp:", avg_track_temp)
print(" Avg wind speed:", avg_wind_speed)

#7.salvam in CSV pentru integrare cu modelul ML
df_results.to_csv('live_results.csv', index = False)
df_laps.to_csv('live_laps.csv', index = False)
weather.to_csv("live_weather.csv", index=False)

print("Datele au fost salvate: live_results.csv, live_laps.csv, live_weather.csv")


