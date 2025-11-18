import numpy as np
import pandas as pd
import math, random
from datetime import datetime

# --- Configuration ---
np.random.seed(42)
random.seed(42)

suppliers = ["Ferrari", "Mercedes", "Renault", "Honda"]
n_pus_per_supplier = 6
max_races = 20
laps_range = (50, 71)
track_types = ["StreetCircuit", "PermanentCircuit", "HighAltitude"]

components = ["ICE", "Turbo", "MGU_K", "MGU_H", "ES", "CE"]
comp_perf_weight = {
    "ICE": 0.35, "Turbo": 0.25, "MGU_K": 0.15, "MGU_H": 0.1, "ES": 0.1, "CE": 0.05
}

supplier_params = {
    "Ferrari":  {"quality":1.00, "thermal_res":1.05, "mech_res":1.00, "elect_res":1.00},
    "Mercedes": {"quality":1.00, "thermal_res":1.02, "mech_res":1.03, "elect_res":1.01},
    "Renault":  {"quality":0.95, "thermal_res":0.95, "mech_res":0.96, "elect_res":0.97},
    "Honda":    {"quality":0.98, "thermal_res":0.98, "mech_res":0.97, "elect_res":0.99},
}

# --- Simulation Core ---
def simulate_pu(pu_id, supplier):
    params = supplier_params[supplier]
    health = {c: 1.0 for c in components}
    race_rows = []
    lap_rows = []
    race_count = 0
    failure_occurred = False
    fragility = {c: np.random.normal(1.0, 0.03) for c in components}
    named_failure = None

    while race_count < max_races and not failure_occurred:
        race_count += 1
        laps = np.random.randint(laps_range[0], laps_range[1])
        track_type = np.random.choice(track_types, p=[0.35,0.5,0.15])
        ambient_temp = np.random.uniform(10,40)
        humidity = np.random.uniform(10,90)
        air_pressure = np.random.normal(1013, 8)
        base_aggression = np.clip(np.random.normal(0.6, 0.15), 0.3, 1.0)
        cooling_eff = np.clip(np.random.normal(1.0, 0.08), 0.7, 1.2)

        lap_rpms=[]; lap_throttles=[]; lap_oil_temps=[]; lap_exhaust_temps=[]; lap_vibs=[]; lap_ers_deploy=[]

        for lap in range(1, laps+1):
            # --- Time-dependent aggression strategy ---
            lap_fraction = lap / laps
            strategy_factor = 1 / (1 + np.exp(-10*(lap_fraction - 0.6)))  # starts low, ramps up ~60% lap
            lap_aggression = np.clip(base_aggression * (0.7 + 0.3*strategy_factor) + np.random.normal(0,0.03), 0.3, 1.0)

            # --- Small per-lap fluctuations ---
            lap_ambient_temp = ambient_temp + np.random.normal(0, 0.5)  # ±0.5°C
            lap_humidity = humidity + np.random.normal(0, 1)             # ±1%

            # --- Lap-level signals ---
            lap_intensity = lap_aggression * (1.0 + 0.05*math.sin(lap/3.0))
            rpm = np.clip(11000 + 2500*lap_intensity + np.random.normal(0,300), 6000, 15500)
            throttle = np.clip(0.5 + 0.5*lap_intensity + np.random.normal(0,0.05), 0.2, 1.0)
            oil_temp = lap_ambient_temp + 50*lap_intensity + 10*(1.0 - cooling_eff) + np.random.normal(0,2)
            exhaust_temp = lap_ambient_temp + 400*lap_intensity + 30*(1.0 - cooling_eff) + np.random.normal(0,10)
            vib = 0.05 + 0.00008*rpm + 0.02*(1.0 - np.mean([health[c] for c in ["ICE","Turbo"]])) + np.random.normal(0,0.01)
            ers_deploy = np.clip(0.25 + 0.6*lap_intensity - 0.3*(1.0-health["ES"]), 0.0, 1.0)

            lap_rpms.append(rpm); lap_throttles.append(throttle)
            lap_oil_temps.append(oil_temp); lap_exhaust_temps.append(exhaust_temp)
            lap_vibs.append(vib); lap_ers_deploy.append(ers_deploy)

            lap_rows.append({
                "pu_id": pu_id, "supplier": supplier, "race_number": race_count,
                "lap": lap, "laps_in_race": laps, "track_type": track_type,
                "ambient_temp": lap_ambient_temp, "humidity": lap_humidity, "air_pressure": air_pressure,
                "aggression": lap_aggression, "cooling_eff": cooling_eff, "rpm": rpm,
                "throttle": throttle, "oil_temp": oil_temp, "exhaust_temp": exhaust_temp,
                "vibration": vib, "ers_deploy": ers_deploy,
                **{f"{c}_health": health[c] for c in components},
            })

            # Sudden failure check
            for c in components:
                prob_blow = 1e-5 + 1e-4*(1.0-health[c]) + 1e-5*max(0,(vib-0.2)) + 1e-5*max(0,(exhaust_temp-900)/200)
                if np.random.rand() < prob_blow:
                    failure_occurred = True
                    named_failure = {"cause":c, "lap":lap}
                    break
            if failure_occurred:
                break

        # --- Race-level aggregation ---
        avg_rpm = np.mean(lap_rpms) if lap_rpms else np.nan
        avg_oil_temp = np.mean(lap_oil_temps) if lap_oil_temps else np.nan
        avg_vib = np.mean(lap_vibs) if lap_vibs else np.nan
        avg_ers = np.mean(lap_ers_deploy) if lap_ers_deploy else np.nan

        # Component degradation
        damage = {}
        for c in components:
            if c == "ICE": thermal_sens, mech_sens, elec_sens = 1.0, 1.1, 0.05
            elif c == "Turbo": thermal_sens, mech_sens, elec_sens = 1.3, 1.2, 0.02
            elif c == "MGU_K": thermal_sens, mech_sens, elec_sens = 0.7, 0.6, 1.2
            elif c == "MGU_H": thermal_sens, mech_sens, elec_sens = 0.9, 0.8, 1.1
            elif c == "ES": thermal_sens, mech_sens, elec_sens = 0.6, 0.3, 1.4
            elif c == "CE": thermal_sens, mech_sens, elec_sens = 1.1, 0.2, 0.9

            temp_driver = math.exp((avg_oil_temp - 90)/120.0)
            rpm_driver = (avg_rpm/11000.0)**2.0
            sup_scale = params["quality"] * fragility[c]
            base_damage = 1e-3

            delta = base_damage + sup_scale * (
                thermal_sens*temp_driver*0.002 + mech_sens*rpm_driver*0.001 +
                elec_sens*avg_ers*0.001 + avg_vib*0.0008
            )
            if track_type == "HighAltitude": delta *= 1.05
            if track_type == "StreetCircuit": delta *= 1.08
            delta *= (1.0 + max(0, (lap_ambient_temp-25)/100.0)) * (1.0 + (1.0 - cooling_eff)*0.2)
            damage[c] = delta
            health[c] = max(0.0, health[c] - delta)

        # Performance index & failure check
        perf_index = sum([comp_perf_weight[c] * health[c] for c in components])
        failure_in_race, failure_reason, failure_lap = False, None, None
        for c in components:
            if health[c] < 0.25:
                failure_in_race, failure_reason, failure_lap = True, c, laps
                failure_occurred = True
                break
        if named_failure is not None:
            failure_in_race, failure_reason, failure_lap = True, named_failure["cause"], named_failure["lap"]
            named_failure = None

        race_rows.append({
            "pu_id": pu_id, "supplier": supplier, "race_number": race_count, "laps": laps,
            "track_type": track_type, "ambient_temp": ambient_temp, "humidity": humidity,
            "aggression": base_aggression, "cooling_eff": cooling_eff,
            "avg_rpm": avg_rpm, "avg_oil_temp": avg_oil_temp, "avg_vibration": avg_vib, "avg_ers": avg_ers,
            **{f"{c}_health": health[c] for c in components},
            "performance_index": perf_index, "failure_in_race": int(failure_in_race),
            "failure_reason": failure_reason, "failure_lap": failure_lap,
            **{f"damage_{c}": damage[c] for c in components}
        })

        if failure_occurred:
            break

    # Remaining Useful Life label
    total_races_done = len(race_rows)
    for idx in range(total_races_done):
        race_rows[idx]["RUL_races"] = total_races_done - 1 - idx

    return race_rows, lap_rows

# --- Run Simulation ---
all_race_rows, all_lap_rows = [], []
for supplier in suppliers:
    for i in range(n_pus_per_supplier):
        pu_id = f"{supplier[:3].upper()}_PU_{i+1:02d}"
        races, laps = simulate_pu(pu_id, supplier)
        all_race_rows.extend(races)
        all_lap_rows.extend(laps)

# --- DataFrames ---
df_race = pd.DataFrame(all_race_rows)
df_lap = pd.DataFrame(all_lap_rows)
df_race["performance_drop"] = 1.0 - df_race["performance_index"]
df_race["mean_component_health"] = df_race[
    ["ICE_health","Turbo_health","MGU_K_health","MGU_H_health","ES_health","CE_health"]
].mean(axis=1)
df_race["failed_any"] = df_race["failure_in_race"].astype(int)

# --- Save ---
df_race.to_csv("f1_pu_race_summary.csv", index=False)
df_lap.to_csv("f1_pu_lap_telemetry.csv", index=False)

print("✅ Hyper-realistic F1 PU dataset generated!")
print(f"Race summary: {df_race.shape} → f1_pu_race_summary.csv")
print(f"Lap telemetry: {df_lap.shape} → f1_pu_lap_telemetry.csv")
