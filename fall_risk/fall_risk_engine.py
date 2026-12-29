"""
NeuroStep experimental movement-deviation engine.

This is a prototype movement-anomaly indicator, NOT a clinically
validated fall prediction model.

It compares live movement against the matching activity baseline.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# FILE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

BASELINE_FILE = (
    BASE_DIR
    / "analysis_output"
    / "baseline_window_features.csv"
)


# ==========================================
# RISK CONFIGURATION
# ==========================================

PRESSURE_WEIGHT = 0.40

ACCELERATION_WEIGHT = 0.35

GYROSCOPE_WEIGHT = 0.25

LOW_LIMIT = 25.0

MODERATE_LIMIT = 50.0


# ==========================================
# SENSOR CONFIGURATION
# ==========================================

RELIABLE_FSR_IDS = (2, 3, 4, 5, 6)

RAW_COLUMNS = [
    *(f"fsr{i}" for i in range(1, 7)),
    "ax", "ay", "az",
    "gx", "gy", "gz"
]


# ==========================================
# ACTIVITY BASELINE MAPPING
# ==========================================

ACTIVITY_MAP = {

    "standing": "normal_standing",

    "walking": "normal_walking",

    "walking_turning": "walking_turning",

    "slow_walking": "slow_walking",

    "weight_shifting": "weight_shifting"

}


# ==========================================
# LOAD BASELINE
# ==========================================

def load_baseline():

    if not BASELINE_FILE.exists():

        raise FileNotFoundError(
            f"Baseline file not found: {BASELINE_FILE}"
        )

    df = pd.read_csv(BASELINE_FILE)

    required = {

        "activity",

        "acc_magnitude_g_std",

        "gyro_magnitude_dps_std",

        *(f"fsr{i}_std" for i in RELIABLE_FSR_IDS),

        *(f"fsr{i}_mean" for i in RELIABLE_FSR_IDS)

    }

    missing = sorted(
        required.difference(df.columns)
    )

    if missing:

        raise ValueError(
            "Baseline feature file is missing columns: "
            + ", ".join(missing)
            + ". Re-run fall_risk/analyze_baseline.py."
        )

    share_columns = {}

    reliable_total = sum(
        df[f"fsr{i}_mean"]
        for i in RELIABLE_FSR_IDS
    )

    total_array = reliable_total.to_numpy(dtype=float)

    for i in RELIABLE_FSR_IDS:

        numerator = df[f"fsr{i}_mean"].to_numpy(dtype=float)

        share_columns[f"fsr{i}_reliable_share"] = np.divide(

            numerator,

            total_array,

            out=np.zeros(len(df), dtype=float),

            where=total_array > 0

        )

    return pd.concat(

        [
            df.copy(),
            pd.DataFrame(
                share_columns,
                index=df.index
            )
        ],

        axis=1

    )


# ==========================================
# EXTRACT LIVE FEATURES
# ==========================================

def extract_live_features(window):

    missing = [
        column
        for column in RAW_COLUMNS
        if column not in window.columns
    ]

    if missing:

        raise ValueError(
            f"Missing live sensor columns: {missing}"
        )

    data = window[RAW_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    if len(data) < 10:

        raise ValueError(
            "Not enough valid sensor samples."
        )

    fsr = data[
        [f"fsr{i}" for i in range(1, 7)]
    ].to_numpy(dtype=float)

    reliable = fsr[
        :,
        [i - 1 for i in RELIABLE_FSR_IDS]
    ]

    reliable_total = reliable.sum(axis=1)

    acceleration = data[
        ["ax", "ay", "az"]
    ].to_numpy(dtype=float) / 16384.0

    gyroscope = data[
        ["gx", "gy", "gz"]
    ].to_numpy(dtype=float) / 131.0

    features = {

        "acc_magnitude_g_std": float(
            np.std(
                np.linalg.norm(
                    acceleration,
                    axis=1
                )
            )
        ),

        "gyro_magnitude_dps_std": float(
            np.std(
                np.linalg.norm(
                    gyroscope,
                    axis=1
                )
            )
        ),

        "fsr1_zero_pct": float(
            np.mean(fsr[:, 0] <= 1) * 100.0
        ),

        "fsr1_clipped_pct": float(
            np.mean(fsr[:, 0] >= 4095) * 100.0
        )

    }

    for j, sensor_id in enumerate(RELIABLE_FSR_IDS):

        channel = reliable[:, j]

        features[f"fsr{sensor_id}_std"] = float(
            np.std(channel)
        )

        share = np.divide(

            channel,

            reliable_total,

            out=np.zeros(len(channel), dtype=float),

            where=reliable_total > 0

        )

        features[
            f"fsr{sensor_id}_reliable_share"
        ] = float(
            np.mean(share)
        )

    features["reliable_pressure_mean"] = float(
        np.mean(reliable_total)
    )

    if features["reliable_pressure_mean"] < 5:

        raise ValueError(
            "FSR2-FSR6 show almost no pressure. "
            "Check sensor contact and connections."
        )

    return features


# ==========================================
# DEVIATION SCORING
# ==========================================

def deviation_score(value, reference_values):

    values = np.asarray(
        reference_values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 5 or not np.isfinite(value):

        return None

    lower, upper = np.percentile(
        values,
        [5, 95]
    )

    q25, q75 = np.percentile(
        values,
        [25, 75]
    )

    spread = max(

        float(q75 - q25),

        abs(float(np.median(values))) * 0.02,

        1e-6

    )

    if lower <= value <= upper:

        return 0.0

    distance = (

        lower - value

        if value < lower

        else value - upper

    )

    return float(
        np.clip(
            (distance / spread) * 25.0,
            0.0,
            100.0
        )
    )


# ==========================================
# BASELINE PERCENTILE BOUNDS
# ==========================================

def baseline_percentile_bounds(reference_values):

    values = np.asarray(
        reference_values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 5:

        return None, None

    lower, upper = np.percentile(
        values,
        [5, 95]
    )

    return float(lower), float(upper)


# ==========================================
# AVERAGE AVAILABLE SCORES
# ==========================================

def mean_available(scores):

    valid = [

        float(score)

        for score in scores

        if score is not None
        and np.isfinite(score)

    ]

    return (
        float(np.mean(valid))
        if valid
        else None
    )


# ==========================================
# EVALUATE MOVEMENT DEVIATION
# ==========================================

def evaluate_risk(window, activity):

    activity = str(
        activity
    ).strip().lower()

    baseline_activity = ACTIVITY_MAP.get(
        activity
    )

    # ======================================
    # CHECK ACTIVITY BASELINE
    # ======================================

    if baseline_activity is None:

        return {

            "status": "INSUFFICIENT_BASELINE",

            "activity": activity,

            "risk_score": None,

            "risk_level": "NOT ASSESSED",

            "message": (
                "No matching activity baseline exists. "
                "Risk feedback is disabled for this activity."
            )

        }

    baseline = load_baseline()

    reference = baseline[
        baseline["activity"] == baseline_activity
    ]

    if len(reference) < 5:

        return {

            "status": "INSUFFICIENT_BASELINE",

            "activity": activity,

            "risk_score": None,

            "risk_level": "NOT ASSESSED",

            "message": (
                f"Only {len(reference)} baseline windows "
                "are available; at least 5 are required."
            )

        }

    live = extract_live_features(window)

    # ======================================
    # PRESSURE VARIABILITY
    # ======================================

    sensor_variability_scores = []

    distribution_scores = []

    for sensor_id in RELIABLE_FSR_IDS:

        sensor_variability_scores.append(

            deviation_score(

                live[f"fsr{sensor_id}_std"],

                reference[f"fsr{sensor_id}_std"]

            )

        )

        distribution_scores.append(

            deviation_score(

                live[
                    f"fsr{sensor_id}_reliable_share"
                ],

                reference[
                    f"fsr{sensor_id}_reliable_share"
                ]

            )

        )

    variability_component = mean_available(
        sensor_variability_scores
    )

    distribution_component = mean_available(
        distribution_scores
    )

    if (
        variability_component is None
        or distribution_component is None
    ):

        return {

            "status": "INSUFFICIENT_BASELINE",

            "activity": activity,

            "risk_score": None,

            "risk_level": "NOT ASSESSED",

            "message": (
                "Not enough reliable pressure baseline data."
            )

        }

    pressure_score = (

        0.5 * variability_component

        + 0.5 * distribution_component

    )

    # ======================================
    # ACCELERATION DEVIATION
    # ======================================

    acceleration_score = deviation_score(

        live["acc_magnitude_g_std"],

        reference["acc_magnitude_g_std"]

    )

    # ======================================
    # GYROSCOPE DEVIATION
    # ======================================

    gyroscope_score = deviation_score(

        live["gyro_magnitude_dps_std"],

        reference["gyro_magnitude_dps_std"]

    )

    if (
        acceleration_score is None
        or gyroscope_score is None
    ):

        return {

            "status": "INSUFFICIENT_BASELINE",

            "activity": activity,

            "risk_score": None,

            "risk_level": "NOT ASSESSED",

            "message": (
                "Not enough IMU baseline data."
            )

        }

    # ======================================
    # FINAL EXPERIMENTAL SCORE
    # ======================================

    # Pressure deviations now retain their full
    # contribution, even when IMU deviations are low.
    #
    # This allows sustained pressure-distribution
    # changes to influence the indicator.

    final_score = round(

        pressure_score * PRESSURE_WEIGHT

        + acceleration_score * ACCELERATION_WEIGHT

        + gyroscope_score * GYROSCOPE_WEIGHT,

        2

    )

    if final_score < LOW_LIMIT:

        level = "LOW"

    elif final_score < MODERATE_LIMIT:

        level = "MODERATE"

    else:

        level = "HIGH"

    # ======================================
    # BASELINE DISPLAY BOUNDS
    # ======================================

    acc_lower, acc_upper = baseline_percentile_bounds(
        reference["acc_magnitude_g_std"]
    )

    gyro_lower, gyro_upper = baseline_percentile_bounds(
        reference["gyro_magnitude_dps_std"]
    )

    # ======================================
    # RETURN RESULT
    # ======================================

    return {

        "status": "OK",

        "activity": activity,

        "risk_score": final_score,

        "risk_level": level,

        "pressure_score": round(
            pressure_score,
            2
        ),

        "adjusted_pressure_score": round(
            pressure_score,
            2
        ),

        "pressure_variability_score": round(
            variability_component,
            2
        ),

        "pressure_distribution_score": round(
            distribution_component,
            2
        ),

        "acceleration_score": round(
            acceleration_score,
            2
        ),

        "gyroscope_score": round(
            gyroscope_score,
            2
        ),

        "movement_support_score": round(
            0.5 * acceleration_score
            + 0.5 * gyroscope_score,
            2
        ),

        "acceleration_live_std_g": round(
            live["acc_magnitude_g_std"],
            5
        ),

        "acceleration_baseline_p05": round(
            acc_lower,
            5
        ),

        "acceleration_baseline_p95": round(
            acc_upper,
            5
        ),

        "rotation_live_std_dps": round(
            live["gyro_magnitude_dps_std"],
            3
        ),

        "rotation_baseline_p05": round(
            gyro_lower,
            3
        ),

        "rotation_baseline_p95": round(
            gyro_upper,
            3
        ),

        "fsr1_zero_pct": round(
            live["fsr1_zero_pct"],
            2
        ),

        "fsr1_clipped_pct": round(
            live["fsr1_clipped_pct"],
            2
        ),

        "message": (
            "Experimental movement-deviation indicator; "
            "not a clinically validated fall prediction."
        )

    }


# ==========================================
# TEST ENGINE
# ==========================================

if __name__ == "__main__":

    baseline = load_baseline()

    print(
        "NeuroStep experimental risk engine ready."
    )

    print(
        "Baseline windows:",
        len(baseline)
    )

    print(
        "Activities:",
        ", ".join(
            sorted(
                baseline["activity"].unique()
            )
        )
    )

    print(
        "Pressure distribution uses FSR2-FSR6."
    )

    print(
        "FSR1 is diagnostic only."
    )

    print(
        "Pressure weight:",
        PRESSURE_WEIGHT
    )

    print(
        "Acceleration weight:",
        ACCELERATION_WEIGHT
    )

    print(
        "Gyroscope weight:",
        GYROSCOPE_WEIGHT
    )