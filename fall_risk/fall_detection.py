"""
NEUROSTEP - Experimental Fall Event Detection

Experimental sensor-based suspected-fall detector.
Not clinically validated.

Monitors all activities independently of activity recognition.
"""

import time
import numpy as np

from collections import deque


# =====================================================
# CONFIGURATION
# =====================================================

ACCEL_SCALE = 16384.0
GYRO_SCALE = 131.0

# More selective impact detection.
IMPACT_THRESHOLD_G = 2.2
GYRO_IMPACT_THRESHOLD_DPS = 150.0

# Sudden change must be accompanied by rotation.
SUDDEN_ACCEL_CHANGE_G = 1.0

# Post-event observation.
POST_EVENT_SAMPLES = 25

POST_EVENT_ACCEL_STD_MAX = 0.12
POST_EVENT_GYRO_MEAN_MAX = 35.0

MIN_ORIENTATION_CHANGE_DEGREES = 40.0

# Pressure change.
PRESSURE_DROP_RATIO = 0.50

# Cooldown after every investigated event.
EVENT_COOLDOWN_SECONDS = 30.0

PRE_EVENT_SAMPLES = 15


class NeuroStepFallDetector:

    def __init__(self):

        self.previous_accel_magnitude = None

        self.pre_event_buffer = deque(
            maxlen=PRE_EVENT_SAMPLES
        )

        self.post_event_buffer = []

        self.candidate_active = False

        self.candidate_start_time = None

        self.last_event_time = 0.0

        self.event_count = 0

        self.initial_impact_g = 0.0
        self.initial_rotation_dps = 0.0
        self.initial_pressure = 0.0

    # =================================================
    # SENSOR CONVERSION
    # =================================================

    def convert_sample(self, sample):

        if len(sample) < 12:
            return None

        values = np.asarray(sample, dtype=float)

        if not np.all(np.isfinite(values)):
            return None

        fsr = values[:6]

        acceleration = (
            values[6:9] / ACCEL_SCALE
        )

        gyroscope = (
            values[9:12] / GYRO_SCALE
        )

        accel_magnitude = float(
            np.linalg.norm(acceleration)
        )

        gyro_magnitude = float(
            np.linalg.norm(gyroscope)
        )

        pressure_total = float(
            np.sum(fsr[1:6])
        )

        return {
            "fsr": fsr,
            "acceleration": acceleration,
            "gyroscope": gyroscope,
            "accel_magnitude": accel_magnitude,
            "gyro_magnitude": gyro_magnitude,
            "pressure_total": pressure_total
        }

    # =================================================
    # ORIENTATION CHANGE
    # =================================================

    def calculate_orientation_change(
        self,
        before,
        after
    ):

        if len(before) == 0 or len(after) == 0:
            return 0.0

        before_mean = np.mean(
            np.asarray(before),
            axis=0
        )

        after_mean = np.mean(
            np.asarray(after),
            axis=0
        )

        before_norm = np.linalg.norm(before_mean)
        after_norm = np.linalg.norm(after_mean)

        if before_norm < 0.2 or after_norm < 0.2:
            return 0.0

        cosine = np.dot(
            before_mean,
            after_mean
        ) / (before_norm * after_norm)

        cosine = np.clip(cosine, -1.0, 1.0)

        return float(
            np.degrees(np.arccos(cosine))
        )

    # =================================================
    # POST-EVENT EVALUATION
    # =================================================

    def evaluate_post_event(self):

        if len(self.post_event_buffer) < POST_EVENT_SAMPLES:
            return None

        accel_magnitudes = np.array([
            item["accel_magnitude"]
            for item in self.post_event_buffer
        ])

        gyro_magnitudes = np.array([
            item["gyro_magnitude"]
            for item in self.post_event_buffer
        ])

        pressures = np.array([
            item["pressure_total"]
            for item in self.post_event_buffer
        ])

        accelerations = [
            item["acceleration"]
            for item in self.post_event_buffer
        ]

        post_accel_std = float(
            np.std(accel_magnitudes)
        )

        post_gyro_mean = float(
            np.mean(gyro_magnitudes)
        )

        before_orientation = [
            item["acceleration"]
            for item in self.pre_event_buffer
        ]

        orientation_change = (
            self.calculate_orientation_change(
                before_orientation,
                accelerations
            )
        )

        # Compare pressure before and after the event.
        pressure_before = self.initial_pressure

        pressure_after = float(
            np.mean(pressures[-10:])
        )

        pressure_drop = False

        if pressure_before > 100:

            pressure_drop = (
                pressure_after
                < pressure_before * PRESSURE_DROP_RATIO
            )

        stationary_after_event = (
            post_accel_std <= POST_EVENT_ACCEL_STD_MAX
            and
            post_gyro_mean <= POST_EVENT_GYRO_MEAN_MAX
        )

        orientation_changed = (
            orientation_change
            >= MIN_ORIENTATION_CHANGE_DEGREES
        )

        # Require multiple independent indicators.
        suspected = (
            stationary_after_event
            and
            orientation_changed
            and
            pressure_drop
        )

        return {
            "suspected": suspected,

            "impact_peak_g": round(
                self.initial_impact_g, 3
            ),

            "impact_rotation_dps": round(
                self.initial_rotation_dps, 2
            ),

            "post_accel_std_g": round(
                post_accel_std, 3
            ),

            "post_gyro_mean_dps": round(
                post_gyro_mean, 2
            ),

            "orientation_change_degrees": round(
                orientation_change, 2
            ),

            "pressure_drop": pressure_drop,

            "stationary_after_event": (
                stationary_after_event
            )
        }

    # =================================================
    # RESET
    # =================================================

    def reset_candidate(self):

        self.candidate_active = False

        self.candidate_start_time = None

        self.post_event_buffer = []

    # =================================================
    # MAIN PROCESSING
    # =================================================

    def process_sample(self, sample):

        sensor = self.convert_sample(sample)

        if sensor is None:
            return None

        now = time.monotonic()

        accel = sensor["accel_magnitude"]
        gyro = sensor["gyro_magnitude"]

        previous_accel = (
            self.previous_accel_magnitude
        )

        sudden_change = False

        if previous_accel is not None:

            sudden_change = (
                abs(accel - previous_accel)
                >= SUDDEN_ACCEL_CHANGE_G
            )

        self.previous_accel_magnitude = accel

        # =============================================
        # POST-EVENT MONITORING
        # =============================================

        if self.candidate_active:

            self.post_event_buffer.append(sensor)

            if (
                len(self.post_event_buffer)
                >= POST_EVENT_SAMPLES
            ):

                result = self.evaluate_post_event()

                self.reset_candidate()

                # Cooldown after every investigated event.
                self.last_event_time = now

                if result["suspected"]:

                    self.event_count += 1

                    return {
                        "event": "SUSPECTED FALL",

                        "event_number": self.event_count,

                        "timestamp": time.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),

                        **result
                    }

                return {
                    "event": "POSSIBLE FALL",

                    "reason": (
                        "Impact detected, but the "
                        "post-event indicators did not "
                        "support a suspected fall."
                    ),

                    **result
                }

            return None

        # =============================================
        # COOLDOWN
        # =============================================

        if (
            now - self.last_event_time
            < EVENT_COOLDOWN_SECONDS
        ):

            self.pre_event_buffer.append(sensor)

            return None

        # =============================================
        # SELECTIVE IMPACT DETECTION
        # =============================================

        strong_impact = (
            accel >= IMPACT_THRESHOLD_G
            and
            gyro >= GYRO_IMPACT_THRESHOLD_DPS
        )

        sudden_combined_event = (
            sudden_change
            and
            gyro >= GYRO_IMPACT_THRESHOLD_DPS
            and
            accel >= 1.8
        )

        possible_event = (
            strong_impact
            or
            sudden_combined_event
        )

        if not possible_event:

            self.pre_event_buffer.append(sensor)

            return None

        # =============================================
        # START INVESTIGATION
        # =============================================

        self.candidate_active = True

        self.candidate_start_time = now

        self.post_event_buffer = [sensor]

        self.initial_impact_g = accel

        self.initial_rotation_dps = gyro

        self.initial_pressure = sensor["pressure_total"]

        print("\n")
        print("=" * 50)
        print("       NEUROSTEP: POSSIBLE FALL")
        print("=" * 50)

        print(
            f"Acceleration: {accel:.2f} g"
        )

        print(
            f"Rotation: {gyro:.2f} dps"
        )

        print(
            "Checking post-event movement..."
        )

        print("=" * 50)

        return {
            "event": "POSSIBLE FALL",

            "impact_acceleration_g": round(
                accel, 3
            ),

            "rotation_dps": round(
                gyro, 2
            )
        }

    # =================================================
    # STATUS
    # =================================================

    def get_status(self):

        if self.candidate_active:
            return "POSSIBLE FALL"

        return "NORMAL"