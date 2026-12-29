import asyncio
import numpy as np
import pandas as pd
import joblib
import time
import sys
import threading
import os
from datetime import datetime, timezone
from flask import Flask, jsonify, send_from_directory

from collections import deque
from bleak import BleakScanner, BleakClient

from fall_risk.fall_risk_engine import evaluate_risk
from fall_risk.fall_detection import NeuroStepFallDetector


# ==========================================
# NEUROSTEP CONFIGURATION
# ==========================================

MODEL_FILE = "neurostep_model.pkl"

DEVICE_NAME = "NeuroStep"

SERVICE_UUID = "12345678-1234-1234-1234-1234567890ab"

SENSOR_UUID = "12345678-1234-1234-1234-1234567890ac"

COMMAND_UUID = "12345678-1234-1234-1234-1234567890ad"

WINDOW_SIZE = 40

STEP_SIZE = 20

CONFIDENCE_THRESHOLD = 50.0

PREDICTION_HISTORY_SIZE = 5

REQUIRED_VOTES = 3

RISK_DISPLAY_INTERVAL = 3


# ==========================================
# LIVE RISK FEEDBACK SETTINGS
# ==========================================

RISK_HISTORY_SIZE = 3

MODERATE_ENTER = 25

HIGH_ENTER = 50

MODERATE_EXIT = 22

HIGH_EXIT = 42

REQUIRED_UPWARD_READINGS = 1

REQUIRED_DOWNWARD_READINGS = 3

RISK_WARMUP_ASSESSMENTS = 2


# ==========================================
# SENSOR CONFIGURATION
# ==========================================

SENSOR_COLUMNS = [
    "fsr1", "fsr2", "fsr3",
    "fsr4", "fsr5", "fsr6",
    "ax", "ay", "az",
    "gx", "gy", "gz"
]


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\n====================================")
print("       NEUROSTEP LIVE AI")
print("====================================")

bundle = joblib.load(MODEL_FILE)

model = bundle["model"]

FEATURE_COLUMNS = bundle["feature_columns"]

ACTIVITIES = bundle["activities"]

FEATURE_SENSOR_COLUMNS = bundle["feature_sensor_columns"]

print("Model loaded:", bundle["model_name"])

print("Activities:", ACTIVITIES)

print("Activity sensors:", FEATURE_SENSOR_COLUMNS)

print("Validation Macro F1:", bundle.get("validation_macro_f1"))

print("Fall-risk engine imported successfully.")


# ==========================================
# VERIFY MODEL CONFIGURATION
# ==========================================

EXPECTED_ACTIVITIES = {
    "sitting",
    "standing",
    "sit_to_stand",
    "walking",
    "slow_walking",
    "walking_turning",
    "weight_shifting"
}

if set(ACTIVITIES) != EXPECTED_ACTIVITIES:

    raise RuntimeError(
        "The loaded model does not contain all seven "
        "expected NeuroStep activities."
    )


if FEATURE_SENSOR_COLUMNS != [
    "fsr2", "fsr3", "fsr4", "fsr5", "fsr6"
]:

    raise RuntimeError(
        "Unexpected feature sensor configuration. "
        "Check train_model.py and retrain the model."
    )


# ==========================================
# INITIALIZE FALL DETECTOR
# ==========================================

fall_detector = NeuroStepFallDetector()

print("Fall-event detector initialized.")

print("Fall monitoring: ALL ACTIVITIES")


# ==========================================
# IPHONE DASHBOARD API
# ==========================================

dashboard_app = Flask(__name__)

dashboard_lock = threading.Lock()

dashboard_state = {
    "connected": False,
    "updated_at": None,
    "fsr": {},
    "imu": {},
    "activity": {
        "label": "Waiting",
        "confidence": None
    },
    "risk": {
        "status": "WAITING",
        "risk_level": "NOT ASSESSED",
        "risk_score": None,
        "message": "Waiting for live sensor data."
    },
    "fall_event": {
        "event": "No event reported"
    },
    "motors": {
        "motor1": False,
        "motor2": False,
        "motor3": False
    },
    "alerts": [],
    "feedback": "Waiting"
}


def _make_dashboard_alert(event_type, title, message):

    timestamp = datetime.now(timezone.utc).isoformat()

    return {
        "id": f"{event_type}-{time.time_ns()}",
        "type": event_type,
        "title": title,
        "message": message,
        "timestamp": timestamp
    }


def record_dashboard_alert(event_type, title, message):

    alert = _make_dashboard_alert(
        event_type,
        title,
        message
    )

    with dashboard_lock:

        dashboard_state["alerts"] = (
            [alert] +
            list(dashboard_state.get("alerts") or [])
        )[:40]


def update_dashboard(**updates):

    """Update dashboard state and record notifications only for real state changes."""

    with dashboard_lock:

        previous = dict(dashboard_state)

        previous_risk = dict(
            dashboard_state.get("risk") or {}
        )

        previous_motors = dict(
            dashboard_state.get("motors") or {}
        )

        previous_fall = dict(
            dashboard_state.get("fall_event") or {}
        )

        new_alerts = []

        # DEVICE CONNECTION ALERTS

        if (
            "connected" in updates
            and bool(updates["connected"]) != bool(previous.get("connected"))
        ):

            if updates["connected"]:

                new_alerts.append(
                    _make_dashboard_alert(
                        "DEVICE_CONNECTED",
                        "NeuroStep connected",
                        "The ESP32 sensor stream is connected to the Python monitoring pipeline."
                    )
                )

            else:

                new_alerts.append(
                    _make_dashboard_alert(
                        "DEVICE_DISCONNECTED",
                        "NeuroStep disconnected",
                        "The live sensor connection to the Python monitoring pipeline was lost."
                    )
                )

        # MOVEMENT INDICATION ALERTS

        if "risk" in updates:

            risk = updates["risk"] or {}

            old_level = previous_risk.get("risk_level")

            new_level = risk.get("risk_level")

            if (
                risk.get("status") == "OK"
                and new_level
                and new_level != old_level
            ):

                score = risk.get("risk_score")

                detail = (
                    risk.get("message")
                    or f"Movement indication changed to {new_level}."
                )

                if score is not None:

                    detail += f" Experimental score: {score}."

                new_alerts.append(
                    _make_dashboard_alert(
                        f"MOVEMENT_{new_level}",
                        f"Movement indication: {new_level}",
                        detail
                    )
                )

        # ACTUAL VIBRATION STATE ALERTS

        if "motors" in updates:

            motors = updates["motors"] or {}

            old_on = any(
                value is True
                for value in previous_motors.values()
            )

            new_on = any(
                value is True
                for value in motors.values()
            )

            if new_on and not old_on:

                new_alerts.append(
                    _make_dashboard_alert(
                        "VIBRATION_ACTIVATED",
                        "Vibration feedback activated",
                        "One or more haptic motors are physically active."
                    )
                )

            elif old_on and not new_on:

                new_alerts.append(
                    _make_dashboard_alert(
                        "VIBRATION_STOPPED",
                        "Vibration feedback stopped",
                        "All haptic motors are now inactive."
                    )
                )

        # FALL EVENT ALERTS

        if "fall_event" in updates:

            fall = updates["fall_event"] or {}

            event_name = fall.get("event")

            event_stamp = fall.get("timestamp")

            if (
                event_name
                and event_name not in (
                    "NORMAL",
                    "No event reported"
                )
                and (
                    event_name != previous_fall.get("event")
                    or event_stamp != previous_fall.get("timestamp")
                )
            ):

                new_alerts.append(
                    _make_dashboard_alert(
                        event_name,
                        event_name.replace("_", " ").title(),
                        fall.get("reason")
                        or "The experimental fall-event detector reported an event."
                    )
                )

        dashboard_state.update(updates)

        if new_alerts:

            existing = list(
                dashboard_state.get("alerts") or []
            )

            dashboard_state["alerts"] = (
                new_alerts + existing
            )[:40]

        dashboard_state["updated_at"] = (
            datetime.now(timezone.utc).isoformat()
        )


@dashboard_app.get("/")
def dashboard_home():

    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


@dashboard_app.get("/api/state")
def dashboard_api_state():

    with dashboard_lock:

        return jsonify(dict(dashboard_state))


def start_dashboard_server():

    dashboard_app.run(
        host="0.0.0.0",
        port=8000,
        debug=False,
        use_reloader=False,
        threaded=True
    )


# ==========================================
# FEATURE EXTRACTION
# MUST MATCH TRAIN_MODEL.PY
# ==========================================

def extract_features(window):

    features = {}

    for column in FEATURE_SENSOR_COLUMNS:

        values = window[column].to_numpy(dtype=float)

        features[f"{column}_mean"] = np.mean(values)

        features[f"{column}_std"] = np.std(values)

        features[f"{column}_min"] = np.min(values)

        features[f"{column}_max"] = np.max(values)

        features[f"{column}_range"] = np.ptp(values)

        features[f"{column}_median"] = np.median(values)

        features[f"{column}_rms"] = np.sqrt(
            np.mean(values ** 2)
        )

        features[f"{column}_slope"] = np.polyfit(
            np.arange(len(values)),
            values,
            1
        )[0]

    return features


# ==========================================
# SENSOR AND PREDICTION BUFFERS
# ==========================================

sensor_buffer = bytearray()

sample_buffer = []

prediction_history = deque(
    maxlen=PREDICTION_HISTORY_SIZE
)

prediction_count = 0

last_displayed_activity = None

analysis_message_shown = False

last_risk_display_time = 0


# ==========================================
# RISK SMOOTHING STATE
# ==========================================

risk_history = deque(
    maxlen=RISK_HISTORY_SIZE
)

current_risk_level = "NOT ASSESSED"

upward_count = 0

downward_count = 0

risk_activity = None


# ==========================================
# VIBRATION FEEDBACK CONTROL
# ==========================================

ble_client = None

feedback_lock = None

last_feedback_level = None

last_feedback_command_time = 0.0

manual_demo_override = False

feedback_cooldown_seconds = 10.0

last_feedback_pulse_time = 0.0


# ==========================================
# RESET RISK SMOOTHING
# ==========================================

def reset_risk_smoothing(activity):

    global current_risk_level
    global upward_count
    global downward_count
    global risk_activity

    risk_history.clear()

    current_risk_level = "NOT ASSESSED"

    upward_count = 0

    downward_count = 0

    risk_activity = activity


# ==========================================
# SMOOTH RISK RESULT
# ==========================================

def smooth_risk_result(result, activity):

    global current_risk_level
    global upward_count
    global downward_count
    global risk_activity

    if risk_activity != activity:

        reset_risk_smoothing(activity)

    latest_score = float(result["risk_score"])

    risk_history.append({

        "risk_score": latest_score,

        "pressure_score": result["pressure_score"],

        "pressure_variability_score": result.get(
            "pressure_variability_score", 0.0
        ),

        "pressure_distribution_score": result.get(
            "pressure_distribution_score", 0.0
        ),

        "acceleration_score": result["acceleration_score"],

        "gyroscope_score": result["gyroscope_score"],

        "fsr1_zero_pct": result.get(
            "fsr1_zero_pct", 0.0
        ),

        "fsr1_clipped_pct": result.get(
            "fsr1_clipped_pct", 0.0
        )

    })

    smoothed = {

        key: float(
            np.median([
                item[key] for item in risk_history
            ])
        )

        for key in risk_history[0]

    }

    median_score = smoothed["risk_score"]

    score = (
        0.5 * median_score
        + 0.5 * latest_score
    )

    if len(risk_history) < RISK_WARMUP_ASSESSMENTS:

        current_risk_level = "NOT ASSESSED"

    elif current_risk_level == "NOT ASSESSED":

        if score >= HIGH_ENTER:

            current_risk_level = "HIGH"

        elif score >= MODERATE_ENTER:

            current_risk_level = "MODERATE"

        else:

            current_risk_level = "LOW"

        upward_count = 0

        downward_count = 0

    elif current_risk_level == "LOW":

        upward_count = (
            upward_count + 1
            if score >= MODERATE_ENTER
            else 0
        )

        if upward_count >= REQUIRED_UPWARD_READINGS:

            current_risk_level = "MODERATE"

            upward_count = 0

            downward_count = 0

    elif current_risk_level == "MODERATE":

        if score >= HIGH_ENTER:

            upward_count += 1

            downward_count = 0

        elif score <= MODERATE_EXIT:

            downward_count += 1

            upward_count = 0

        else:

            upward_count = 0

            downward_count = 0

        if upward_count >= REQUIRED_UPWARD_READINGS:

            current_risk_level = "HIGH"

            upward_count = 0

            downward_count = 0

        elif downward_count >= REQUIRED_DOWNWARD_READINGS:

            current_risk_level = "LOW"

            upward_count = 0

            downward_count = 0

    elif current_risk_level == "HIGH":

        downward_count = (
            downward_count + 1
            if score <= HIGH_EXIT
            else 0
        )

        if downward_count >= REQUIRED_DOWNWARD_READINGS:

            current_risk_level = "MODERATE"

            upward_count = 0

            downward_count = 0

    result["raw_risk_score"] = round(
        latest_score, 2
    )

    result["risk_score"] = round(
        score, 2
    )

    for key in (
        "pressure_score",
        "pressure_variability_score",
        "pressure_distribution_score",
        "acceleration_score",
        "gyroscope_score",
        "fsr1_zero_pct",
        "fsr1_clipped_pct"
    ):

        if key in smoothed:

            result[key] = round(
                smoothed[key], 2
            )

    result["risk_level"] = current_risk_level

    result["smoothing_status"] = (

        f"{len(risk_history)}/{RISK_WARMUP_ASSESSMENTS} "
        "warm-up assessments"

        if len(risk_history) < RISK_WARMUP_ASSESSMENTS

        else f"{len(risk_history)}/{RISK_HISTORY_SIZE} "
        "recent assessments"

    )

    return result


# ==========================================
# BLE VIBRATION FEEDBACK
# ==========================================

async def send_motor_command(command, force=False):

    global last_feedback_command_time

    if ble_client is None or not ble_client.is_connected:

        print(
            "VIBRATION: ESP32 is not connected; "
            "command skipped."
        )

        return False

    now = time.monotonic()

    if (
        not force
        and now - last_feedback_command_time < 0.15
    ):

        return False

    try:

        if feedback_lock is None:

            await ble_client.write_gatt_char(
                COMMAND_UUID,
                command.encode(),
                response=True
            )

        else:

            async with feedback_lock:

                await ble_client.write_gatt_char(
                    COMMAND_UUID,
                    command.encode(),
                    response=True
                )

        last_feedback_command_time = time.monotonic()

        print(
            f"VIBRATION COMMAND SENT: {command}"
        )

        # Motor dashboard state is NOT updated here.
        # It is updated from the actual ESP32 motor pin
        # readings received in notification_handler().

        return True

    except Exception as error:

        print(
            f"VIBRATION COMMAND ERROR: {error}"
        )

        return False


def schedule_motor_command(command, force=False):

    try:

        asyncio.get_running_loop().create_task(
            send_motor_command(
                command,
                force=force
            )
        )

    except RuntimeError:

        print(
            "VIBRATION: event loop is not available."
        )


# ==========================================
# APPLY RISK FEEDBACK
# ==========================================

def apply_risk_feedback(result):

    global last_feedback_level
    global last_feedback_pulse_time

    if manual_demo_override:

        return

    if result.get("status") != "OK":

        level = "NOT ASSESSED"

    else:

        level = str(
            result.get(
                "risk_level",
                "NOT ASSESSED"
            )
        ).upper()

    now = time.monotonic()

    if level in ("MODERATE", "HIGH"):

        changed = level != last_feedback_level

        cooldown_elapsed = (
            now - last_feedback_pulse_time
        ) >= feedback_cooldown_seconds

        if changed or cooldown_elapsed:

            if level == "MODERATE":

                print(
                    "\nVIBRATION FEEDBACK: MODERATE "
                    "— two warning pulses"
                )

                schedule_motor_command(
                    "VIBRATE:MODERATE",
                    force=True
                )

            else:

                print(
                    "\nVIBRATION FEEDBACK: HIGH "
                    "— three warning pulses"
                )

                schedule_motor_command(
                    "VIBRATE:HIGH",
                    force=True
                )

            last_feedback_pulse_time = now

        last_feedback_level = level

        return

    if level != last_feedback_level:

        print(
            f"\nVIBRATION FEEDBACK: {level} "
            "— no new warning; existing pattern "
            "will finish naturally."
        )

    last_feedback_level = level


# ==========================================
# NON-BLOCKING TERMINAL INPUT
# ==========================================

async def async_terminal_input():

    loop = asyncio.get_running_loop()

    future = loop.create_future()

    fd = sys.stdin.fileno()

    def read_input():

        if future.done():

            return

        try:

            value = sys.stdin.readline()

            if value == "":

                future.set_exception(
                    EOFError()
                )

            else:

                future.set_result(value)

        except Exception as error:

            future.set_exception(error)

    loop.add_reader(
        fd,
        read_input
    )

    try:

        return await future

    finally:

        loop.remove_reader(fd)


# ==========================================
# TERMINAL CONTROL LOOP
# ==========================================

async def terminal_control_loop():

    global manual_demo_override

    global last_feedback_level

    print(
        "\n========== NEUROSTEP TERMINAL CONTROLS =========="
    )

    print(
        "Commands: HELP | DEMO LOW | DEMO MODERATE | "
        "DEMO HIGH | DEMO OFF | AUTO | QUIT"
    )

    print(
        "Fall detection runs independently "
        "during all activities."
    )

    while True:

        try:

            command = await async_terminal_input()

        except (EOFError, KeyboardInterrupt):

            return

        command = (
            command.strip()
            .upper()
            .replace("_", " ")
        )

        if not command:

            continue

        if command in ("HELP", "?"):

            print(
                "DEMO LOW       -> motors OFF; simulated LOW state"
            )

            print(
                "DEMO MODERATE  -> two warning pulses"
            )

            print(
                "DEMO HIGH      -> three warning pulses"
            )

            print(
                "DEMO OFF       -> stop motors and return to automatic mode"
            )

            print(
                "AUTO           -> return to live automatic mode"
            )

            print(
                "QUIT           -> stop motors and exit"
            )

        elif command == "DEMO LOW":

            manual_demo_override = True

            last_feedback_level = "DEMO_LOW"

            print(
                "DEMO MODE: LOW. Motors OFF."
            )

            await send_motor_command(
                "STOP",
                force=True
            )

        elif command == "DEMO MODERATE":

            manual_demo_override = True

            last_feedback_level = "DEMO_MODERATE"

            print(
                "DEMO MODE: MODERATE "
                "(SIMULATED — not a live risk assessment)."
            )

            await send_motor_command(
                "VIBRATE:MODERATE",
                force=True
            )

        elif command == "DEMO HIGH":

            manual_demo_override = True

            last_feedback_level = "DEMO_HIGH"

            print(
                "DEMO MODE: HIGH "
                "(SIMULATED — not a live risk assessment)."
            )

            await send_motor_command(
                "VIBRATE:HIGH",
                force=True
            )

        elif command == "DEMO OFF":

            manual_demo_override = False

            last_feedback_level = None

            print(
                "Demo override ended. "
                "Returning to live automatic mode."
            )

            await send_motor_command(
                "STOP",
                force=True
            )

        elif command == "AUTO":

            manual_demo_override = False

            last_feedback_level = None

            print(
                "LIVE AUTOMATIC FEEDBACK ENABLED."
            )

            await send_motor_command(
                "STOP",
                force=True
            )

        elif command in ("QUIT", "EXIT"):

            await send_motor_command(
                "STOP",
                force=True
            )

            return

        else:

            print(
                "Unknown command. Type HELP."
            )


# ==========================================
# DISPLAY FALL-RISK RESULT
# ==========================================

def display_risk(result):

    print("\n====================================")

    print(
        "       NEUROSTEP FALL-RISK"
    )

    print("====================================")

    if result["status"] != "OK":

        print(
            "ACTIVITY:",
            result.get("activity", "UNKNOWN")
        )

        print(
            "STATUS: NOT ASSESSED"
        )

        print(
            result.get(
                "message",
                "Insufficient matching baseline."
            )
        )

        print("====================================")

        return

    print(
        "ACTIVITY:",
        result["activity"].upper()
    )

    print("\nMOVEMENT DEVIATION INDICATORS")

    print(
        "Pressure:",
        result["pressure_score"]
    )

    print(
        "  Sensor variability:",
        result.get(
            "pressure_variability_score",
            "N/A"
        )
    )

    print(
        "  Pressure distribution:",
        result.get(
            "pressure_distribution_score",
            "N/A"
        )
    )

    print(
        "Acceleration:",
        result["acceleration_score"]
    )

    print(
        "  Live accel magnitude std:",
        result.get(
            "acceleration_live_std_g",
            "N/A"
        ),
        "g | baseline 5-95%:",
        result.get(
            "acceleration_baseline_p05",
            "N/A"
        ),
        "-",
        result.get(
            "acceleration_baseline_p95",
            "N/A"
        )
    )

    print(
        "Rotation:",
        result["gyroscope_score"]
    )

    print(
        "  Live gyro magnitude std:",
        result.get(
            "rotation_live_std_dps",
            "N/A"
        ),
        "dps | baseline 5-95%:",
        result.get(
            "rotation_baseline_p05",
            "N/A"
        ),
        "-",
        result.get(
            "rotation_baseline_p95",
            "N/A"
        )
    )

    print("\nOVERALL INDICATOR")

    print(
        "Smoothed score:",
        result["risk_score"],
        "/ 100"
    )

    print(
        "Latest raw score:",
        result["raw_risk_score"]
    )

    print(
        "STATUS:",
        result["risk_level"]
    )

    print(
        "Smoothing:",
        result["smoothing_status"]
    )

    print(
        "\nFSR1 saturation:",
        result["fsr1_clipped_pct"],
        "%"
    )

    print("\nNOTE:")

    print(
        "Experimental movement-instability indicator."
    )

    print(
        "Not a clinically validated fall prediction."
    )

    print("====================================")


# ==========================================
# FALL-RISK ANALYSIS
# ==========================================

def analyse_fall_risk(window, activity):

    global last_risk_display_time

    current_time = time.monotonic()

    if (
        current_time - last_risk_display_time
        < RISK_DISPLAY_INTERVAL
    ):

        return

    try:

        result = evaluate_risk(
            window,
            activity
        )

        if result["status"] == "OK":

            result = smooth_risk_result(
                result,
                activity
            )

        else:

            reset_risk_smoothing(activity)

        apply_risk_feedback(result)

        update_dashboard(risk=dict(result))

        display_risk(result)

        last_risk_display_time = current_time

    except Exception as error:

        print(
            "\nFALL-RISK ANALYSIS ERROR:"
        )

        print(error)


# ==========================================
# DISPLAY FALL EVENT + CONFIRMATION VIBRATION
# ==========================================

def display_fall_event(event):

    event_type = event.get(
        "event",
        "UNKNOWN"
    )

    update_dashboard(fall_event=dict(event))

    if event_type == "SUSPECTED FALL":

        print("\n")
        print("=" * 55)
        print("       !!! NEUROSTEP SUSPECTED FALL !!!")
        print("=" * 55)

        print(
            "Event number:",
            event.get("event_number")
        )

        print(
            "Timestamp:",
            event.get("timestamp")
        )

        print(
            "Impact:",
            event.get("impact_peak_g"),
            "g"
        )

        print(
            "Post-event acceleration variation:",
            event.get("post_accel_std_g"),
            "g"
        )

        print(
            "Post-event rotation:",
            event.get("post_gyro_mean_dps"),
            "dps"
        )

        print(
            "Orientation change:",
            event.get("orientation_change_degrees"),
            "degrees"
        )

        print(
            "Post-event stationary:",
            event.get("stationary_after_event")
        )

        print("=" * 55)

        print(
            "ACTION: Check the person's condition."
        )

        print(
            "This is an experimental sensor-based alert."
        )

        print("=" * 55)

        print("\n")
        print("=" * 55)

        print(
            "       FALL CONFIRMATION VIBRATION"
        )

        print("=" * 55)

        print(
            "Sending HIGH vibration pattern "
            "to all three motors..."
        )

        schedule_motor_command(
            "VIBRATE:HIGH",
            force=True
        )

    elif event_type == "POSSIBLE FALL":

        if "reason" in event:

            print(
                "\nFALL EVENT REVIEW:"
            )

            print(
                event["reason"]
            )

            print(
                "No suspected fall classification was produced."
            )


# ==========================================
# BLE SENSOR NOTIFICATION HANDLER
# ==========================================

def notification_handler(sender, data):

    global sensor_buffer

    sensor_buffer.extend(data)

    while b"\n" in sensor_buffer:

        line, _, remaining = sensor_buffer.partition(
            b"\n"
        )

        sensor_buffer = bytearray(remaining)

        try:

            text = line.decode(
                "utf-8"
            ).strip()

            if not text:

                continue

            values = text.split(",")

            if len(values) != 16:

                continue

            if values[0] != "DATA":

                continue

            numeric_values = [
                float(value)
                for value in values[1:]
            ]

            # ==================================
            # SENSOR VALUES
            # ==================================

            # First 12 values contain FSR and MPU6050 readings.
            sample = numeric_values[:12]

            # ==================================
            # ACTUAL MOTOR STATES FROM ESP32
            # ==================================

            # Last 3 values contain the actual digital
            # output states of the three motor pins.
            motor_states = numeric_values[12:15]

            motors = {
                "motor1": bool(motor_states[0]),
                "motor2": bool(motor_states[1]),
                "motor3": bool(motor_states[2])
            }

            vibration_active = any(
                motors.values()
            )

            # Update dashboard using actual motor states,
            # not the commands sent to the ESP32.
            update_dashboard(
                connected=True,

                fsr={
                    f"fsr{i+1}": sample[i]
                    for i in range(6)
                },

                imu={
                    k: sample[6+j]
                    for j, k in enumerate(
                        ("ax", "ay", "az", "gx", "gy", "gz")
                    )
                },

                motors=motors,

                feedback=(
                    "Vibration active"
                    if vibration_active
                    else "Motors stopped"
                )
            )

            # ==================================
            # CONTINUOUS FALL DETECTION
            # ==================================

            fall_event = fall_detector.process_sample(
                sample
            )

            if fall_event is not None:

                display_fall_event(
                    fall_event
                )

            # ==================================
            # ACTIVITY RECOGNITION BUFFER
            # ==================================

            sample_buffer.append(sample)

            if len(sample_buffer) > WINDOW_SIZE:

                sample_buffer.pop(0)

            if len(sample_buffer) == WINDOW_SIZE:

                predict_activity()

        except (ValueError, UnicodeDecodeError):

            pass

        except Exception as error:

            print(
                "\nSENSOR PROCESSING ERROR:",
                error
            )


# ==========================================
# STABLE ACTIVITY PREDICTION
# ==========================================

def predict_activity():

    global prediction_count

    global last_displayed_activity

    global analysis_message_shown

    prediction_count += 1

    if prediction_count % STEP_SIZE != 0:

        return

    window = pd.DataFrame(
        sample_buffer,
        columns=SENSOR_COLUMNS
    )

    features = extract_features(window)

    input_data = pd.DataFrame(
        [features]
    ).reindex(
        columns=FEATURE_COLUMNS,
        fill_value=0
    )

    prediction = model.predict(
        input_data
    )[0]

    probabilities = model.predict_proba(
        input_data
    )[0]

    confidence = float(
        max(probabilities) * 100
    )

    update_dashboard(
        activity={
            "label": str(prediction),
            "confidence": round(confidence, 1)
        }
    )

    if confidence < CONFIDENCE_THRESHOLD:

        prediction_history.append(None)

    else:

        prediction_history.append(
            (prediction, confidence)
        )

    votes = {}

    for item in prediction_history:

        if item is not None:

            activity, score = item

            if activity not in votes:

                votes[activity] = []

            votes[activity].append(score)

    if votes:

        best_activity = max(
            votes,
            key=lambda activity: len(votes[activity])
        )

        best_scores = votes[best_activity]

        vote_count = len(best_scores)

        average_confidence = (
            sum(best_scores) / len(best_scores)
        )

        enough_votes = (
            vote_count >= REQUIRED_VOTES
        )

        confidence_ok = (
            average_confidence >= CONFIDENCE_THRESHOLD
        )

        if enough_votes and confidence_ok:

            update_dashboard(
                activity={
                    "label": str(best_activity),
                    "confidence": round(average_confidence, 1)
                }
            )

            if best_activity != last_displayed_activity:

                print("\n------------------------------------")

                print(
                    "STABLE ACTIVITY:",
                    str(best_activity).upper()
                )

                print(
                    f"AVERAGE CONFIDENCE: "
                    f"{average_confidence:.2f}%"
                )

                print(
                    f"VOTES: {vote_count}/{PREDICTION_HISTORY_SIZE}"
                )

                print("------------------------------------")

                record_dashboard_alert(
                    "ACTIVITY_RECOGNISED",
                    "Activity recognised",
                    f"Stable activity recognised: "
                    f"{str(best_activity).replace('_', ' ')}. "
                    f"Model confidence: {average_confidence:.1f}%."
                )

                last_displayed_activity = best_activity

                analysis_message_shown = False

            analyse_fall_risk(
                window,
                str(best_activity)
            )

            return

    if (
        last_displayed_activity is None
        and not analysis_message_shown
    ):

        print(
            "\nANALYSING MOVEMENT... "
            "waiting for consistent predictions."
        )

        analysis_message_shown = True


# ==========================================
# BLE CONNECTION
# ==========================================

async def main():

    global ble_client

    global feedback_lock

    print(
        "\nSearching for NeuroStep ESP32..."
    )

    device = await BleakScanner.find_device_by_name(
        DEVICE_NAME,
        timeout=20
    )

    if device is None:

        print(
            "NeuroStep device not found!"
        )

        print(
            "Check ESP32 power and BLE connection."
        )

        return

    print(
        "Found:",
        device.name
    )

    print("\nConnecting...")

    async with BleakClient(device) as client:

        ble_client = client

        feedback_lock = asyncio.Lock()

        print(
            "Connected to NeuroStep!"
        )

        print(
            "\nWaiting for sensor data..."
        )

        print(
            "Start moving to see predictions."
        )

        print(
            "Fall detection is monitoring all activities."
        )

        print(
            "A suspected fall will trigger HIGH vibration."
        )

        print(
            "Type HELP for terminal controls."
        )

        print(
            "Press Ctrl+C to stop.\n"
        )

        await client.start_notify(
            SENSOR_UUID,
            notification_handler
        )

        control_task = asyncio.create_task(
            terminal_control_loop()
        )

        try:

            while not control_task.done():

                await asyncio.sleep(0.25)

            await control_task

        finally:

            try:

                await send_motor_command(
                    "STOP",
                    force=True
                )

            except Exception:

                pass

            control_task.cancel()

            if client.is_connected:

                try:

                    await client.stop_notify(
                        SENSOR_UUID
                    )

                except Exception as error:

                    print(
                        "Notification cleanup note:",
                        error
                    )

            print(
                "\nDisconnected from NeuroStep. "
                "Motors commanded OFF."
            )

            ble_client = None

            update_dashboard(
                connected=False,
                motors={
                    "motor1": False,
                    "motor2": False,
                    "motor3": False
                },
                feedback="Motors stopped"
            )


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    dashboard_thread = threading.Thread(
        target=start_dashboard_server,
        daemon=True
    )

    dashboard_thread.start()

    print(
        "\nNeuroStep iPhone dashboard: "
        "http://<LAPTOP-IP>:8000"
    )

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print(
            "\nNeuroStep prediction stopped."
        )