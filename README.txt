# NeuroStep iPhone Dashboard Integration

## What is connected
ESP32 BLE -> `predict_live.py` (trained Extra Trees model + experimental movement-deviation/fall-event logic) -> Flask API -> existing `index.html` dashboard.

The dashboard layout/orientation has been preserved.

## Run (Windows / macOS)
1. Extract this folder.
2. Open Terminal / Command Prompt in this folder.
3. Create and activate a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install: `python -m pip install -r requirements.txt`
5. Power the ESP32 and make sure it advertises as `NeuroStep`.
6. Run: `python predict_live.py`
7. The terminal prints the laptop IP URL format. Find the laptop's hotspot IP:
   - Windows: `ipconfig` -> Wi-Fi adapter -> IPv4 Address
   - macOS: System Settings -> Wi-Fi -> Details -> TCP/IP, or run `ipconfig getifaddr en0`
8. On iPhone connected to the laptop's hotspot, open Safari: `http://LAPTOP_IP:8000`

For iPhone hotspot: enable Personal Hotspot on iPhone, connect laptop to that hotspot, keep hotspot enabled. The iPhone itself is the hotspot host and can open the laptop's local-IP server.

## Important
- Keep Python running while using the dashboard.
- The ESP32 connects to the laptop over BLE; the iPhone only uses Wi-Fi to view the dashboard.
- If the page does not load, allow Python through the laptop firewall and confirm both devices are on the same hotspot.
- Dashboard live API is `/api/state`.
- This is a prototype. Movement-deviation and fall-event outputs are experimental, not clinically validated.
- `index.html` uses the supplied design. The service-worker/manifest/icon links are optional for viewing in Safari; this folder is immediately usable as a web dashboard.
