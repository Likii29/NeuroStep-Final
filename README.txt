🦶 NeuroStep

AI-Based Smart Shoe for Real-Time Gait Analysis and Fall Risk Prediction

NeuroStep is an AI-powered smart shoe designed to monitor gait patterns, recognise physical activities, and estimate fall risk using pressure and motion sensors.

The project combines wearable hardware, machine learning, and a web-based dashboard to provide real-time movement analysis and vibration feedback.

🚀 Key Features

* Gait Monitoring: Uses six FSR sensors to measure foot pressure distribution.
* Motion Tracking: Uses the MPU6050 to capture acceleration and rotational movement.
* Activity Recognition: Uses an Extra Trees Classifier to recognise seven activities, including walking, standing, sitting, and turning.
* Fall Risk Assessment: Compares live movement data with baseline patterns to estimate fall risk.
* Vibration Feedback: Three vibration motors provide feedback based on software commands.
* Live Dashboard: Displays sensor readings, recognised activities, risk scores, and device status through a PWA.

🔩 Hardware Components

Component	Quantity
ESP32-WROOM-32	1
FSR Pressure Sensors	6
MPU6050	1
Vibration Motors	3
Battery and Power Circuit	1
Custom PCB	1

💻 Technologies Used

* Embedded: Arduino IDE, C++
* Backend: Python, Flask
* Machine Learning: Scikit-learn, Extra Trees Classifier
* Data Processing: NumPy, Pandas
* Communication: Bluetooth Low Energy (BLE), Bleak
* Frontend: HTML, CSS, JavaScript
* Application: Progressive Web App (PWA)

⚙️ How It Works

1. FSR sensors measure pressure across different foot locations.
2. MPU6050 captures movement and orientation data.
3. ESP32 collects sensor readings and transmits them through BLE.
4. Python processes the incoming data and performs activity recognition.
5. The fall risk engine compares movement against recorded baseline patterns.
6. Results are displayed on the web dashboard, while vibration feedback can be triggered when required.

🧠 Fall Risk Assessment

The fall risk score is calculated using three components:

Component	Weight
Pressure Analysis	40%
Acceleration Analysis	35%
Gyroscope Analysis	25%

Risk categories:

* LOW: Below 25
* MODERATE: 25–49.99
* HIGH: 50 and above

The system requires sufficient baseline data before generating a risk assessment.

📁 Project Structure

NeuroStep/
│
├── ESP32/
├── backend/
├── models/
├── fall_risk/
├── frontend/
├── requirements.txt
└── README.md

🛠️ Setup

1. Clone the repository

git clone https://github.com/YOUR-USERNAME/NeuroStep.git
cd NeuroStep

2. Install dependencies

pip install -r requirements.txt

3. Upload the ESP32 code using Arduino IDE.

4. Start the Python backend using the project’s main Python file.

5. Open the local Flask address in a compatible browser to access the dashboard.

⚠️ Limitations

NeuroStep is an experimental academic prototype. Its fall risk assessment is based on movement deviations and is not clinically validated. Further testing with larger datasets and real-world users is required to improve reliability.

🔮 Future Scope

* Improved AI models and fall risk assessment.
* Personalised movement baselines.
* Emergency alert functionality.
* Cloud-based monitoring and data storage.
* Further hardware optimisation and testing.

NeuroStep – Every Step Matters.
