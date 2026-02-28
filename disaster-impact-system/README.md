# Disaster Impact System

An AI-powered disaster prediction and alert system for India, combining machine learning with real-time emergency notifications via Telegram.

## 🎯 Features

- **AI Severity Prediction** - TensorFlow model predicts disaster severity (Low/Medium/High)
- **Historical Floods Database** - 1000+ flood records integrated for accurate estimations
- **Real-time Weather Integration** - Season-based weather data for 29 Indian regions
- **Telegram Emergency Alerts** - Instant notifications to regional coordinators
- **Expert System** - Rule-based guidance for immediate actions
- **38 States Coverage** - Complete disaster monitoring across India

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **ML Model:** TensorFlow 2.x
- **Data:** Pandas, NumPy
- **Alerts:** Telegram Bot API
- **Frontend:** HTML5, CSS3, JavaScript

## 📁 Project Structure

```
disaster-impact-system/
├── backend/
│   ├── app.py                    # Flask server
│   ├── static/weather_samples.json
│   └── templates/index_floods.html
├── dataset/
│   ├── disasterIND.csv           # Historical disasters (EM-DAT)
│   ├── India_Floods_Inventory_cleaned.csv
│   └── regional_contacts.csv     # Emergency coordinators
├── model/
│   ├── severity_model.h5         # Trained neural network
│   └── scaler.pkl                # Feature scaler
├── expert_system/rules.py        # Expert decision rules
├── shared/feature_enrichment.py  # Feature engineering
└── requirements.txt
```

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/disaster-impact-system.git
   cd disaster-impact-system
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Telegram Bot (Optional):**
   - Follow instructions in `TELEGRAM_BOT_SETUP_GUIDE.txt`
   - Update bot token and chat IDs in `backend/app.py`

4. **Run the application:**
   ```bash
   cd backend
   python app.py
   ```

5. **Open in browser:**
   ```
   http://localhost:5000
   ```

## 📊 How It Works

1. **Select Parameters:** Choose disaster type, region, season, and proximity
2. **AI Processing:** TensorFlow model analyzes 13+ features including weather, geography, historical data
3. **Severity Prediction:** System predicts Low/Medium/High severity with probability scores
4. **Expert Guidance:** Rule-based system provides immediate action steps
5. **Alert Dispatch:** High/Medium severity triggers Telegram alerts to regional coordinators

## 🗺️ Regional Coverage

**Gagan:** Maharashtra, Delhi, Arunachal Pradesh, Jharkhand, Mizoram, Puducherry, Sikkim, Tripura, West Bengal

**Sameer:** Karnataka, Tamil Nadu, Assam, Andaman & Nicobar, Chhattisgarh, Himachal Pradesh, Lakshadweep, Manipur, Nagaland, Punjab, Uttar Pradesh

**Veena:** Kerala, Gujarat, Rajasthan, Uttarakhand, Andhra Pradesh, Bihar, Jammu & Kashmir, Madhya Pradesh, Meghalaya, Odisha, Telangana

## 📈 Model Performance

- **Architecture:** Dense Neural Network (3 hidden layers)
- **Input Features:** 13 (deaths, injuries, affected population, damage, location, weather, disaster type)
- **Output:** 3-class severity prediction (Low/Medium/High)
- **Training Data:** Historical disaster records from EM-DAT database

## 🔔 Telegram Alerts

Emergency coordinators receive formatted alerts containing:
- Disaster type and location
- Severity level and risk assessment
- Estimated time to impact
- Expected casualties and damage
- Immediate action guidance

## 📝 Documentation

See `manual.txt` for comprehensive project documentation including code explanations and system architecture.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👥 Contact

For questions or support, please open an issue in the repository.

---

**Built with ❤️ for disaster preparedness in India**
