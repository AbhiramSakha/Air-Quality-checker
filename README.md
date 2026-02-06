# 🌬️ Air Quality Checker

An intelligent **Air Quality Monitoring System** built with **Python** and **Flask** that provides real-time air quality information for any city.  
This app fetches data from a weather API and displays live AQI, pollutant levels, and health risk recommendations.

---

## 🧠 What This App Does

Air pollution affects health, especially in urban areas. This project:

- 🔎 Retrieves air quality data for a city
- 📊 Displays AQI (Air Quality Index) levels
- 🧪 Shows major pollutant concentrations
- 💡 Gives health impact descriptions based on AQI
- 📍 Works for cities worldwide

It’s a practical project for learning API integration, backend logic, and dynamic content rendering with Flask.

---

## 🚀 Features

✔ Search by city name  
✔ Live AQI and pollutant data  
✔ Interprets air quality categories  
✔ Friendly UI for quick insights  
✔ Error handling for invalid input

---

## 🧩 How It Works

1. User enters a city name in the search field.
2. The app calls an external Air Quality API.
3. Received data is parsed and displayed dynamically.
4. AQI values are interpreted into health categories.
5. Results are rendered on the webpage.

---

## 📦 Tech Stack

| Component        | Technology         |
|------------------|--------------------|
| Backend          | Python             |
| Web Framework    | Flask              |
| API Integration  | External Air Quality API |
| Frontend         | HTML / CSS         |
| Data Format      | JSON               |

---

## 📁 Project Structure
Air-Quality-checker/ ├── app.py                 
# Flask server & API calls 
├── templates/ │   
└── index.html         
# Main UI template 
├── static/ │   
└── style.css           
# Custom styles 
├── requirements.txt       
# Python dependencies ├── runtime.txt             # Runtime specification └── README.md              
