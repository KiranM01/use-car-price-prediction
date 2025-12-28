# Used Car Price Prediction System 🚗

A machine learning–based project that predicts the selling price of used cars using historical data and a Random Forest regression model.

---

## 📌 Introduction

In the used car market, deciding the correct price of a vehicle is a challenging task.  
Prices often vary across platforms and dealer quotations, making it difficult for buyers and sellers to decide a fair value.

The **Used Car Price Prediction System** solves this problem by using machine learning to estimate an approximate and data-driven resale price for used cars.

---

## 🎯 Objectives

- To analyze factors affecting used car prices  
- To preprocess and clean the dataset  
- To build a machine learning model for price prediction  
- To provide predicted prices through a simple web interface  

---

## ⚙️ Features

- Predicts selling price of used cars
- Uses Random Forest Regression
- Handles categorical and numerical data
- Trained model reused using `.pkl` files
- Simple Flask-based web application
- Input validation and error handling

---

## 🧠 Machine Learning Model

- **Algorithm Used:** Random Forest Regression  
- **Reason for Selection:**
  - Handles non-linear relationships
  - Reduces overfitting
  - Performs well on real-world data
- **Categorical Encoding:** Label Encoding  
- **Model Storage:** Pickle (`.pkl`) files  

---

## 🛠️ Technologies Used

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Flask  
- Matplotlib  
- HTML, CSS, JavaScript  

---

## 📂 Project Structure

```
used-car-price-prediction/
│
├── app.py                     # Flask application (prediction API)
├── train_model.py             # Model training script
├── clean_data.py              # Data cleaning & preprocessing
├── generate_plots.py          # EDA & plot generation
│
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Git ignored files
│
├── model/                     # Saved machine learning artifacts
│   ├── car_price_model.pkl
│   ├── label_encoders.pkl
│   └── feature_names.pkl
│
├── data/                      # Dataset files
│   ├── car_data_raw.csv
│   └── car_data.csv
│
├── templates/                 # HTML templates
│   ├── index.html
│   └── result.html
│
├── static/                    # Static assets
│   └── style.css
│
└── plots/                     # Generated plots
    ├── 01_distributions.png
    ├── 02_relationships.png
    ├── 03_company_analysis.png
    ├── 05_advanced_analysis.png
    ├── 06_heatmap_price_by_company_fuel.png
    └── feature_importance.png

```

---

## ▶️ How to Run the Project (Optional)

> Note: The project can be run locally after installing compatible Python and dependencies.

1. Clone the repository:
```bash
git clone https://github.com/your-username/used-car-price-prediction.git
```
2. Navigate to project folder:
```bash
cd used-car-price-prediction
```
3. Create virtual environment:
```bash
python -m venv .venv
```
4. Activate virtual environment:
```bash
.venv\Scripts\Activate.ps1
```
5. Install dependencies:
```bash
pip install -r requirements.txt
```

6. Train the model:
```bash
python train_model.py
```

7. Run the application:
```bash
python app.py
```

8. Open in browser:
```bash
http://127.0.0.1:5000/
```

---

## ⚠️ Limitations
- Does not use real-time market data
- Vehicle condition and location-based pricing are not included
- Prediction accuracy depends on historical dataset quality

---

## 🔮 Future Enhancements
- Integration of real-time car market data
- Location-based price prediction
- Inclusion of vehicle condition and service history
- Advanced machine learning models
- User authentication and dashboard

---

## 👤 Author

**Kiran Mete**  
MCA Student  
Machine Learning & Web Development

---

## 📜 License

This project is developed for academic and learning purposes.
