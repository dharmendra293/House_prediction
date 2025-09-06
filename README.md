
#Boston House Price Prediction
This project implements a machine learning model to predict housing prices in Boston using the Boston Housing Dataset. The project features a Flask-based API backend and a web interface for users to input housing features and receive price predictions. The model is built using Linear Regression, with data preprocessing steps including imputation and scaling.

Project Overview
The Boston House Price Prediction project uses the Boston Housing Dataset to predict house prices based on 13 features, such as crime rate, average room count, and proximity to employment centers. The project includes:

Backend: A Flask API (app.py) that loads a pre-trained Linear Regression model, scaler, and imputer to make predictions based on user input.

Frontend: A web interface (index.html) allowing users to input feature values and view predicted house prices.

Model Training: A script (save_model.py) that preprocesses the data, trains the model, and saves the model, scaler, and imputer for deployment.

Dataset: The HousingData.csv file containing the Boston Housing Dataset with 13 features and the target variable (MEDV, renamed to Price).

Features
Predicts Boston house prices using a Linear Regression model.

Handles missing data with median imputation and scales features using StandardScaler.

Provides a user-friendly web interface for inputting housing features.

Flask API for programmatic access to predictions.

Achieves reliable performance with an R² score evaluated during model training.

Requirements
Python 3.8+

Flask

Flask-CORS

scikit-learn

pandas

numpy

joblib
