House Price Prediction Using Random Forest
Kaggle Dataset

This project uses a simplified version of the House Prices dataset commonly found on Kaggle. The dataset contains information about houses, including features like LotArea, OverallQual, YearBuilt, GrLivArea, GarageCars, TotalBsmtSF, and the target variable SalePrice.

Type of Machine Learning

This is a supervised regression problem. The goal is to predict a continuous value (SalePrice) from numerical features of a house.

Core Highlights of ml.py

The main steps of the program are:

Load the dataset

The CSV file is read into a Pandas DataFrame.

Only numerical columns are kept, and missing values are removed.

Prepare features and target

X contains the input features (LotArea, OverallQual, YearBuilt, etc.).

Y contains the target variable (SalePrice).

Train-test split

The dataset is split into training (80%) and testing (20%) sets using train_test_split.

Feature scaling

Standardization is applied to the features using StandardScaler.

This ensures all features contribute equally to the model.

Random Forest Regression

A RandomForestRegressor with 300 trees is used.

The model is trained on the scaled training data.

Prediction and Evaluation

The model predicts house prices on the test set.

Model performance is evaluated using Mean Squared Error (MSE) and R² Score.

What the ML Program Does

This program predicts house prices based on a few key numerical features. Using a Random Forest, it learns patterns from past house sales and predicts prices for unseen houses. The evaluation metrics (MSE and R² Score) help understand how accurate the predictions are.

MSE (Mean Squared Error): Measures the average squared difference between predicted and actual prices. Lower is better.

R² Score: Measures how well the model explains the variation in house prices. Closer to 1 means better performance.

How to Use

Make sure train.csv is in the same folder as ml.py or update the path in the code.

Run the program:

python ml.py


The program will output the MSE and R² score on the test data.

This README gives a clear overview of the dataset, ML approach, and functionality of your program.
