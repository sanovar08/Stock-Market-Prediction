# Stock Market Prediction - Nifty & Indian Stock Market

Predicts Nifty and Indian stock market trends using Machine Learning.

## What I Did
- Collected historical Nifty / Indian stock market data
- Cleaned data and did EDA using `Eda.py` and `data cleaning.py`
- Created new features using `Feature_Engineering` and `Feature_Encoding.py`
- Built and compared multiple models: Linear Regression, Decision Tree, Random Forest
- Evaluated models using MAE, RMSE and R2 Score
- Visualized Actual vs Predicted prices using `Visualization.py`

## Tech Used
Python, Pandas, NumPy, Scikit-Learn, Matplotlib

## Project Files
- `Load Dataset.py` - Load dataset
- `Eda.py` - Exploratory Data Analysis
- `Linear_Regression.py` - Linear Regression model
- `Random_forest.py` - Random Forest model
- `Model_Comparison.py` - Compare all models
- `Model_Evalution.py` - Model evaluation
- `Visualization.py` - Graphs
- `App.py` - Main app

## Results
Evaluation results are saved in `model_evaluation_results.csv` and predictions in `linear_regression_predictions.csv`.

## How to Run
pip install pandas numpy scikit-learn matplotlib
python App.py
## Graphs

![Closing Price](Figure_1.png)
![Volume](Figure_2.png)
![Top 10](Figure_3.png)

## Dashboards

![Dashboard 1](s1.png)
![Dashboard 2](s2.png)
![Dashboard 3](s3.png)
![Dashboard 4](s4.png)
![Dashboard 5](s5.png)
