# Vehicle CO2 Emissions Prediction — Regression Modeling

Predicting new light-duty vehicle CO2 emissions from fuel consumption and engine specifications using regression models, built on Canadian government fuel-consumption ratings data (model years 2000–2022).

## Team
- Meghna Aryasri
- Vishal Paspula

## Project Overview
This project explores how vehicle characteristics — engine size, cylinder count, and fuel consumption — relate to CO2 emissions, and builds regression models to predict emissions from those features.

**Dataset:** `FuelConsumption_ML.csv` — model-specific fuel consumption ratings and estimated CO2 emissions for new light-duty vehicles retailed in Canada. Ratings for 2000–2022 vehicles have been adjusted to reflect improved, more representative testing methodology (approximate values derived from original ratings, not from direct vehicle testing).

Key columns include model year, make/model, vehicle class, engine size, cylinder count, transmission, fuel type, city/highway/combined fuel consumption, and CO2 emissions.

## Approach

1. **Data Cleaning & Preprocessing**
   - Inspected the dataset (`.info()`, `.describe()`, null checks)
   - Reduced to a numeric subset of features relevant to modeling
   - Removed outliers in the `EMISSIONS` column using percentile filtering (5th–95th percentile)

2. **Exploratory Data Analysis**
   - Visualized relationships between engine size, cylinders, fuel consumption, and emissions using box plots, histograms, scatter plots, and pair plots (Seaborn/Matplotlib)
   - Analyzed trends in average emissions and fuel efficiency (MPG) over time

3. **Feature Selection**
   - Applied Recursive Feature Elimination (RFE) with three different estimators (Linear Regression, Random Forest, Decision Tree) to identify the most predictive features for each model type

4. **Model Building & Evaluation**
   - Trained and evaluated three regression models:
     - Linear Regression
     - Random Forest Regressor
     - Decision Tree Regressor
   - Evaluated each using R² score and Mean Squared Error (MSE) on train/test splits
   - Applied k-fold cross-validation and hyperparameter tuning (GridSearchCV) to improve generalization and reduce overfitting

## Results
- **Random Forest Regressor** delivered the best overall generalization on the test set.
- **Linear Regression** underfit the data relative to the tree-based models.
- **Decision Tree Regressor** showed a tendency to overfit on training data before tuning/cross-validation was applied.

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn (LinearRegression, RandomForestRegressor, DecisionTreeRegressor, RFE, GridSearchCV, train_test_split)
- Matplotlib, Seaborn, Plotly

## Repository Structure
```
CO2-Emissions-Prediction/
├── README.md
├── requirements.txt
├── notebook/
│   └── CO2_Emissions_Prediction.ipynb
└── data/
    └── (place FuelConsumption_ML.csv here to run the notebook)
```

## How to Run
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Place `FuelConsumption_ML.csv` in the `data/` folder
4. Open and run `notebook/CO2_Emissions_Prediction.ipynb` in Jupyter

## Future Improvements
- Expand hyperparameter search space and compare additional ensemble methods (e.g., Gradient Boosting, XGBoost)
- Add formal cross-validated learning curves to visualize the bias-variance tradeoff per model
- Package the best model behind a simple prediction API/script
