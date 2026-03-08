# Machine Learning Linear Regression: Predicting Restaurant Profit

## Overview
This project applies linear regression with one variable to predict restaurant profit based on city population. The goal is to use historical data from different cities to estimate how profitable a new restaurant location might be. This project demonstrates a foundational machine learning workflow, including data visualization, cost calculation, gradient computation, parameter optimization with gradient descent, and prediction.

## Problem Statement
Suppose a restaurant franchise wants to expand into new cities. The company already has profit data from existing cities and wants to use city population as a feature to estimate potential monthly profit in a new location.

In this project, linear regression is used to model the relationship between:
- **Input:** city population
- **Output:** restaurant monthly profit

## Dataset
The dataset contains 97 training examples:
- `x_train`: city population in units of 10,000
- `y_train`: monthly restaurant profit in units of $10,000

Examples:
- A value of `6.1101` in `x_train` represents a population of 61,101
- A value of `17.592` in `y_train` represents a monthly profit of $175,920

## Concepts Demonstrated
This project covers several core machine learning concepts:
- Linear regression with one variable
- Cost function computation
- Gradient calculation
- Batch gradient descent
- Model fitting
- Prediction on new data
- Data visualization with scatter plots and fitted regression lines

## Implementation
The project includes the following main steps:
1. Load and inspect the dataset
2. Visualize the relationship between population and profit
3. Implement the cost function for linear regression
4. Implement gradient computation for model parameters
5. Use batch gradient descent to learn the optimal values of `w` and `b`
6. Plot the fitted regression line
7. Predict restaurant profit for new city populations

## Key Functions
- `compute_cost(x, y, w, b)`  
  Computes the mean squared error cost for a given line.

- `compute_gradient(x, y, w, b)`  
  Computes the gradients needed to update the slope and intercept.

- `gradient_descent(x, y, w, b, ...)`  
  Iteratively updates the model parameters to minimize cost.

## Results
After training with gradient descent, the model learned approximate parameters:

- **w = 1.16636235**
- **b = -3.63029144**

Example predictions:
- For a population of **35,000**, predicted profit is about **$4,519.77**
- For a population of **70,000**, predicted profit is about **$45,342.45**

## Visualizations
### Training Data
![Training Data Scatter Plot](images/data_scatterplot.png)

### Linear Regression Fit
![Regression Fit](images/regression_fit.png)

## What I Learned
Through this project, I strengthened my understanding of how linear regression works from first principles rather than only using built-in libraries. I implemented the cost function and gradient calculations manually, which helped me understand how gradient descent gradually improves a model by minimizing prediction error.

## Tools Used
- Python
- NumPy
- Matplotlib
- Jupyter Notebook

## How to Run
1. Clone this repository
2. Open the notebook in Jupyter or VS Code
3. Run the cells in order
4. Review the plots, learned parameters, and predictions

## Author
Faiz Tariq
