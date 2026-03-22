# Credit Risk Classification

This repository contains a Deep Learning project designed to predict loan repayment outcomes. Using a historical dataset from LendingClub, the model classifies whether a borrower is likely to fully pay back their loan or if the loan will be "Charged Off" (defaulted).

## 📊 Project Overview
Predicting credit risk is a foundational challenge in financial services. This project implements an Artificial Neural Network (ANN) to analyze borrower information—such as debt-to-income ratios, credit history, and loan grades—to automate the risk assessment process.

### Key Finding
Through Exploratory Data Analysis (EDA), I discovered that individual features like **employment length** have almost no correlation with default rates (all categories hover around a 20% charge-off rate). This highlights the necessity of a Neural Network to capture complex, non-linear interactions between multiple features.

## 🛠️ Technical Stack
* **Python** (Pandas, NumPy)
* **Matplotlib & Seaborn** (Data Visualization)
* **TensorFlow & Keras** (Deep Learning)
* **Scikit-Learn** (Preprocessing & Evaluation)

## 🗂️ Dataset
The dataset includes various borrower attributes, for example:
* `loan_amnt`: The listed amount of the loan.
* `term`: The number of payments (36 or 60 months).
* `installment`: The monthly payment owed.
* `sub_grade`: Detailed LC-assigned loan grade.
* `mort_acc`: Number of mortgage accounts (handled via correlation-based imputation).
* and so on . . .

## 🧠 Model Architecture
The model is a Sequential Neural Network with the following structure:
* **Input Layer:** 78 features (one-hot encoded categorical data).
* **Hidden Layers:** Three layers (78 → 39 → 19 neurons) with **ReLU** activation.
* **Regularization:** **Dropout layers (0.2)** applied to each hidden layer to prevent overfitting.
* **Output Layer:** 1 neuron with **Sigmoid** activation for binary classification.
* **Loss Function:** Binary Cross-Entropy.

## 📈 Performance
The model was evaluated using a Classification Report and Confusion Matrix. Special attention was paid to **Recall** for the "Charged Off" class, as missing a potential default is significantly more expensive for a lender than misclassifying a successful repayment.
