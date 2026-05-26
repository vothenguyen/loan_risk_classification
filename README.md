# Loan Approval Prediction System

## Overview
This project is a machine learning-based web application for predicting loan approval decisions. It utilizes an XGBoost model trained on historical loan data to assess the creditworthiness of loan applicants. The application provides an interactive dashboard for data visualization and a form for users to input applicant information to receive a real-time prediction.

## Features

- **Interactive Dashboard**: Displays visualizations of average income by approval status and approval rates by loan purpose.
- **Real-time Prediction**: Users can input applicant details (age, income, employment, loan details, etc.) and get an instant approval prediction.
- **Adjustable Approval Threshold**: An admin sidebar slider allows adjusting the probability threshold for loan approval, simulating different risk appetites.
- **Automatic Feature Engineering**: The app automatically calculates derived features such as debt-to-income ratio, loan-to-income ratio, and risk flags.
- **Data Preprocessing Integration**: The app loads a pre-trained preprocessor (ColumnTransformer) to scale and transform input data consistently with the training pipeline.
- **Model Explainability**: Shows the probability score and provides basic advice based on key risk factors (e.g., high DTI).

## Files in the Repository

- `app.py`: Main Streamlit application file.
- `xgboost_model.pkl`: Trained XGBoost model.
- `preprocessor.pkl`: Fitted ColumnTransformer for data preprocessing (includes RobustScaler for income/loan/savings and StandardScaler for other features).
- `sample_data.csv`: Sample dataset used for dashboard visualizations.
- `data.ipynb`: Jupyter notebook detailing the exploratory data analysis, feature engineering, preprocessing, model training (SVM), and evaluation steps.
- `report.md`: Summary report of the project (likely from the notebook).
- `Andrew-Ng-Machine-Learning-Notes-master/`: Supplementary educational material (not part of the core application).

## How to Run the Application

1.  **Clone the repository** (if not already done).
2.  **Install the required dependencies**. It is recommended to use a virtual environment.
    ```bash
    pip install streamlit pandas numpy joblib scikit-learn xgboost shap plotly
    ```
3.  **Navigate to the project directory** containing `app.py`.
4.  **Run the Streamlit app**:
    ```bash
    streamlit run app.py
    ```
5.  Open your web browser to the displayed local URL (usually `http://localhost:8501`).

## How the Application Works

1.  **Model and Preprocessor Loading**: The app loads the pre-trained XGBoost model and the preprocessor pipeline at startup (cached for efficiency).
2.  **Dashboard Visualization**: Upon loading, it attempts to read `sample_data.csv` to generate two bar charts:
    *   Average annual income for approved vs. rejected loans.
    *   Approval rate percentage for each loan intent category.
3.  **User Input Form**: The user fills out a form with the applicant's information.
4.  **Feature Engineering**: When the form is submitted, the app automatically calculates:
    *   `debt_to_income_ratio` = current_debt / annual_income
    *   `loan_to_income_ratio` = loan_amount / annual_income
    *   Binary flags for high-risk DTI (>0.43) and prior defaults/delinquencies.
    *   Estimated monthly payment and total debt-to-credit-score ratio.
5.  **Preprocessing**: The input data (including engineered features) is one-hot encoded for categorical variables (occupation, product type, loan intent). It is then transformed using the loaded `preprocessor.pkl` to ensure scaling matches the training data.
6.  **Prediction**: The preprocessed data is fed into the XGBoost model to obtain the probability of approval.
7.  **Decision**: The probability is compared against the user-adjustable threshold (from the sidebar). If the probability meets or exceeds the threshold, the loan is predicted as approved; otherwise, it is rejected.
8.  **Result Display**: The app shows the probability, the decision, and optionally, advice (e.g., to reduce debt if DTI is high).

## Model Details

*   **Algorithm**: XGBoost (specifically, `XGBClassifier` or similar, saved via `joblib`).
*   **Training Data**: The model was trained on a preprocessed version of the loan approval dataset (as detailed in `data.ipynb`). Preprocessing steps included:
    *   Dropping highly collinear features (`loan_to_income_ratio`, `payment_to_income_ratio`).
    *   One-hot encoding categorical variables (`occupation_status`, `product_type`, `loan_intent`).
    *   Feature scaling using a `ColumnTransformer`:
        *   `RobustScaler` for `annual_income`, `loan_amount`, `savings_assets` (to handle outliers).
        *   `StandardScaler` for all other numerical features.
*   **Performance**: According to the notebook (`data.ipynb`), an optimized SVM model achieved high performance (Accuracy ~0.91, ROC-AUC ~0.97). The XGBoost model deployed in the app is expected to have comparable or better performance.

## Notes

*   The `sample_data.csv` is used solely for the dashboard visualizations. If this file is missing, the app will show a warning but the prediction functionality will remain operational.
*   The preprocessor expects specific column names and order. The app ensures compatibility by adding missing columns with default values (0) and reordering columns to match the preprocessor's expectation.
*   The threshold slider in the sidebar allows administrators to simulate stricter or more lenient lending policies without retraining the model.

## Future Improvements

*   Add more detailed model explainability (e.g., SHAP values).
*   Implement user authentication and history tracking.
*   Allow batch processing via file upload.
*   Integrate with a database to store prediction logs for model monitoring.
*   Deploy the application to a cloud platform (e.g., Streamlit Community Cloud, Heroku).

---
*Developed as part of a machine learning project at the University of Information Technology (UIT).*
