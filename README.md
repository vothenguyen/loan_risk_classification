# Loan Approval Prediction System

## Overview
This project is a machine learning-based web application for predicting loan approval decisions. It utilizes an XGBoost model trained on historical loan data to assess the creditworthiness of loan applicants. The application provides an interactive dashboard for data visualization and a form for users to input applicant information to receive a real-time prediction.

## Features

- **Interactive Dashboard**: Displays visualizations of loan approval distribution, and approval rates by occupation status, product type, and loan intent.
- **Real-time Prediction**: Users can input applicant details (age, income, employment, loan details, etc.) and get an instant approval prediction.
- **Automatic Feature Engineering**: The app automatically calculates derived features such as debt-to-income ratio, loan-to-income ratio, estimated monthly payment, total debt-to-credit score, and prior default flags.
- **Data Preprocessing Integration**: The app loads a pre-trained preprocessor (ColumnTransformer) to scale and transform input data consistently with the training pipeline.
- **Model Explainability**: Shows the prediction probability and provides SHAP explainability visualization to understand feature contributions.

## Files in the Repository

- `app.py`: Main Streamlit application file.
- `weight/best_xgboost_model.joblib`: Trained XGBoost model.
- `weight/preprocessor.joblib`: Fitted ColumnTransformer for data preprocessing (includes RobustScaler for income/loan/savings and StandardScaler for other features).
- `data/Loan_approval_data_2025.csv`: Main historical dataset used for dashboard visualizations.
- `src/XGBoost_model.ipynb`: Jupyter notebook detailing XGBoost model training process.
- `src/full_pipeline.ipynb`: Jupyter notebook showing the full preprocessing and training pipeline.
- `src/processed_data.ipynb`: Jupyter notebook detailing data preprocessing steps.
- `data/Train_Preprocessed_Dataset.csv`: Preprocessed training dataset.
- `data/Test_Preprocessed_Dataset.csv`: Preprocessed test dataset.
- `data/Full_Preprocessed_Dataset.csv`: Full preprocessed dataset.
- `data/overview_dataset.md`: Overview of the dataset characteristics.
- `logs/`: Directory containing user input logs (generated at runtime).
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

1.  **Model and Preprocessor Loading**: The app loads the pre-trained XGBoost model (`best_xgboost_model.joblib`) and the preprocessor pipeline (`preprocessor.joblib`) from the `weight/` directory at startup (cached for efficiency).
2.  **Dashboard Visualization**: Upon loading, it reads `data/Loan_approval_data_2025.csv` to generate four visualizations:
    *   Pie chart showing distribution of approved vs. rejected loans.
    *   Grouped histogram showing approval rates by occupation status.
    *   Grouped histogram showing approval rates by product type.
    *   Grouped histogram showing approval rates by loan intent.
3.  **User Input Form**: The user fills out a form with the applicant's information:
    *   Demographics: Age, occupation status, years employed.
    *   Loan details: Loan amount, loan term (months), product type, loan intent, interest rate.
    *   Financials: Annual income, current debt, savings/assets, credit score, credit history length.
    *   Credit history: Prior defaults, delinquencies (last 2 years), derogatory marks.
4.  **Feature Engineering**: When the form is submitted, the app automatically calculates:
    *   `has_prior_default` = 1 if (defaults_on_file == 1 or delinquencies_last_2yrs > 0) else 0
    *   `estimated_monthly_payment` = (loan_amount * (1 + interest_rate / 100)) / loan_term_months
    *   `debt_to_income_ratio` = current_debt / annual_income
    *   `loan_to_income_ratio` = loan_amount / annual_income
    *   `payment_to_income_ratio` = estimated_monthly_payment / (annual_income / 12)
    *   `total_debt_to_credit_score` = current_debt / credit_score
5.  **Preprocessing**: The input data (including engineered features) is formatted into a dictionary matching the expected features from the preprocessor. Categorical variables (occupation_status, product_type, loan_intent) are one-hot encoded. Missing columns are filled with 0, and the data is reordered to match the preprocessor's expectation. The data is then transformed using the loaded `preprocessor.joblib`.
6.  **Prediction**: The preprocessed data is fed into the XGBoost model to obtain the probability of approval (class 1) and rejection (class 0). The final prediction uses the model's default threshold (0.5 probability).
7.  **Result Display**: The app shows the probability, the decision (approved/rejected), and a SHAP waterfall plot explaining how each feature contributed to the prediction.

## Model Details

*   **Algorithm**: XGBoost (`XGBClassifier`), saved via `joblib`.
*   **Training Data**: The model was trained on a preprocessed version of the loan approval dataset (as detailed in `src/XGBoost_model.ipynb` and `src/full_pipeline.ipynb`). Preprocessing steps included:
    *   Handling missing values and outliers.
    *   One-hot encoding categorical variables (`occupation_status`, `product_type`, `loan_intent`).
    *   Feature scaling using a `ColumnTransformer`:
        *   `RobustScaler` for `annual_income`, `loan_amount`, `savings_assets` (to handle outliers).
        *   `StandardScaler` for all other numerical features.
*   **Performance**: According to the notebooks (`src/XGBoost_model.ipynb`, `src/full_pipeline.ipynb`), the XGBoost model achieved high performance (Accuracy > 0.90, ROC-AUC > 0.95).

## Notes

*   The dashboard visualizations rely on `data/Loan_approval_data_2025.csv`. If this file is missing, the app will show an error in the dashboard section but the prediction functionality will remain operational.
*   The preprocessor expects specific column names and order. The app ensures compatibility by:
    *   Retrieving expected feature names from the preprocessor (via `feature_names_in_` or `get_feature_names_out`).
    *   Initializing a user dictionary with all expected columns set to 0.
    *   Filling in the user-provided values and one-hot encoded categorical features.
    *   Reindexing the final data matrix to match the expected column order (filling missing columns with 0).
*   The prediction uses the model's default probability threshold of 0.5. There is no user-adjustable threshold in the current implementation.
*   User inputs (both raw and engineered features) are logged to `logs/user_inputs.log` for audit and debugging purposes.

## Future Improvements

*   Add more detailed model explainability (e.g., SHAP dependence plots, force plots).
*   Implement user authentication and history tracking.
*   Allow batch processing via file upload for multiple applications.
*   Integrate with a database to store prediction logs for model monitoring and drift detection.
*   Deploy the application to a cloud platform (e.g., Streamlit Community Cloud, Heroku, AWS).
*   Add an adjustable threshold slider in the sidebar to simulate different risk appetites.
*   Include additional model cards and datasheets for transparency.

---
*Developed as part of a machine learning project at the University of Information Technology (UIT).*