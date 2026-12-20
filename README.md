# Customer Churn Prediction

A Machine Learning project that predicts whether a telecom customer is likely to leave a company using customer data and historical patterns.

## Project Overview

Customer churn occurs when customers stop using a company's services. Predicting churn helps businesses identify customers who may leave and take steps to improve customer retention.

This project uses Machine Learning to predict customer churn and provides an interactive web application built with Streamlit.

## Objectives

- Understand and analyze customer data.
- Perform data cleaning and exploratory data analysis (EDA).
- Build and evaluate Machine Learning models.
- Explain model predictions.
- Deploy the trained model using Streamlit.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Explainability:** SHAP
- **Deployment:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

## Dataset

**Dataset:** IBM Telco Customer Churn

- Total records: 7,043
- Total features: 21
- Target variable: `Churn`
- Prediction categories: Yes and No

The dataset contains customer information, services, account details, and payment information.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── 01_Data_Understanding.ipynb
├── 02_Machine_Learning.ipynb
├── 03_Model_Explainability.ipynb
├── 03_Model_Interpretation.ipynb
├── 04_Model_Deployment.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── app.py
├── logistic_churn_model.pkl
├── baseline_model_results.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Model

The project uses a trained Logistic Regression model to predict customer churn.

The model takes customer details as input and predicts:

- Whether the customer is likely to churn.
- The probability of customer churn.

## Model Performance

| Metric | Result |
|---|---|
| Accuracy | To be updated |
| Precision | To be updated |
| Recall | To be updated |
| F1-score | To be updated |

*Replace these placeholders with your actual evaluation results.*

## Streamlit Web Application

The application allows users to enter customer details and receive a churn prediction with a probability score.

### Run the Application

1. Clone the repository:

```bash
git clone https://github.com/gosavivedika199-rgb/Customer-Churn-Prediction.git
```

2. Open the project folder:

```bash
cd Customer-Churn-Prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL displayed in your terminal.

## Future Improvements

- Experiment with additional Machine Learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add more model explainability visualizations.
- Deploy the application online.
- Explore customer retention strategies based on model predictions.
- 
## Live Demo

Try the deployed application here:

[Customer Churn Prediction App]https://customer-churn-prediction-bdvnzqrxabypm36wirjnur.streamlit.app/
## Author

**Vedika Gosavi**

B.Sc. (Voc.) Data Science and Artificial Intelligence Student

GitHub: [gosavivedika199-rgb](https://github.com/gosavivedika199-rgb)

---

*This project was developed for learning and practical application of Data Science and Machine Learning concepts.*
