import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("\nDATASET SHAPE")
print(df.shape)

print("\nFIRST 10 ROWS")
print(df.head(10))

print("\nDATA INFORMATION")
print(df.info())

print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

df.columns = df.columns.str.strip()

df = df.drop_duplicates()

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

categorical_columns = df.select_dtypes(include=["object"]).columns

for column in categorical_columns:
    df[column] = df[column].astype(str).str.strip()

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df = df.dropna(subset=["Churn"])

df = df.drop(columns=["customerID"])

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"]
)

df["monthly_to_total_ratio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)

df["service_count"] = (
    (df["PhoneService"] == "Yes").astype(int)
    + (df["MultipleLines"] == "Yes").astype(int)
    + (df["OnlineSecurity"] == "Yes").astype(int)
    + (df["OnlineBackup"] == "Yes").astype(int)
    + (df["DeviceProtection"] == "Yes").astype(int)
    + (df["TechSupport"] == "Yes").astype(int)
    + (df["StreamingTV"] == "Yes").astype(int)
    + (df["StreamingMovies"] == "Yes").astype(int)
)

df.to_csv("cleaned_customer_churn.csv", index=False)

print("\nDATASET SHAPE AFTER CLEANING")
print(df.shape)

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xlabel("Contract")
plt.ylabel("Customers")
plt.xticks(rotation=15)
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True)
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure Months")
plt.ylabel("Customers")
plt.show()

plt.figure(figsize=(10, 7))
numeric_data = df.select_dtypes(include=np.number)
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Matrix")
plt.show()

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
        max_depth=8
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        max_depth=12,
        min_samples_split=5
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7)
}

results = []

trained_models = {}

for model_name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    trained_models[model_name] = pipeline

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC AUC",
    ascending=False
)

print("\nMODEL PERFORMANCE")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBEST MODEL")
print(best_model_name)

best_predictions = best_model.predict(X_test)
best_probabilities = best_model.predict_proba(X_test)[:, 1]

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        best_predictions,
        target_names=["No Churn", "Churn"]
    )
)

print("\nROC AUC")
print(roc_auc_score(y_test, best_probabilities))

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

cv_scores = cross_val_score(
    best_model,
    X,
    y,
    cv=5,
    scoring="roc_auc"
)

print("\n5-FOLD CROSS VALIDATION ROC AUC")
print(cv_scores)

print("\nMEAN CROSS VALIDATION ROC AUC")
print(cv_scores.mean())

if best_model_name == "Random Forest":

    param_grid = {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [8, 12, 16],
        "model__min_samples_split": [2, 5, 10]
    }

    grid_search = GridSearchCV(
        best_model,
        param_grid,
        cv=3,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(grid_search.best_params_)

    tuned_predictions = best_model.predict(X_test)
    tuned_probabilities = best_model.predict_proba(X_test)[:, 1]

    print("\nTUNED MODEL PERFORMANCE")
    print(
        classification_report(
            y_test,
            tuned_predictions,
            target_names=["No Churn", "Churn"]
        )
    )

    print(
        "Tuned ROC AUC:",
        roc_auc_score(y_test, tuned_probabilities)
    )

with open("churn_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nMODEL SAVED AS churn_model.pkl")

def predict_customer(customer_data):

    customer_df = pd.DataFrame([customer_data])

    customer_df["TotalCharges"] = pd.to_numeric(
        customer_df["TotalCharges"],
        errors="coerce"
    )

    customer_df["TotalCharges"] = customer_df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    customer_df["tenure_group"] = pd.cut(
        customer_df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )

    customer_df["monthly_to_total_ratio"] = (
        customer_df["MonthlyCharges"] /
        (customer_df["TotalCharges"] + 1)
    )

    customer_df["service_count"] = (
        (customer_df["PhoneService"] == "Yes").astype(int)
        + (customer_df["MultipleLines"] == "Yes").astype(int)
        + (customer_df["OnlineSecurity"] == "Yes").astype(int)
        + (customer_df["OnlineBackup"] == "Yes").astype(int)
        + (customer_df["DeviceProtection"] == "Yes").astype(int)
        + (customer_df["TechSupport"] == "Yes").astype(int)
        + (customer_df["StreamingTV"] == "Yes").astype(int)
        + (customer_df["StreamingMovies"] == "Yes").astype(int)
    )

    prediction = best_model.predict(customer_df)[0]
    probability = best_model.predict_proba(customer_df)[0][1]

    result = "LIKELY TO CHURN" if prediction == 1 else "LIKELY TO STAY"

    print("\nCUSTOMER PREDICTION")
    print("Prediction:", result)
    print("Churn Probability:", round(probability * 100, 2), "%")

    return result, probability

sample_customer = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 450.0
}

predict_customer(sample_customer)

print("\nPROJECT COMPLETED SUCCESSFULLY")
