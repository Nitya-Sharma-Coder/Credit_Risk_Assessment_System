import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,recall_score,precision_score,f1_score,confusion_matrix,precision_recall_curve,classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import cross_validate
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV,calibration_curve
from sklearn.metrics import brier_score_loss
import shap
from scipy.stats import uniform,randint

df = pd.read_csv("credit_risk_dataset.csv")
# print(df.shape)
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df["loan_status"].unique())
# print(df["loan_status"].value_counts())
# print((df["person_age"]>100).sum())
# print((df["person_emp_length"]>60).sum())

# sns.countplot(x="loan_status",data=df)
# plt.show()
# numerical_cols = df.select_dtypes(include=np.number).columns
# # print(numerical_cols)
# for i in numerical_cols:
#     sns.boxplot(x=df[i])
#     plt.show()

# sns.heatmap(df.corr(numeric_only=True),annot=True)
# plt.show()

# sns.histplot(data=df,x="person_age",bins=30,kde=True)
# plt.show()


# sns.histplot(data=df,x="person_income",bins=30,kde=True)
# plt.show()

# sns.histplot(data=df, x="loan_amnt", bins=30, kde=True)
# plt.show()

"""sns.barplot(data=df,x="loan_grade", y="loan_status")
plt.show()

sns.barplot(data=df,x="person_home_ownership",y="loan_status")
plt.show()

sns.barplot(data=df,x="loan_intent",y="loan_status")
plt.show()"""

df_copy = df.copy()
# print(df_copy.shape[0])
df_copy.drop_duplicates(inplace=True)
# print(df_copy.shape)

# remove age below 18 and above 100
df_copy = df_copy[df_copy["person_age"] >=18]
df_copy = df_copy[df_copy["person_age"] <=100]

# remove employment length greather than age or extreme outlier (>60)
df_copy = df_copy[(df_copy["person_emp_length"].isna())| ((df_copy["person_emp_length"] <= df_copy["person_age"])&(df_copy["person_emp_length"] <= 60))]

# remove thw row with zero or negrative income and laon amount
# print(df_copy["person_income"].min())
# print(df_copy["loan_amnt"].min())
df_copy = df_copy[df_copy["loan_amnt"] > 0]
# print("Original Dataset Shape:", df.shape)
# print("Cleaned Dataset Shape:", df_copy.shape)

X = df_copy.drop("loan_status",axis=True)
y = df_copy["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

# class-weight balance   handle imbalance class
class_count = y_train.value_counts()
scale_weight = class_count[0]/class_count[1]
# print(scale_weight)

numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
# print("Total Columns:", len(numerical_cols) + len(categorical_cols))
# Pipeline
numerical_pipeline = Pipeline(steps=
[
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="constant",fill_value="Missing")),
    ("encoder",OneHotEncoder(handle_unknown='ignore'))
])

preprocessor_lr = ColumnTransformer(
    transformers=[
        ("num",numerical_pipeline,numerical_cols),
        ("cat",categorical_pipeline,categorical_cols)
    ]
)

preprocessor_xg = ColumnTransformer(
    transformers=[
        ('num',Pipeline([('imputer',SimpleImputer(strategy='median'))]),numerical_cols),
        ('cat',Pipeline([("imputer",SimpleImputer(strategy="constant",fill_value="Missing")),
        ("encoder",OneHotEncoder(handle_unknown='ignore'))]),categorical_cols)

    ]
)


# cross validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}

# Logistic Regression Pipeline
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor_lr),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# XGBoost Pipeline
xgb_pipeline = Pipeline([
    ("preprocessor", preprocessor_xg),
    ("model", XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=5,
        scale_pos_weight=scale_weight,
        random_state=42
    ))
])

# Random forest
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor_xg),
    ("model", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


for cv_name, pipe in [("Logistic Regression", lr_pipeline),("XGBoost",xgb_pipeline),("Randon Forest",rf_pipeline)]:
    cv_result = cross_validate(pipe,X_train,y_train,cv=cv,scoring=scoring,n_jobs=-1)
    print(cv_name)
    # print(f"ROC & AUC: {cv_result["test_roc_auc"].mean()}")
    # print(f"accuracy: {cv_result["test_accuracy"].mean()}")
    # print(f"Precision : {cv_result["test_precision"].mean()}")
    # print(f"recall: {cv_result["test_recall"].mean()}")
    # print(f"f1: {cv_result["test_f1"].mean()}")
    # print("-----------")

# we have to evaluate logistic model and XGBoost model on the basis of their metrics
def evaluate_model(model_name,model,X_test,y_test):
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:,1]
    # metrics
    accuracy_s = accuracy_score(y_test,y_pred)
    precision_s = precision_score(y_test,y_pred)
    recall_s = recall_score(y_test,y_pred)
    f1_s = f1_score(y_test,y_pred)

    # confusion matrix
    cm = confusion_matrix(y_test,y_pred)
    class_report = classification_report(y_test,y_pred)

    print(f"accuracy :{accuracy_s:.2f}")
    print(f"precision :{precision_s:.2f}")
    print(f"recall:{recall_s:.2f}")
    print(f"f1 :{f1_s:.2f}")
    print("-------")
    print(f"{model_name} Classififcation report :")
    print("class report",class_report)

    # plotting classification 
    sns.heatmap(cm,annot=True,fmt="d")
    plt.title(f"{model_name} Confusion matrix :")
    plt.show()

    # roc and auc
    precision,recall,threshold = precision_recall_curve(y_test,y_pred_prob)
    plt.plot(recall,precision)
    plt.xlabel("recall")
    plt.ylabel('Precision')
    plt.title(f"{model_name} precision-recall curve")
    plt.show()

lr_pipeline.fit(X_train,y_train)
xgb_pipeline.fit(X_train,y_train)
rf_pipeline.fit(X_train,y_train)

# evaluate_model("Baseline Logistic Model",lr_pipeline,X_test,y_test)
# evaluate_model("XGBoot Model",xgb_pipeline,X_test,y_test)
# evaluate_model("Randon Forest",rf_pipeline,X_test,y_test)


# hyperparameters
param_grid = {
    "model__n_estimators": randint(150, 600),
    "model__max_depth": randint(3, 9),
    "model__learning_rate": uniform(0.01, 0.19),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": randint(1, 10),
    "model__gamma": uniform(0, 5)
}

random_search = RandomizedSearchCV(
    xgb_pipeline,
    param_grid,
    n_iter=30,
    scoring="average_precision",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train,y_train)
# print(random_search.best_params_)
# print(random_search.best_score_)

best_xgb_model = random_search.best_estimator_
# evaluate_model(
#     "Tuned XGBoost",
#     best_xgb_model,
#     X_test,
#     y_test
# )

# propability calibration
# calibrate model
calibrate_model = CalibratedClassifierCV(
    estimator=best_xgb_model,method='sigmoid',cv=5
)
calibrate_model.fit(X_train,y_train)
# get probability
uncalibrated = best_xgb_model.predict_proba(X_test)[:, 1]
y_calibrated_prob = calibrate_model.predict_proba(X_test)[:, 1]
# create calibration curves
actual_uncal, predict_uncal = calibration_curve(y_test,uncalibrated, n_bins=10)
actual_cal, predict_cal = calibration_curve(y_test,y_calibrated_prob, n_bins=10)
# plt.plot([0,1],[0,1],'k-',label="prefect")
# plt.plot(
#     predict_uncal,
#     actual_uncal,
#     "o-",
#     label = "uncalibrated"
# )
# plt.plot(
#     predict_cal,
#     actual_cal,
#     "o-",
#     label = "calibrated"
# )
# plt.legend()
# plt.show()
brier_uncal = brier_score_loss(y_test, uncalibrated)
brier_cal = brier_score_loss(y_test, y_calibrated_prob)
# print("Uncalibrated Brier Score:", brier_uncal)
# print("Calibrated Brier Score:", brier_cal)

# threshold tuning 
# threshold = [0.40, 0.45, 0.50, 0.55, 0.60,0.64,0.65]
# for i in threshold:
#     y_pred_threshold = (
#         y_calibrated_prob >=i
#     ).astype(int)

#     # accuracy = accuracy_score(y_test, y_pred_threshold)
#     # precision = precision_score(y_test, y_pred_threshold)
#     # recall = recall_score(y_test, y_pred_threshold)
#     # f1 = f1_score(y_test, y_pred_threshold)

#     # print(f"\nThreshold: {i}")
#     # print(f"Accuracy: {accuracy:.4f}")
#     # print(f"Precision: {precision:.4f}")
#     # print(f"Recall: {recall:.4f}")
#     # print(f"F1-score: {f1:.4f}")
#     # print("----------------------")

best_threshold = 0.60

y_final_pred = (
    y_calibrated_prob >= best_threshold
).astype(int)

# cm = confusion_matrix(y_test, y_final_pred)
# print(classification_report(y_test, y_final_pred))
# sns.heatmap(cm, annot=True, fmt="d")
# plt.title("Tuned XGBoost - Threshold 0.60")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.show()

# shap
# Preprocess test data
X_test_processed = best_xgb_model.named_steps["preprocessor"].transform(X_test)
# get fearture name  
feature_names = best_xgb_model.named_steps["preprocessor"].get_feature_names_out()
#  Create SHAP explainer
expainer = shap.TreeExplainer(
    best_xgb_model.named_steps["model"]
)
# cal shap value
shap_values = expainer(X_test_processed)
# SHAP Summary Plot
# shap.summary_plot(
#     shap_values,
#     X_test_processed,
#     feature_names=feature_names
# )
# SHAP Feature Importance Bar Plot
"""shap.summary_plot(
    shap_values,
    X_test_processed,
    feature_names=feature_names,
    plot_type="bar"
)
# SHAP Waterfall Plot
# Create explanation with actual feature names

waterfall_explanation = shap.Explanation(
    values=shap_values.values[0],
    base_values=shap_values.base_values[0],
    data=X_test_processed[0].toarray().flatten()
        if hasattr(X_test_processed[0], "toarray")
        else X_test_processed[0],
    feature_names=feature_names
)
# SHAP Waterfall Plot
shap.plots.waterfall(
    waterfall_explanation,
    max_display=15
)"""

import joblib

# Create final model bundle
final_model_bundle = {
    "model": calibrate_model,
    "base_model": best_xgb_model,
    "threshold": best_threshold,
    "feature_names": feature_names
}

joblib.dump(final_model_bundle,"credit_risk_final_model.pkl")
# print("model saved successfully")
loaded_model = joblib.load("credit_risk_final_model.pkl")
# print("Model Loaded Successfully!")

# Get calibrated probabilities
y_prob = loaded_model["model"].predict_proba(X_test)[:, 1]
# Apply saved threshold
threshold = loaded_model["threshold"]
y_pred = (y_prob >= threshold).astype(int)
print("First 10 Predictions:", y_pred[:10])
print("First 10 Probabilities:", y_prob[:10])
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# New Customer Details
new_customer = pd.DataFrame([{
    "person_age": 25,
    "person_income": 45000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4
}])
# Predict Default Probability
default_probability = loaded_model["model"].predict_proba(
    new_customer
)[0][1]

# Apply Threshold
if default_probability >= loaded_model["threshold"]:
    prediction = "Default"
else:
    prediction = "Non-Default"
print("Default Probability:", round(default_probability * 100, 2), "%")
print("Final Prediction:", prediction)