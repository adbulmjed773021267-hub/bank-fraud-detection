import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb

os.makedirs("models", exist_ok=True)
np.random.seed(42)

# 1. توليد بيانات مالية واقعية (5000 عملية، منها ~5% احتيال)
n_samples = 5000
n_fraud = 250
n_normal = n_samples - n_fraud

# عمليات طبيعية
normal_data = pd.DataFrame({
    "amount": np.random.exponential(scale=180, size=n_normal) + 10,
    "hour": np.random.choice(range(7, 23), size=n_normal),
    "is_international": np.random.binomial(1, 0.05, size=n_normal),
    "new_device": np.random.binomial(1, 0.08, size=n_normal),
    "tx_frequency_1h": np.random.poisson(1.2, size=n_normal) + 1,
    "high_risk_category": np.random.binomial(1, 0.05, size=n_normal),
    "is_fraud": 0
})

# عمليات احتيالية (أنماط شاذة)
fraud_data = pd.DataFrame({
    "amount": np.random.uniform(2500, 15000, size=n_fraud),
    "hour": np.random.choice([0, 1, 2, 3, 4, 5, 23], size=n_fraud),
    "is_international": np.random.binomial(1, 0.75, size=n_fraud),
    "new_device": np.random.binomial(1, 0.80, size=n_fraud),
    "tx_frequency_1h": np.random.randint(5, 15, size=n_fraud),
    "high_risk_category": np.random.binomial(1, 0.70, size=n_fraud),
    "is_fraud": 1
})

df = pd.concat([normal_data, fraud_data], ignore_index=True).sample(frac=1, random_state=42)
features = ["amount", "hour", "is_international", "new_device", "tx_frequency_1h", "high_risk_category"]

X = df[features]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# تقييس البيانات (Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. الخوارزمية الأولى: Isolation Forest (Unsupervised)
iso_forest = IsolationForest(n_estimators=150, contamination=0.05, random_state=42)
iso_forest.fit(X_train_scaled)
iso_pred = (iso_forest.predict(X_test_scaled) == -1).astype(int)
iso_scores = -iso_forest.decision_function(X_test_scaled)

# 3. الخوارزمية الثانية: Autoencoder (بناء شبكة عصبية لإعادة بناء البيانات الطبيعية)
X_train_normal = X_train_scaled[y_train == 0]
autoencoder = MLPRegressor(hidden_layer_sizes=(8, 4, 8), max_iter=300, random_state=42)
autoencoder.fit(X_train_normal, X_train_normal)

reconstructions_train = autoencoder.predict(X_train_normal)
train_errors = np.mean((X_train_normal - reconstructions_train) ** 2, axis=1)
ae_threshold = np.percentile(train_errors, 95)

reconstructions_test = autoencoder.predict(X_test_scaled)
test_errors = np.mean((X_test_scaled - reconstructions_test) ** 2, axis=1)
ae_pred = (test_errors > ae_threshold).astype(int)

# 4. الخوارزمية الثالثة: XGBoost (Supervised)
xgb_model = xgb.XGBClassifier(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.08,
    eval_metric="logloss",
    random_state=42
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

# حفظ مقاييس المقارنة لعرضها في الواجهة
metrics = {
    "Isolation Forest": {
        "Precision": round(precision_score(y_test, iso_pred), 4),
        "Recall": round(recall_score(y_test, iso_pred), 4),
        "F1-Score": round(f1_score(y_test, iso_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, iso_scores), 4),
        "CM": confusion_matrix(y_test, iso_pred).tolist()
    },
    "Autoencoder (MLP)": {
        "Precision": round(precision_score(y_test, ae_pred), 4),
        "Recall": round(recall_score(y_test, ae_pred), 4),
        "F1-Score": round(f1_score(y_test, ae_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, test_errors), 4),
        "CM": confusion_matrix(y_test, ae_pred).tolist()
    },
    "XGBoost": {
        "Precision": round(precision_score(y_test, xgb_pred), 4),
        "Recall": round(recall_score(y_test, xgb_pred), 4),
        "F1-Score": round(f1_score(y_test, xgb_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, xgb_prob), 4),
        "CM": confusion_matrix(y_test, xgb_pred).tolist()
    }
}

# حفظ الملفات
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(iso_forest, "models/iso_forest.pkl")
joblib.dump(autoencoder, "models/autoencoder.pkl")
joblib.dump(ae_threshold, "models/ae_threshold.pkl")
joblib.dump(xgb_model, "models/xgb_model.pkl")
joblib.dump(metrics, "models/metrics.pkl")
df.to_csv("models/sample_transactions.csv", index=False)

print("Done! All 3 models trained and saved successfully in /models folder.")