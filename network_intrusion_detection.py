"""
Network Intrusion Detection - Classification Project
Dataset: NSL-KDD (Kaggle)
  Kaggle page: https://www.kaggle.com/datasets/sampadab17/network-intrusion-detection
  File used  : Train_data.csv  (put it inside a folder called "data")
Goal: classify each network connection as  normal  or  anomaly (attack).
Models: Logistic Regression, Decision Tree, Random Forest, KNN
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ---------------------------------------------------------------- 1) Load
path = sys.argv[1] if len(sys.argv) > 1 else "data/Train_data.csv"
df = pd.read_csv(path)

# Some NSL-KDD copies (KDDTrain+.txt) have no header -> add the column names
if "class" not in df.columns:
    cols = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
            "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
            "num_compromised", "root_shell", "su_attempted", "num_root",
            "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
            "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
            "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
            "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
            "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
            "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
            "dst_host_srv_rerror_rate", "class", "difficulty"]
    df = pd.read_csv(path, header=None, names=cols).drop(columns="difficulty")
    df["class"] = df["class"].apply(lambda x: "normal" if x == "normal" else "anomaly")

print("Rows:", df.shape[0], "| Columns:", df.shape[1])
print(df["class"].value_counts(), "\n")

# ------------------------------------------------------------- 2) Preprocess
df = df.drop_duplicates()
print("Missing values:", df.isnull().sum().sum())

# Text columns (protocol_type, service, flag) -> numbers
for col in ["protocol_type", "service", "flag"]:
    df[col] = LabelEncoder().fit_transform(df[col])

y = (df["class"] == "anomaly").astype(int)       # 1 = attack, 0 = normal
X = df.drop(columns="class")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ------------------------------------------------------------ 3) Train models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results, predictions = {}, {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    predictions[name] = model.predict(X_test_s)
    results[name] = accuracy_score(y_test, predictions[name])
    print(f"{name:20s} accuracy = {results[name]:.4f}")

# ----------------------------------------------------------- 4) Best model
best = max(results, key=results.get)
print("\nBest model:", best)
print(classification_report(y_test, predictions[best], target_names=["normal", "anomaly"]))

# Most important features for detecting attacks (Random Forest)
rf = models["Random Forest"]
top = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
print("Top 10 important features:\n", top.round(4))

# ---------------------------------------------------------------- 5) Plots
ConfusionMatrixDisplay(confusion_matrix(y_test, predictions[best]),
                       display_labels=["normal", "anomaly"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best}")
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

plt.bar(results.keys(), results.values(), color="steelblue")
plt.ylim(0.9, 1.0)
plt.ylabel("Accuracy")
plt.title("Model Comparison - Network Intrusion Detection")
plt.xticks(rotation=15)
plt.savefig("model_comparison.png", dpi=120, bbox_inches="tight")
plt.close()

top.sort_values().plot(kind="barh", color="darkorange")
plt.title("Top 10 Features (Random Forest)")
plt.savefig("feature_importance.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved: confusion_matrix.png, model_comparison.png, feature_importance.png")
