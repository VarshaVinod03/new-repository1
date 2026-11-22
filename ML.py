#1.Linear Regression
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load and inspect dataset
df = pd.read_csv("DatasetLR.csv")
print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

features = ["Study_Hours", "Sleep_Hours", "Attendance", "Previous_Score", "Assignments_Completed"]
X = df[features]
y = df["Exam_Score"]

# 2. Correlation analysis
corr = df.corr(numeric_only=True)
print("\nCorrelation Matrix:\n", corr)
best = corr["Exam_Score"].drop("Exam_Score").abs().idxmax()
print("Strongest feature:", best)

plt.scatter(df[best], y)
plt.xlabel(best)
plt.ylabel("Exam_Score")
plt.show()

# 3. Split data and train Linear Regression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("\nPredictions:", pred)

# 4. Regression equation
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("Equation: Exam_Score =", model.intercept_, "+", dict(zip(features, model.coef_)))

# Function to calculate evaluation metrics
def evaluate(y, pred, p):
    mae = mean_absolute_error(y, pred)
    mse = mean_squared_error(y, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, pred)
    adj = 1 - (1-r2)*(len(y)-1)/(len(y)-p-1)
    return [mae, mse, rmse, r2, adj]

# 5. Model evaluation
names = ["MAE", "MSE", "RMSE", "R2", "Adjusted R2"]
print("\nEvaluation:", dict(zip(names, evaluate(y_test, pred, X_test.shape[1]))))

# 6. Effect of adding predictors
results = []
for cols in [["Study_Hours"], ["Study_Hours", "Sleep_Hours"], features]:
    m = LinearRegression().fit(X_train[cols], y_train)
    results.append(evaluate(y_test, m.predict(X_test[cols]), len(cols)))

comparison = pd.DataFrame(results, index=["Model 1", "Model 2", "Model 3"], columns=names)
print("\nModel Comparison:\n", comparison.round(4))
print("Best model based on R2:", comparison["R2"].idxmax())

# Prepare data for Gradient Descent
scaler = StandardScaler()
A = scaler.fit_transform(X_train)
B = scaler.transform(X_test)
yt = y_train.values
m = len(yt)

# Gradient Descent function
def gradient_descent(A, y, lr, epochs=1000):
    w = np.zeros(A.shape[1])
    b = 0
    costs = []

    for i in range(epochs):
        error = A @ w + b - y
        w -= lr * (A.T @ error) / len(y)
        b -= lr * np.mean(error)
        costs.append(np.mean(error**2))

    return w, b, costs

# 7. Multiple Linear Regression using Gradient Descent
w, b, cost = gradient_descent(A, yt, 0.01)
gd_pred = B @ w + b
print("\nFinal Weights:", w)
print("Final Bias:", b)
print("Gradient Descent Evaluation:", dict(zip(names, evaluate(y_test, gd_pred, X.shape[1]))))

# 8. Learning Rate Experiment
rates = [0.001, 0.01, 0.1]
plt.figure()

for lr in rates:
    w1, b1, costs = gradient_descent(A, yt, lr)
    p1 = B @ w1 + b1
    print("\nLearning Rate:", lr)
    print(dict(zip(names, evaluate(y_test, p1, X.shape[1]))))
    plt.plot(costs, label=str(lr))

plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.legend()
plt.show()

# 9. Scikit-learn vs Gradient Descent
sk_metrics = evaluate(y_test, pred, X.shape[1])
gd_metrics = evaluate(y_test, gd_pred, X.shape[1])
comparison = pd.DataFrame([sk_metrics, gd_metrics],
    index=["Scikit-learn", "Gradient Descent"], columns=names)
print("\nModel Comparison:\n", comparison.round(4))

# 10. Prediction for a new student
student = pd.DataFrame([[6, 7, 90, 75, 85]], columns=features)
print("\nNew Student Details:\n", student)
print("Predicted Exam Score:", model.predict(student)[0])

#2. Naive Bayes

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import *

# 1. Load and understand dataset
df = pd.read_csv("Naive_Bayes_Dataset.xlsx.csv")
print(df.head(10))
print("Shape:", df.shape)
print("Class Distribution:\n", df["Result"].value_counts())

features = ["Study_Hours_Per_Day", "Attendance_Percent", "Assignment_Score_Percent", "Previous_Marks_Percent", "Study_Level", "Attendance_Level", "Assignment_Level"]
cat = ["Study_Level", "Attendance_Level", "Assignment_Level"]
num = features[:4]
target = "Result"

df["Result"].value_counts().plot(kind="bar")
plt.show()

print("Numerical Features:", num)
print("Categorical Features:", cat)

# 2. Bayes theorem
total = len(df)
prior = df[target].value_counts() / total
print("\nPrior Probabilities:\n", prior)

for f in cat:
    print("\n", f)
    print(pd.crosstab(df[f], df[target], normalize="columns"))

student = {"Study_Level": "High", "Attendance_Level": "High", "Assignment_Level": "High"}
likelihood = {}

for cls in ["Pass", "Fail"]:
    likelihood[cls] = 1
    for f in cat:
        p = ((df[f] == student[f]) & (df[target] == cls)).sum() / (df[target] == cls).sum()
        likelihood[cls] *= p
        print(f, cls, p)

posterior = {c: likelihood[c] * prior[c] for c in ["Pass", "Fail"]}
total_p = sum(posterior.values())
print("\nPosterior:", {c: posterior[c]/total_p for c in posterior})
print("Prediction:", max(posterior, key=posterior.get))

# 3. Laplace smoothing
for f in cat:
    print("\n", f)
    for value in df[f].unique():
        print(value, {c: (((df[f] == value) & (df[target] == c)).sum()+1) /
                      ((df[target] == c).sum()+df[f].nunique()) for c in ["Pass", "Fail"]})

# 4. Gaussian Naive Bayes
le = LabelEncoder()
y = le.fit_transform(df[target])
X = df[num]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
model = GaussianNB()
model.fit(X_train, y_train)
pred = model.predict(X_test)

cm = confusion_matrix(y_test, pred)
print("\nGaussian NB Predictions:", le.inverse_transform(pred))
print("Actual:", le.inverse_transform(y_test))
print("Confusion Matrix:\n", cm)
print("TN, FP, FN, TP:", cm.ravel())
ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot()
plt.show()

print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))
print("Recall:", recall_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))
print("F1 Score:", f1_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))

# 5. Categorical Naive Bayes
X = df[cat].copy()
encoders = {}

for f in cat:
    encoders[f] = LabelEncoder()
    X[f] = encoders[f].fit_transform(X[f])

y = le.fit_transform(df[target])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

model = CategoricalNB()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nCategorical NB Actual:", le.inverse_transform(y_test))
print("Predicted:", le.inverse_transform(pred))
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))
print("Recall:", recall_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))
print("F1 Score:", f1_score(y_test, pred, pos_label=le.transform(["Pass"])[0]))

# 6. Predict 3 new students
new = pd.DataFrame({
    "Study_Level": ["High", "Medium", "Low"],
    "Attendance_Level": ["High", "Medium", "Low"],
    "Assignment_Level": ["High", "Medium", "Low"]
})

new_encoded = new.copy()
for f in cat:
    new_encoded[f] = encoders[f].transform(new[f])

pred = model.predict(new_encoded)
prob = model.predict_proba(new_encoded)

print("\nNew Student Predictions:")
for i in range(3):
    print("\nStudent", i+1)
    print(new.iloc[i].to_dict())
    print("Fail Probability:", prob[i][list(le.classes_).index("Fail")])
    print("Pass Probability:", prob[i][list(le.classes_).index("Pass")])
    print("Prediction:", le.inverse_transform([pred[i]])[0])

#3. Decision Tree
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import *

# 1. Load and understand dataset
df = pd.read_excel("Decision_Tree_Dataset.xlsx")
print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

features = ["Study_Hours_Per_Day", "Attendance_Percent",
            "Assignment_Score_Percent", "Previous_Marks_Percent"]
target = "Result"

print("Features:", features)
print("Target:", target)
print(df[target].value_counts())
df[target].value_counts().plot(kind="bar", title="Class Distribution")
plt.show()

X = df[features]
le = LabelEncoder()
y = le.fit_transform(df[target])

# 2. Entropy, Gini and Information Gain
def entropy(data):
    p = data.value_counts() / len(data)
    return -np.sum(p * np.log2(p))

def gini(data):
    p = data.value_counts() / len(data)
    return 1 - np.sum(p**2)

print("Entropy:", entropy(df[target]))
print("Gini:", gini(df[target]))

f = features[0]
values = sorted(df[f].unique())
thresholds = [(values[i] + values[i+1])/2 for i in range(len(values)-1)]
gains = []

for t in thresholds:
    left = df[df[f] <= t][target]
    right = df[df[f] > t][target]
    weighted = len(left)/len(df)*entropy(left) + len(right)/len(df)*entropy(right)
    gains.append(entropy(df[target]) - weighted)

print("Thresholds:", thresholds)
print(pd.DataFrame({"Threshold": thresholds, "Information Gain": gains}))

best = np.argmax(gains)
best_threshold = thresholds[best]
print("Best Feature:", f)
print("Best Threshold:", best_threshold)
print("Best Information Gain:", gains[best])

plt.plot(thresholds, gains, marker="o")
plt.xlabel("Threshold")
plt.ylabel("Information Gain")
plt.title("Information Gain vs Threshold")
plt.grid()
plt.show()

# 3. Decision Tree Construction
left = df[df[f] <= best_threshold]
right = df[df[f] > best_threshold]

print("Root Node:", f, "<=", best_threshold)
print("Root Records:", len(df))
print("Root Classes:\n", df[target].value_counts())

for name, branch in [("Left", left), ("Right", right)]:
    print(name, "Branch Records:", len(branch))
    print(branch[target].value_counts())
    if branch[target].nunique() == 1:
        print("Leaf Node:", branch[target].iloc[0])
    else:
        print("Needs Further Splitting")

model = DecisionTreeClassifier(criterion="gini", random_state=42)
model.fit(X, y)

print("Nodes:", model.tree_.node_count)
print("Leaf Nodes:", model.get_n_leaves())
print("Depth:", model.get_depth())
print("Feature Importance:", model.feature_importances_)

plt.figure(figsize=(15, 8))
plot_tree(model, feature_names=features, class_names=le.classes_,
          filled=True, rounded=True)
plt.show()

# 4. Prediction and Model Evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)

model = DecisionTreeClassifier(criterion="gini", random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

cm = confusion_matrix(y_test, pred)
print("Training Size:", len(X_train))
print("Testing Size:", len(X_test))
print("Actual:", le.inverse_transform(y_test))
print("Predicted:", le.inverse_transform(pred))
print("Confusion Matrix:\n", cm)

ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot()
plt.show()

print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, average="weighted", zero_division=0))
print("Recall:", recall_score(y_test, pred, average="weighted", zero_division=0))
print("F1 Score:", f1_score(y_test, pred, average="weighted", zero_division=0))

if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

print("TP: Correct positive predictions")
print("TN: Correct negative predictions")
print("FP: Negative wrongly predicted positive")
print("FN: Positive wrongly predicted negative")

# 5. Feature Importance and Tree Complexity
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print(importance)
importance.plot(x="Feature", y="Importance", kind="bar", legend=False)
plt.show()

depths = range(1, 11)
train_acc, test_acc = [], []

for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, tree.predict(X_train)))
    test_acc.append(accuracy_score(y_test, tree.predict(X_test)))

print(pd.DataFrame({"Depth": depths, "Train": train_acc, "Test": test_acc}))
plt.plot(depths, train_acc, marker="o", label="Training")
plt.plot(depths, test_acc, marker="o", label="Testing")
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

for d, tr, te in zip(depths, train_acc, test_acc):
    status = "Underfitting" if tr < 0.8 and te < 0.8 else "Overfitting" if tr-te > 0.1 else "Reasonable Fit"
    print(d, round(tr, 4), round(te, 4), status)

for parameter, values in [
    ("min_samples_split", [2, 5, 10, 20, 30]),
    ("min_samples_leaf", [1, 2, 5, 10, 20])
]:
    tr_acc, te_acc = [], []
    for v in values:
        tree = DecisionTreeClassifier(**{parameter: v}, random_state=42)
        tree.fit(X_train, y_train)
        tr_acc.append(accuracy_score(y_train, tree.predict(X_train)))
        te_acc.append(accuracy_score(y_test, tree.predict(X_test)))

    print(pd.DataFrame({parameter: values, "Train": tr_acc, "Test": te_acc}))
    plt.plot(values, tr_acc, marker="o", label="Training")
    plt.plot(values, te_acc, marker="o", label="Testing")
    plt.xlabel(parameter)
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.show()

print("max_depth controls tree depth.")
print("min_samples_split controls samples needed to split.")
print("min_samples_leaf controls minimum samples in a leaf.")

# 6. Gini vs Entropy and New Predictions
models = {}
for criterion in ["gini", "entropy"]:
    tree = DecisionTreeClassifier(criterion=criterion, random_state=42)
    tree.fit(X_train, y_train)
    models[criterion] = tree
    print(criterion, "Accuracy:", accuracy_score(y_test, tree.predict(X_test)))
    print("Depth:", tree.get_depth(), "Nodes:", tree.tree_.node_count,
          "Leaves:", tree.get_n_leaves())

print(pd.DataFrame({
    "Criterion": ["Gini", "Entropy"],
    "Accuracy": [accuracy_score(y_test, models[c].predict(X_test)) for c in models],
    "Depth": [models[c].get_depth() for c in models],
    "Nodes": [models[c].tree_.node_count for c in models],
    "Leaves": [models[c].get_n_leaves() for c in models]
}))

for criterion, tree in models.items():
    plt.figure(figsize=(15, 8))
    plot_tree(tree, feature_names=features, class_names=le.classes_,
              filled=True, rounded=True)
    plt.title(criterion + " Decision Tree")
    plt.show()

new = pd.DataFrame({
    "Study_Hours_Per_Day": [2.5, 5.5, 8.0],
    "Attendance_Percent": [65, 85, 95],
    "Assignment_Score_Percent": [55, 75, 92],
    "Previous_Marks_Percent": [50, 70, 88]
})

print("New Students:\n", new)

for criterion, tree in models.items():
    new_pred = le.inverse_transform(tree.predict(new))
    print(criterion, "Predictions:", new_pred)

print("Assignment Completed")

#4. K- Nearest Neighbors(KNN)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import *

# 1. Load and understand dataset
df = pd.read_excel("KNN_Dataset.xlsx")
print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

features = ["RAM_GB", "Storage_GB", "Battery_mAh", "Camera_MP"]
target = "Category"

print("Features:", features)
print("Target:", target)
print("Numerical Features:", df[features].select_dtypes(include="number").columns.tolist())
print("Data Types:\n", df.dtypes)
print("Classes:", df[target].unique())
print("Number of Classes:", df[target].nunique())

classes = df[target].value_counts()
print("Class Distribution:\n", classes)
classes.plot(kind="bar", title="Smartphone Category Distribution")
plt.show()

X = df[features]
y = df[target]

# 2. Manual KNN using Euclidean Distance
new_phone = pd.DataFrame([{
    "RAM_GB": 8, "Storage_GB": 128,
    "Battery_mAh": 5000, "Camera_MP": 64
}])

dist = np.sqrt(((X - new_phone.iloc[0])**2).sum(axis=1))
df["Distance"] = dist

print("Distances:\n", df[["Phone_ID", "Category", "Distance"]])
sorted_df = df.sort_values("Distance")
print("Sorted Records:\n", sorted_df[["Phone_ID", "Category", "Distance"]])

K = 5
nearest = sorted_df.head(K)
print("Nearest Neighbors:\n", nearest[["Phone_ID", "Category", "Distance"]])
votes = nearest["Category"].value_counts()
print("Class Votes:\n", votes)
print("Manual Prediction:", votes.idxmax())

# 3. Feature Scaling and KNN Working
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
new_scaled = scaler.transform(new_phone)

before = np.sqrt(((X - new_phone.iloc[0])**2).sum(axis=1))
after = np.sqrt(((X_scaled - new_scaled)**2).sum(axis=1))

df["Before Scaling"] = before
df["After Scaling"] = after

before_nearest = df.nsmallest(K, "Before Scaling")
after_nearest = df.nsmallest(K, "After Scaling")

print("Before Scaling:\n", before_nearest[["Phone_ID", "Category", "Before Scaling"]])
print("After Scaling:\n", after_nearest[["Phone_ID", "Category", "After Scaling"]])

print("Neighbor Comparison:")
print(pd.DataFrame({
    "Before Scaling": before_nearest["Phone_ID"].tolist(),
    "After Scaling": after_nearest["Phone_ID"].tolist()
}))

votes = after_nearest["Category"].value_counts()
print("Scaled Majority Votes:\n", votes)
print("Scaled Prediction:", votes.idxmax())
print("KNN Steps: Input -> Scaling -> Distance -> Sorting -> K Neighbors -> Voting -> Prediction")

# 4. KNN using Scikit-learn and Model Evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=K)
knn.fit(X_train_scaled, y_train)
pred = knn.predict(X_test_scaled)

print("Training Size:", len(X_train))
print("Testing Size:", len(X_test))
print("Predictions:\n", pd.DataFrame({
    "Actual": y_test.values, "Predicted": pred
}))

cm = confusion_matrix(y_test, pred)
print("Confusion Matrix:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=knn.classes_).plot()
plt.show()

print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, average="weighted", zero_division=0))
print("Recall:", recall_score(y_test, pred, average="weighted", zero_division=0))
print("F1 Score:", f1_score(y_test, pred, average="weighted", zero_division=0))

print("TP = Correct positive predictions")
print("TN = Correct negative predictions")
print("FP = Negative wrongly predicted positive")
print("FN = Positive wrongly predicted negative")

for i, name in enumerate(knn.classes_):
    TP = cm[i, i]
    FN = cm[i, :].sum() - TP
    FP = cm[:, i].sum() - TP
    TN = cm.sum() - TP - FN - FP
    print(name, "TP:", TP, "TN:", TN, "FP:", FP, "FN:", FN)

# 5. Selecting the Best K
k_values = range(1, 16)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    accuracies.append(accuracy_score(y_test, model.predict(X_test_scaled)))

print("Accuracy for different K:\n",
      pd.DataFrame({"K": list(k_values), "Accuracy": accuracies}))

best_k = list(k_values)[np.argmax(accuracies)]
print("Best K:", best_k)
print("Best Accuracy:", max(accuracies))

plt.plot(list(k_values), accuracies, marker="o")
plt.xlabel("K Value")
plt.ylabel("Testing Accuracy")
plt.title("K vs Testing Accuracy")
plt.grid()
plt.show()

small = KNeighborsClassifier(n_neighbors=1)
large = KNeighborsClassifier(n_neighbors=11)
small.fit(X_train_scaled, y_train)
large.fit(X_train_scaled, y_train)

small_pred = small.predict(X_test_scaled)
large_pred = large.predict(X_test_scaled)

print("Small K vs Large K:\n", pd.DataFrame({
    "Actual": y_test.values,
    "K=1": small_pred,
    "K=11": large_pred
}))
print("K=1 Accuracy:", accuracy_score(y_test, small_pred))
print("K=11 Accuracy:", accuracy_score(y_test, large_pred))
print("Best K based on tested accuracy:", best_k)

# 6. New Smartphone Predictions
new_phones = pd.DataFrame({
    "RAM_GB": [4, 8, 12],
    "Storage_GB": [64, 128, 256],
    "Battery_mAh": [4500, 5000, 5000],
    "Camera_MP": [48, 64, 108]
})

new_phones_scaled = scaler.transform(new_phones)
knn = KNeighborsClassifier(n_neighbors=K)
knn.fit(X_train_scaled, y_train)
predictions = knn.predict(new_phones_scaled)

for i in range(len(new_phones)):
    distances = np.sqrt(((X_train_scaled - new_phones_scaled[i])**2).sum(axis=1))
    neighbors = pd.DataFrame({
        "Phone_ID": df.loc[X_train.index, "Phone_ID"].values,
        "Category": y_train.values,
        "Distance": distances
    }).sort_values("Distance").head(K)

    print("\nNew Smartphone", i+1)
    print(new_phones.iloc[i])
    print("Nearest Neighbors:\n", neighbors)
    print("Prediction:", predictions[i])

result = new_phones.copy()
result["Predicted Category"] = predictions
print("Final Predictions:\n", result)

print("Small K: Sensitive to individual records and noise.")
print("Large K: Considers more neighboring records.")
print("Smaller distance means greater similarity.")
print("Majority voting determines the predicted category.")
print("K used:", K)

#5.GAUSSIAN MIXTURE MODEL (GMM)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.patches import Ellipse

# 1. Load and Understand Dataset
df = pd.read_excel("GMM_Dataset.xlsx")
features = ["Feature_1", "Feature_2"]
X = df[features].values

print(df.head(10))
print("Shape:", df.shape)
print("Features:", features)
print(df[features].describe())

plt.scatter(X[:, 0], X[:, 1])
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("Dataset Before Clustering")
plt.show()

# 2. GMM Clustering with 3 Components
gmm = GaussianMixture(n_components=3, covariance_type="full",
                      random_state=42, n_init=5)
gmm.fit(X)
clusters = gmm.predict(X)
df["Cluster"] = clusters

print("Cluster Assignments:\n", df[["Record_ID"] + features + ["Cluster"]])

plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap="viridis")
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("GMM Clustering")
plt.colorbar(label="Cluster")
plt.show()

print("Means:\n", pd.DataFrame(gmm.means_, columns=features))
for i, cov in enumerate(gmm.covariances_):
    print("Covariance Matrix", i+1, "\n", pd.DataFrame(cov, index=features, columns=features))

print("Mixture Weights:", gmm.weights_)
print("Sum of Weights:", gmm.weights_.sum())

# 3. Soft Clustering and Gaussian Distributions
prob = gmm.predict_proba(X)
prob_cols = [f"Component {i+1} Probability" for i in range(3)]
prob_df = pd.DataFrame(prob, columns=prob_cols)

print("Membership Probabilities:\n",
      pd.concat([df[["Record_ID"] + features], prob_df], axis=1).head(10))

for i in range(3):
    plt.plot(range(1, min(31, len(df)+1)), prob[:30, i],
             marker="o", label=f"Component {i+1}")
plt.xlabel("Observation Number")
plt.ylabel("Probability")
plt.title("Membership Probabilities")
plt.ylim(0, 1.05)
plt.legend()
plt.grid()
plt.show()

df["Maximum Probability"] = prob.max(axis=1)
uncertain = df[df["Maximum Probability"] < 0.60]
print("Uncertain Observations:\n",
      uncertain[["Record_ID"] + features + ["Cluster", "Maximum Probability"]])

xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min()-2, X[:, 0].max()+2, 200),
    np.linspace(X[:, 1].min()-2, X[:, 1].max()+2, 200)
)
grid = np.column_stack([xx.ravel(), yy.ravel()])
density = np.exp(gmm.score_samples(grid)).reshape(xx.shape)

plt.contourf(xx, yy, density, levels=15, cmap="Blues")
plt.contour(xx, yy, density, levels=10, colors="black")
plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap="viridis")
plt.title("Gaussian Probability Density")
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["red", "blue", "green"]

for i in range(3):
    eigenvalues, eigenvectors = np.linalg.eigh(gmm.covariances_[i])
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2*np.sqrt(5.991*eigenvalues)

    ellipse = Ellipse(xy=gmm.means_[i], width=width, height=height,
                      angle=angle, fill=False, edgecolor=colors[i])
    ax.add_patch(ellipse)
    ax.scatter(X[clusters == i, 0], X[clusters == i, 1],
               color=colors[i], label=f"Component {i+1}")
    ax.scatter(*gmm.means_[i], marker="X", s=150, color=colors[i])

plt.title("GMM Covariance Ellipses")
plt.legend()
plt.show()

# 4. EM Convergence and Number of Components
iterations = [1, 2, 5, 10, 20, 50, 100]
likelihoods = []

for n in iterations:
    model = GaussianMixture(n_components=3, max_iter=n,
                            random_state=42, n_init=5)
    model.fit(X)
    score = model.score(X)*len(X)
    likelihoods.append(score)
    print("Iterations:", n, "Log Likelihood:", score,
          "Converged:", model.converged_)

plt.plot(iterations, likelihoods, marker="o")
plt.xlabel("Maximum Iterations")
plt.ylabel("Log Likelihood")
plt.title("EM Iterations vs Log Likelihood")
plt.grid()
plt.show()

components = range(1, 9)
aic, bic = [], []

for k in components:
    model = GaussianMixture(n_components=k, random_state=42, n_init=5)
    model.fit(X)
    aic.append(model.aic(X))
    bic.append(model.bic(X))

print("AIC and BIC:\n", pd.DataFrame({
    "Components": list(components), "AIC": aic, "BIC": bic
}))

plt.plot(list(components), aic, marker="o", label="AIC")
plt.plot(list(components), bic, marker="s", label="BIC")
plt.xlabel("Number of Components")
plt.ylabel("Score")
plt.title("AIC and BIC Comparison")
plt.legend()
plt.grid()
plt.show()

best_aic = list(components)[np.argmin(aic)]
best_bic = list(components)[np.argmin(bic)]
print("Best Components by AIC:", best_aic)
print("Best Components by BIC:", best_bic)

selected_k = best_bic

# 5. Compare GMM with K-Means
gmm_selected = GaussianMixture(n_components=selected_k,
                              random_state=42, n_init=5)
gmm_selected.fit(X)
gmm_labels = gmm_selected.predict(X)

kmeans = KMeans(n_clusters=selected_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X[:, 0], X[:, 1], c=gmm_labels, cmap="viridis")
axes[0].scatter(gmm_selected.means_[:, 0], gmm_selected.means_[:, 1],
                marker="X", s=150, color="red")
axes[0].set_title("GMM Clustering")

axes[1].scatter(X[:, 0], X[:, 1], c=kmeans_labels, cmap="viridis")
axes[1].scatter(kmeans.cluster_centers_[:, 0],
                kmeans.cluster_centers_[:, 1],
                marker="X", s=150, color="red")
axes[1].set_title("K-Means Clustering")
plt.show()

def get_silhouette(labels):
    if 2 <= len(np.unique(labels)) < len(X):
        return silhouette_score(X, labels)
    return np.nan

gmm_score = get_silhouette(gmm_labels)
kmeans_score = get_silhouette(kmeans_labels)

print("GMM Silhouette:", gmm_score)
print("K-Means Silhouette:", kmeans_score)

print(pd.DataFrame({
    "Method": ["GMM", "K-Means"],
    "Clusters": [len(np.unique(gmm_labels)), len(np.unique(kmeans_labels))],
    "Silhouette": [gmm_score, kmeans_score]
}))

print("GMM gives membership probabilities.")
print("K-Means assigns each observation to one cluster.")
print("Higher silhouette score generally means better-separated clusters.")

# 6. New Observations and Model Understanding
new_data = pd.DataFrame({
    features[0]: [X[:, 0].min()+0.25*np.ptp(X[:, 0]),
                  X[:, 0].min()+0.50*np.ptp(X[:, 0]),
                  X[:, 0].min()+0.75*np.ptp(X[:, 0])],
    features[1]: [X[:, 1].min()+0.25*np.ptp(X[:, 1]),
                  X[:, 1].min()+0.50*np.ptp(X[:, 1]),
                  X[:, 1].min()+0.75*np.ptp(X[:, 1])]
})

print("New Observations:\n", new_data)

new_values = new_data.values
pred = gmm_selected.predict(new_values)
prob = gmm_selected.predict_proba(new_values)

results = new_data.copy()
results["Predicted Component"] = pred
results["Maximum Probability"] = prob.max(axis=1)

for i in range(selected_k):
    results[f"Component {i} Probability"] = prob[:, i]

print("New Predictions:\n", results)

for i in range(len(new_data)):
    print("Observation", i+1, "Component:", pred[i],
          "Confidence:", prob[i].max())

# Compare covariance types
cov_types = ["full", "tied", "diag", "spherical"]
cov_results = []

for cov in cov_types:
    model = GaussianMixture(n_components=selected_k,
                            covariance_type=cov,
                            random_state=42, n_init=5)
    model.fit(X)
    p = model.predict(new_values)
    probs = model.predict_proba(new_values)

    cov_results.append({
        "Covariance Type": cov,
        "Log Likelihood": model.score(X),
        "AIC": model.aic(X),
        "BIC": model.bic(X),
        "Observation 1 Component": p[0],
        "Observation 1 Max Probability": probs[0].max()
    })

print("Covariance Comparison:\n", pd.DataFrame(cov_results))

print("Full: Each component has its own covariance matrix.")
print("Tied: All components share one covariance matrix.")
print("Diagonal: Each component has its own diagonal covariance.")
print("Spherical: Each component has one variance value.")

print("GMM Assignment Completed")

#6.Principal Component Analysis(PCA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# LOAD DATASET
df = pd.read_excel("PCA_Dataset.xlsx")
features = [f"Feature_{i}" for i in range(1, 7)]
target = "Category"
X, y = df[features], df[target]

# TASK 1: DATASET INFORMATION
print("TASK 1: DATASET INFORMATION")
print(df.head(10))
print("Shape:", df.shape)
print("Features:", features)
print("Target:", target)
print(y.value_counts())
y.value_counts().plot(kind="bar")
plt.title("Category Distribution")
plt.show()
sns.pairplot(df[features + [target]], hue=target, corner=True)
plt.show()

# TASK 2: STANDARDIZATION
print("\nTASK 2: STANDARDIZATION")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
scaled_df = pd.DataFrame(X_scaled, columns=features)
print("Means:\n", scaled_df.mean().round(4))
print("Standard deviations:\n", scaled_df.std(ddof=0).round(4))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=X, ax=ax[0])
ax[0].set_title("Before Standardization")
sns.boxplot(data=scaled_df, ax=ax[1])
ax[1].set_title("After Standardization")
plt.show()

# TASK 3: COVARIANCE MATRIX
print("\nTASK 3: COVARIANCE MATRIX")
cov_matrix = np.cov(X_scaled, rowvar=False)
cov_df = pd.DataFrame(cov_matrix, index=features, columns=features)
print(cov_df.round(4))
sns.heatmap(cov_df, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Covariance Matrix")
plt.show()

# TASK 4: EIGENVALUES AND EIGENVECTORS
print("\nTASK 4: EIGENVALUES AND EIGENVECTORS")
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

explained = eigenvalues / eigenvalues.sum()
cumulative = np.cumsum(explained)

variance_table = pd.DataFrame({
    "Component": [f"PC{i}" for i in range(1, 7)],
    "Eigenvalue": eigenvalues,
    "Explained Variance": explained,
    "Cumulative Variance": cumulative
})
print(variance_table.round(4))

eigenvector_df = pd.DataFrame(
    eigenvectors, index=features,
    columns=[f"PC{i}" for i in range(1, 7)]
)
print("Eigenvectors:\n", eigenvector_df.round(4))

components_95 = np.argmax(cumulative >= 0.95) + 1
print("Components for 95% variance:", components_95)
print("Variance retained:", round(cumulative[components_95-1]*100, 2), "%")

# TASK 5: PCA USING SCIKIT-LEARN
print("\nTASK 5: SCIKIT-LEARN PCA")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
print(pca_df.head(10).round(4))
print("Sklearn variance:", pca.explained_variance_ratio_.round(4))
print("Manual variance:", explained[:2].round(4))

comparison = pd.DataFrame({
    "Component": ["PC1", "PC2"],
    "Manual": explained[:2],
    "Sklearn": pca.explained_variance_ratio_,
    "Difference": np.abs(explained[:2] - pca.explained_variance_ratio_)
})
print(comparison.round(6))
print("Two-component variance retained:",
      round(pca.explained_variance_ratio_.sum()*100, 2), "%")

# TASK 6: PCA VISUALIZATION
print("\nTASK 6: PCA VISUALIZATION")
plot_df = pca_df.copy()
plot_df["Category"] = y.values
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Category")
plt.title("PCA-Transformed Data")
plt.show()

# TASK 7: PCA LOADINGS
print("\nTASK 7: PCA LOADINGS")
loadings = pd.DataFrame(
    pca.components_.T, index=features, columns=["PC1", "PC2"]
)
print(loadings.round(4))
sns.heatmap(loadings, annot=True, cmap="coolwarm", center=0)
plt.title("PCA Loadings")
plt.show()

print("PC1 contributions:\n", loadings["PC1"].abs().sort_values(ascending=False))
print("PC2 contributions:\n", loadings["PC2"].abs().sort_values(ascending=False))

for f in features:
    print(f, "PC1:", round(loadings.loc[f, "PC1"], 3),
          "PC2:", round(loadings.loc[f, "PC2"], 3))

# PCA BIPLOT
plt.figure(figsize=(9, 7))
for category in y.unique():
    mask = y.values == category
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                label=str(category), alpha=0.6)

arrow_scale = 0.35 * min(np.ptp(X_pca[:, 0]), np.ptp(X_pca[:, 1]))
for i, f in enumerate(features):
    dx = loadings.iloc[i, 0] * arrow_scale
    dy = loadings.iloc[i, 1] * arrow_scale
    plt.arrow(0, 0, dx, dy, color="black", head_width=0.08,
              length_includes_head=True)
    plt.text(dx*1.08, dy*1.08, f)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Biplot")
plt.legend()
plt.show()

# TASK 8: DATA RECONSTRUCTION
print("\nTASK 8: DATA RECONSTRUCTION")
reconstructed_scaled = pca.inverse_transform(X_pca)
reconstructed = scaler.inverse_transform(reconstructed_scaled)
reconstructed_df = pd.DataFrame(reconstructed, columns=features)

print("Original first row:\n", X.iloc[[0]].round(3))
print("Reconstructed first row:\n", reconstructed_df.iloc[[0]].round(3))

mse_two = np.mean((X.values - reconstructed)**2)
print("Reconstruction MSE:", round(mse_two, 6))

# TASK 9: RECONSTRUCTION ERROR
print("\nTASK 9: RECONSTRUCTION ERROR")
mse_standardized, mse_original = [], []

for n in range(1, 7):
    p = PCA(n_components=n)
    transformed = p.fit_transform(X_scaled)
    reconstructed_s = p.inverse_transform(transformed)
    mse_standardized.append(np.mean((X_scaled-reconstructed_s)**2))
    reconstructed_o = scaler.inverse_transform(reconstructed_s)
    mse_original.append(np.mean((X.values-reconstructed_o)**2))

error_table = pd.DataFrame({
    "Components": range(1, 7),
    "Standardized MSE": mse_standardized,
    "Original MSE": mse_original
})
print(error_table.round(8))

plt.plot(range(1, 7), mse_standardized, marker="o")
plt.xlabel("Number of Components")
plt.ylabel("Reconstruction MSE")
plt.title("Components vs Reconstruction Error")
plt.xticks(range(1, 7))
plt.grid()
plt.show()

print("MSE with all components:", mse_standardized[-1])

# TASK 10: KNN BEFORE AND AFTER PCA
print("\nTASK 10: KNN CLASSIFICATION")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

knn_original = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
knn_original.fit(X_train, y_train)
pred_original = knn_original.predict(X_test)
accuracy_original = accuracy_score(y_test, pred_original)

knn_pca = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=2)),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
knn_pca.fit(X_train, y_train)
pred_pca = knn_pca.predict(X_test)
accuracy_pca = accuracy_score(y_test, pred_pca)

print("KNN accuracy with original features:",
      round(accuracy_original*100, 2), "%")
print("KNN accuracy with PCA:",
      round(accuracy_pca*100, 2), "%")

accuracy_table = pd.DataFrame({
    "Feature Set": ["Original Features", "PCA Components"],
    "Accuracy": [accuracy_original, accuracy_pca]
})
print(accuracy_table)

plt.bar(accuracy_table["Feature Set"], accuracy_table["Accuracy"])
plt.ylabel("Accuracy")
plt.title("KNN Accuracy Before and After PCA")
plt.ylim(0, 1.05)
plt.show()

if accuracy_pca > accuracy_original:
    print("PCA improved accuracy.")
elif accuracy_pca < accuracy_original:
    print("PCA reduced accuracy.")
else:
    print("Both models have equal accuracy.")

# TASK 11: FINAL SUMMARY
print("\nTASK 11: FINAL SUMMARY")
print("Original features:", X.shape[1])
print("Reduced features: 2")
print("Variance retained:", round(pca.explained_variance_ratio_.sum()*100, 2), "%")
print("Reconstruction MSE:", round(mse_two, 6))
print("Original KNN accuracy:", round(accuracy_original*100, 2), "%")
print("PCA KNN accuracy:", round(accuracy_pca*100, 2), "%")

print("\nCONCLUSION:")
print("PCA reduced six features to two principal components. "
      "Explained variance shows the information retained, reconstruction "
      "MSE measures information loss, and KNN accuracy shows the effect "
      "of PCA on classification.")

#7.LINEAR DISCRIMINANT ANALYSIS (LDA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# LOAD DATASET
df = pd.read_csv("LDA_Dataset.csv")
target = "Class"
features = df.select_dtypes(include=np.number).columns.tolist()
if target in features:
    features.remove(target)
features = features[:6]

df = df.dropna(subset=features + [target])
X, y = df[features], df[target]

# TASK 1: DATASET INFORMATION
print("TASK 1: DATASET INFORMATION")
print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.describe(include="all"))
print("Missing values:\n", df.isnull().sum())
print("Features:", features)
print("Class distribution:\n", y.value_counts())

y.value_counts().plot(kind="bar")
plt.title("Class Distribution")
plt.show()

for label in y.unique():
    d = df[y == label]
    plt.scatter(d[features[0]], d[features[1]], label=str(label))
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("Dataset Before LDA")
plt.legend()
plt.show()

# TASK 2: PREPARE DATA AND APPLY LDA
print("\nTASK 2: APPLY LDA")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

n_components = min(len(features), y.nunique()-1)
lda = LinearDiscriminantAnalysis(n_components=n_components)

X_train_lda = lda.fit_transform(X_train_scaled, y_train)
X_test_lda = lda.transform(X_test_scaled)

print("Original training shape:", X_train_scaled.shape)
print("LDA training shape:", X_train_lda.shape)
print("Original testing shape:", X_test_scaled.shape)
print("LDA testing shape:", X_test_lda.shape)
print("Maximum LDA components:", n_components)

# TASK 3: VISUALIZE LDA COMPONENTS
print("\nTASK 3: LDA VISUALIZATION")
for label in np.unique(y_train):
    mask = y_train.to_numpy() == label
    plt.scatter(X_train_lda[mask, 0],
                X_train_lda[mask, 1] if n_components >= 2 else np.zeros(sum(mask)),
                label=str(label))
plt.xlabel("LD1")
plt.ylabel("LD2" if n_components >= 2 else "Zero axis")
plt.title("LDA Projection")
plt.legend()
plt.show()

print("Explained discriminant variance:", lda.explained_variance_ratio_)
print("Total:", lda.explained_variance_ratio_.sum())

# FUNCTION TO EVALUATE MODELS
def evaluate(name, actual, predicted):
    print("\n", name)
    print("Accuracy:", accuracy_score(actual, predicted))
    print("Precision:", precision_score(actual, predicted, average="macro", zero_division=0))
    print("Recall:", recall_score(actual, predicted, average="macro", zero_division=0))
    print("F1-score:", f1_score(actual, predicted, average="macro", zero_division=0))
    print(classification_report(actual, predicted, zero_division=0))

    return [
        name,
        accuracy_score(actual, predicted),
        precision_score(actual, predicted, average="macro", zero_division=0),
        recall_score(actual, predicted, average="macro", zero_division=0),
        f1_score(actual, predicted, average="macro", zero_division=0)
    ]

# TASK 4: CLASSIFICATION BEFORE AND AFTER LDA
print("\nTASK 4: CLASSIFICATION")

lr1 = LogisticRegression(max_iter=2000)
lr1.fit(X_train_scaled, y_train)
pred1 = lr1.predict(X_test_scaled)

lr2 = LogisticRegression(max_iter=2000)
lr2.fit(X_train_lda, y_train)
pred2 = lr2.predict(X_test_lda)

m1 = evaluate("Original Features", y_test, pred1)
m2 = evaluate("LDA Components", y_test, pred2)

print(pd.DataFrame([m1, m2], columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1-score"
]).round(4))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.heatmap(confusion_matrix(y_test, pred1), annot=True, fmt="d", ax=ax[0])
ax[0].set_title("Original Features")
sns.heatmap(confusion_matrix(y_test, pred2), annot=True, fmt="d", ax=ax[1])
ax[1].set_title("LDA Components")
plt.show()

# TASK 5: NUMBER OF LDA COMPONENTS
print("\nTASK 5: COMPONENT COMPARISON")
results = []

for n in range(1, min(2, n_components)+1):
    model = LinearDiscriminantAnalysis(n_components=n)
    train = model.fit_transform(X_train_scaled, y_train)
    test = model.transform(X_test_scaled)

    classifier = LogisticRegression(max_iter=2000)
    classifier.fit(train, y_train)
    pred = classifier.predict(test)

    results.append([
        n,
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, average="macro", zero_division=0),
        recall_score(y_test, pred, average="macro", zero_division=0),
        f1_score(y_test, pred, average="macro", zero_division=0)
    ])

component_table = pd.DataFrame(results, columns=[
    "Components", "Accuracy", "Precision", "Recall", "F1-score"
])
print(component_table.round(4))

plt.plot(component_table["Components"], component_table["Accuracy"], marker="o", label="Accuracy")
plt.plot(component_table["Components"], component_table["F1-score"], marker="s", label="F1-score")
plt.xlabel("Number of Components")
plt.ylabel("Score")
plt.title("LDA Components vs Performance")
plt.xticks(component_table["Components"])
plt.legend()
plt.grid()
plt.show()

# TASK 6: COMPARE LDA WITH PCA
print("\nTASK 6: LDA VS PCA")
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

print("PCA shape:", X_train_pca.shape)
print("PCA variance:", pca.explained_variance_ratio_)
print("Total PCA variance:", pca.explained_variance_ratio_.sum())

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for label in np.unique(y_train):
    mask = y_train.to_numpy() == label
    ax[0].scatter(X_train_lda[mask, 0],
                  X_train_lda[mask, 1] if n_components >= 2 else np.zeros(sum(mask)),
                  label=str(label))
    ax[1].scatter(X_train_pca[mask, 0], X_train_pca[mask, 1],
                  label=str(label))

ax[0].set_title("LDA Projection")
ax[0].set_xlabel("LD1")
ax[0].set_ylabel("LD2")
ax[1].set_title("PCA Projection")
ax[1].set_xlabel("PC1")
ax[1].set_ylabel("PC2")
ax[0].legend()
ax[1].legend()
plt.show()

print("PCA uses overall variance without class labels.")
print("LDA uses class labels to find directions that separate classes.")

# TASK 7: MATHEMATICAL UNDERSTANDING
print("\nTASK 7: MATHEMATICAL UNDERSTANDING")
print("Within-class scatter (SW): Variation within each class.")
print("Between-class scatter (SB): Separation between class means.")
print("LDA objective: J(w) = (w.T SB w) / (w.T SW w)")
print("Eigenvalue equation: SB w = lambda SW w")

SW = np.zeros((len(features), len(features)))
SB = np.zeros((len(features), len(features)))
overall_mean = X_train_scaled.mean(axis=0)

for label in np.unique(y_train):
    samples = X_train_scaled[y_train.to_numpy() == label]
    mean = samples.mean(axis=0)
    centered = samples - mean
    SW += centered.T @ centered
    difference = (mean - overall_mean).reshape(-1, 1)
    SB += len(samples) * (difference @ difference.T)

print("\nWithin-class scatter matrix (SW):")
print(pd.DataFrame(SW, index=features, columns=features).round(4))

print("\nBetween-class scatter matrix (SB):")
print(pd.DataFrame(SB, index=features, columns=features).round(4))

print("\nLDA uses class labels to find directions that maximize class separation.")
print("\nAll LDA tasks completed!")

#8.CANONICAL CORRELATION ANALYSIS (CCA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA

# LOAD DATASET
df = pd.read_csv("CCA_Dataset.csv")
X_columns = ["X1", "X2", "X3", "X4"]
Y_columns = ["Y1", "Y2", "Y3"]
cols = X_columns + Y_columns

df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=cols)
X, Y = df[X_columns], df[Y_columns]

# TASK 1: DATASET INFORMATION
print("TASK 1: DATASET INFORMATION")
print(df.head(10))
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df[cols].describe())
print("Missing values:\n", df[cols].isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap")
plt.show()

# TASK 2: CROSS-SET RELATIONSHIPS
print("\nTASK 2: CROSS-SET CORRELATIONS")
cross_corr = df[X_columns + Y_columns].corr().loc[X_columns, Y_columns]
print(cross_corr.round(4))

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (x, y) in zip(ax, [("X1", "Y1"), ("X2", "Y2"), ("X3", "Y3")]):
    a.scatter(df[x], df[y], alpha=0.6)
    a.set_xlabel(x)
    a.set_ylabel(y)
    a.set_title(x + " vs " + y)
plt.tight_layout()
plt.show()

# TASK 3: APPLY CCA
print("\nTASK 3: APPLY CCA")
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.30, random_state=42
)

sx, sy = StandardScaler(), StandardScaler()
X_train_s = sx.fit_transform(X_train)
X_test_s = sx.transform(X_test)
Y_train_s = sy.fit_transform(Y_train)
Y_test_s = sy.transform(Y_test)

n = min(len(X_columns), len(Y_columns))
cca = CCA(n_components=n, max_iter=2000, tol=1e-6)

X_train_c, Y_train_c = cca.fit_transform(X_train_s, Y_train_s)
X_test_c, Y_test_c = cca.transform(X_test_s, Y_test_s)

print("X training shape:", X_train_s.shape)
print("Y training shape:", Y_train_s.shape)
print("Transformed X shape:", X_train_c.shape)
print("Transformed Y shape:", Y_train_c.shape)
print("Maximum components:", n)

train_corr = np.abs([
    np.corrcoef(X_train_c[:, i], Y_train_c[:, i])[0, 1]
    for i in range(n)
])
test_corr = np.abs([
    np.corrcoef(X_test_c[:, i], Y_test_c[:, i])[0, 1]
    for i in range(n)
])

print("Training correlations:", train_corr.round(4))
print("Testing correlations:", test_corr.round(4))

# TASK 4: CANONICAL VARIATE VISUALIZATION
print("\nTASK 4: CANONICAL VARIATES")
for i in range(min(2, n)):
    plt.scatter(X_train_c[:, i], Y_train_c[:, i], alpha=0.7)
    plt.xlabel("Canonical Variate X")
    plt.ylabel("Canonical Variate Y")
    plt.title(f"Component {i+1} (r={train_corr[i]:.3f})")
    plt.show()

correlation_table = pd.DataFrame({
    "Component": range(1, n+1),
    "Training Correlation": train_corr,
    "Testing Correlation": test_corr
})
print(correlation_table.round(4))
print("Original cross-set correlations:\n", cross_corr.round(4))

# TASK 5: CANONICAL WEIGHTS AND LOADINGS
print("\nTASK 5: CANONICAL WEIGHTS AND LOADINGS")

x_weights = pd.DataFrame(
    cca.x_weights_, index=X_columns,
    columns=[f"Component {i+1}" for i in range(n)]
)
y_weights = pd.DataFrame(
    cca.y_weights_, index=Y_columns,
    columns=[f"Component {i+1}" for i in range(n)]
)

print("X Weights:\n", x_weights.round(4))
print("Y Weights:\n", y_weights.round(4))

x_loadings = np.array([
    [np.corrcoef(X_train_s[:, j], X_train_c[:, i])[0, 1]
     for i in range(n)] for j in range(len(X_columns))
])
y_loadings = np.array([
    [np.corrcoef(Y_train_s[:, j], Y_train_c[:, i])[0, 1]
     for i in range(n)] for j in range(len(Y_columns))
])

x_loadings = pd.DataFrame(
    x_loadings, index=X_columns,
    columns=[f"Component {i+1}" for i in range(n)]
)
y_loadings = pd.DataFrame(
    y_loadings, index=Y_columns,
    columns=[f"Component {i+1}" for i in range(n)]
)

print("X Loadings:\n", x_loadings.round(4))
print("Y Loadings:\n", y_loadings.round(4))

print("Strongest X variables:\n",
      x_loadings["Component 1"].abs().sort_values(ascending=False))
print("Strongest Y variables:\n",
      y_loadings["Component 1"].abs().sort_values(ascending=False))

# TASK 6: EVALUATION
print("\nTASK 6: EVALUATION")
evaluation = pd.DataFrame({
    "Component": range(1, n+1),
    "Training Correlation": train_corr,
    "Testing Correlation": test_corr,
    "Difference": np.abs(train_corr-test_corr)
})
print(evaluation.round(4))

print("\nCCA finds relationships between two sets of variables.")
print("Higher canonical correlation indicates a stronger relationship.")
print("Training and testing correlations show how well the relationship generalizes.")
print("\nAll CCA tasks completed!")

#9.FEEDFORWARD NEURAL NETWORK (FNN)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# TASK 1: LOAD AND EXPLORE DATASET

df = pd.read_csv("FNN_Dataset.csv")

features = ["Feature_1", "Feature_2", "Feature_3",
            "Feature_4", "Feature_5", "Feature_6"]
target = "Category"

print("First 10 records:\n", df.head(10))
print("\nDataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nStatistical summary:\n", df[features].describe())
print("\nClass distribution:\n", df[target].value_counts())
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

df = df.dropna().drop_duplicates().reset_index(drop=True)

print("\nDataset after cleaning:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicates:", df.duplicated().sum())
print("\nNumber of features:", len(features))
print("Number of classes:", df[target].nunique())

sns.pairplot(df, vars=features, hue=target, diag_kind="hist")
plt.show()

# TASK 2: DATA SEPARATION AND PREPROCESSING

X = df[features].astype(float)
encoder = LabelEncoder()
y = encoder.fit_transform(df[target])

print("\nClass mapping:")
for i, name in enumerate(encoder.classes_):
    print(name, "=", i)

if len(encoder.classes_) != 3:
    raise ValueError("Dataset must contain exactly 3 classes.")

X_train_pool, X_test, y_train_pool, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_pool, y_train_pool, test_size=0.20,
    random_state=42, stratify=y_train_pool
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# TASK 3: BUILD FNN MODEL

model = Sequential([
    Input(shape=(6,)),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(3, activation="softmax")
])

model.summary()

print("\nInput: 6 features")
print("Hidden layers: 16 and 8 neurons (ReLU)")
print("Output: 3 neurons (Softmax)")
print("Weights: Values learned during training.")
print("Biases: Values used to adjust neuron outputs.")
print("ReLU: Learns nonlinear patterns.")
print("Softmax: Produces class probabilities.")

# TASK 4: COMPILE MODEL

learning_rate = 0.001
batch_size = 32
epochs = 50

model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nOptimizer: Adam")
print("Learning rate:", learning_rate)
print("Loss: Sparse categorical crossentropy")
print("Batch size:", batch_size)
print("Epochs:", epochs)

# TASK 5: TRAIN MODEL AND PLOT LEARNING CURVES

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size,
    verbose=1
)

history_df = pd.DataFrame(history.history)
history_df.index += 1
history_df.index.name = "Epoch"
print("\nTraining history:\n", history_df)

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid()
plt.show()

train_loss = history.history["loss"][-1]
val_loss = history.history["val_loss"][-1]
train_acc = history.history["accuracy"][-1]
val_acc = history.history["val_accuracy"][-1]

print("\nLearning Curve Interpretation:")
print("Training loss:", round(train_loss, 4))
print("Validation loss:", round(val_loss, 4))
print("Training accuracy:", round(train_acc, 4))
print("Validation accuracy:", round(val_acc, 4))

if train_loss < val_loss and train_acc - val_acc > 0.10:
    print("Possible overfitting.")
elif train_loss > 0.5 and train_acc < 0.70:
    print("Model may not have learned sufficiently.")
else:
    print("Compare both curves to assess generalisation.")

# TASK 6: TEST MODEL EVALUATION

probabilities = model.predict(X_test, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

def evaluate(y_true, y_prediction):
    return [
        accuracy_score(y_true, y_prediction),
        precision_score(y_true, y_prediction, average="macro", zero_division=0),
        recall_score(y_true, y_prediction, average="macro", zero_division=0),
        f1_score(y_true, y_prediction, average="macro", zero_division=0)
    ]

test_scores = evaluate(y_test, y_pred)
print("\nTASK 6: TEST PERFORMANCE")
print("Accuracy:", round(test_scores[0], 4))
print("Macro Precision:", round(test_scores[1], 4))
print("Macro Recall:", round(test_scores[2], 4))
print("Macro F1:", round(test_scores[3], 4))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    labels=np.arange(3),
    target_names=encoder.classes_,
    zero_division=0
))

cm = confusion_matrix(y_test, y_pred, labels=np.arange(3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder.classes_,
            yticklabels=encoder.classes_)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")
plt.show()

confused = cm.copy()
np.fill_diagonal(confused, 0)

if confused.max() > 0:
    a, p = np.unravel_index(np.argmax(confused), confused.shape)
    print("Most confused pair:", encoder.classes_[a],
          "predicted as", encoder.classes_[p],
          "in", confused[a, p], "cases.")
else:
    print("No class confusion found.")

# TASK 7: COMPARE TWO FNN ARCHITECTURES

def build_fnn(hidden_layers):
    m = Sequential()
    m.add(Input(shape=(6,)))

    for neurons in hidden_layers:
        m.add(Dense(neurons, activation="relu"))

    m.add(Dense(3, activation="softmax"))
    m.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return m

architectures = {
    "One hidden layer (16)": [16],
    "Two hidden layers (16, 8)": [16, 8]
}

results = []
trained_models = {}

for name, layers in architectures.items():
    print("\nTraining:", name)
    m = build_fnn(layers)

    m.fit(X_train, y_train,
          validation_data=(X_val, y_val),
          epochs=50, batch_size=32, verbose=0)

    pred = np.argmax(m.predict(X_val, verbose=0), axis=1)
    scores = evaluate(y_val, pred)

    results.append({
        "Architecture": name,
        "Validation Accuracy": scores[0],
        "Validation Precision": scores[1],
        "Validation Recall": scores[2],
        "Validation F1": scores[3]
    })
    trained_models[name] = m

comparison = pd.DataFrame(results)
print("\nArchitecture Comparison:\n", comparison.round(4))

best_index = comparison["Validation F1"].idxmax()
best_name = comparison.loc[best_index, "Architecture"]
best_model = trained_models[best_name]

print("\nBest Architecture:", best_name)

# Evaluate the selected architecture on test data
best_pred = np.argmax(best_model.predict(X_test, verbose=0), axis=1)
best_scores = evaluate(y_test, best_pred)

print("\nSelected Architecture Test Results:")
print("Accuracy:", round(best_scores[0], 4))
print("Precision:", round(best_scores[1], 4))
print("Recall:", round(best_scores[2], 4))
print("F1-score:", round(best_scores[3], 4))

# TASK 8: PREDICTIONS AND CLASS PROBABILITIES

prediction_table = pd.DataFrame({
    "Actual Class": encoder.inverse_transform(y_test),
    "Predicted Class": encoder.inverse_transform(y_pred)
})

for i, name in enumerate(encoder.classes_):
    prediction_table["Probability " + str(name)] = probabilities[:, i].round(4)

prediction_table["Correct"] = (
    prediction_table["Actual Class"] ==
    prediction_table["Predicted Class"]
)

print("\nFirst 10 Predictions:\n", prediction_table.head(10))
print("\nIncorrect Predictions:\n",
      prediction_table[prediction_table["Correct"] == False].head(10))

plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="viridis")
plt.xlabel("Feature_1")
plt.ylabel("Feature_2")
plt.title("Test Samples Using Two Features")
plt.colorbar()
plt.grid()
plt.show()

print("\nThe FNN uses six features, so its decision boundary")
print("exists in six-dimensional space.")
print("This 2D plot shows only two features.")
print("ReLU allows the network to learn nonlinear patterns.")

# TASK 9: FINAL REPORT

print("\n" + "=" * 45)
print("FINAL FNN PROJECT REPORT")
print("=" * 45)

print("Dataset rows:", len(df))
print("Number of features:", len(features))
print("Features:", features)
print("Target:", target)
print("Classes:", list(encoder.classes_))

print("\nMain FNN Architecture:")
print("Input: 6 features")
print("Hidden layers: 16 and 8 neurons (ReLU)")
print("Output: 3 neurons (Softmax)")

print("\nMain Model Test Results:")
print("Accuracy:", round(test_scores[0], 4))
print("Precision:", round(test_scores[1], 4))
print("Recall:", round(test_scores[2], 4))
print("F1-score:", round(test_scores[3], 4))

print("\nBest Architecture:", best_name)
print("Selected model test accuracy:", round(best_scores[0], 4))
print("Selected model test F1:", round(best_scores[3], 4))

print("\nLearning Curve Observations:")
print("Training loss:", round(train_loss, 4))
print("Validation loss:", round(val_loss, 4))
print("Training accuracy:", round(train_acc, 4))
print("Validation accuracy:", round(val_acc, 4))
print("Use the graphs to assess convergence and overfitting.")

print("\nConfusion Matrix Observations:")
print("Rows represent actual classes.")
print("Columns represent predicted classes.")
print("Large off-diagonal values indicate class confusion.")

print("\nConclusion:")
print("The FNN was trained and evaluated using six features")
print("and three output classes.")
print("Two architectures were compared using validation F1.")
print("The best architecture was evaluated on test data.")

#10.CONVOLUTIONAL NEURAL NETWORK (CNN)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

np.random.seed(42)
tf.random.set_seed(42)

# TASK 1: LOAD AND EXPLORE DATASET

df = pd.read_csv("CNN_Dataset.csv")

pixels = [f"pixel_{i:02d}" for i in range(64)]

print("First 10 records:\n", df.head(10))
print("\nDataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nNumber of images:", len(df))
print("Number of pixel features:", len(pixels))
print("Number of classes:", df["label"].nunique())
print("\nClass distribution:\n", df["label"].value_counts().sort_index())
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values.")

if set(df["label"].unique()) != set(range(10)):
    raise ValueError("Labels must contain digits 0 to 9.")

X = df[pixels].to_numpy(dtype=np.float32)
y = df["label"].to_numpy(dtype=np.int64)

print("\nOriginal image size: 8 x 8")
print("Original pixel range:", X.min(), "to", X.max())

plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X[i].reshape(8, 8), cmap="gray")
    plt.title("Digit: " + str(y[i]))
    plt.axis("off")
plt.suptitle("Sample Images Before Preprocessing")
plt.tight_layout()
plt.show()

# TASK 2: IMAGE PREPROCESSING

X = X.reshape(-1, 8, 8, 1) / 16.0
X = tf.image.resize(X, (32, 32), method="bilinear").numpy()

print("\nPreprocessed image shape:", X.shape)
print("Image size: 32 x 32")
print("Channels: 1 (grayscale)")
print("Normalized range:", X.min(), "to", X.max())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))
print("\nTraining class distribution:\n",
      pd.Series(y_train).value_counts().sort_index())
print("\nTesting class distribution:\n",
      pd.Series(y_test).value_counts().sort_index())

plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].squeeze(), cmap="gray", vmin=0, vmax=1)
    plt.title("Digit: " + str(y_train[i]))
    plt.axis("off")
plt.suptitle("Images After Preprocessing")
plt.tight_layout()
plt.show()

# TASK 3: DESIGN CNN ARCHITECTURE

model = Sequential([
    Input(shape=(32, 32, 1)),
    Conv2D(16, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

print("\nCNN Model Summary:")
model.summary()

print("\nConvolution: Extracts image features.")
print("ReLU: Learns nonlinear patterns.")
print("Max pooling: Reduces feature-map size.")
print("Flatten: Converts feature maps into a vector.")
print("Dense: Performs classification.")
print("Softmax: Produces probabilities for 10 digits.")

# TASK 4: COMPILE AND TRAIN CNN

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nOptimizer: Adam")
print("Learning rate: 0.001")
print("Loss: Sparse categorical crossentropy")
print("Batch size: 64")
print("Epochs: 10")

start = time.time()

history = model.fit(
    X_train, y_train,
    validation_split=0.20,
    epochs=10,
    batch_size=64,
    verbose=1
)

training_time = time.time() - start
print("\nTraining time:", round(training_time, 2), "seconds")

# TASK 5: PLOT TRAINING LOSS AND ACCURACY

history_df = pd.DataFrame(history.history)
history_df.index += 1
history_df.index.name = "Epoch"
print("\nTraining History:\n", history_df.round(4))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.grid()
plt.show()

print("\nFinal training loss:", round(history.history["loss"][-1], 4))
print("Final validation loss:", round(history.history["val_loss"][-1], 4))
print("Final training accuracy:", round(history.history["accuracy"][-1], 4))
print("Final validation accuracy:", round(history.history["val_accuracy"][-1], 4))
print("Compare both curves to identify learning and possible overfitting.")

# TASK 6: EVALUATE CNN

probabilities = model.predict(X_test, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

def evaluate(actual, predicted):
    return [
        accuracy_score(actual, predicted),
        precision_score(actual, predicted, average="macro", zero_division=0),
        recall_score(actual, predicted, average="macro", zero_division=0),
        f1_score(actual, predicted, average="macro", zero_division=0)
    ]

cnn_scores = evaluate(y_test, y_pred)

print("\nTASK 6: CNN TEST PERFORMANCE")
print("Accuracy:", round(cnn_scores[0], 4))
print("Precision:", round(cnn_scores[1], 4))
print("Recall:", round(cnn_scores[2], 4))
print("F1-score:", round(cnn_scores[3], 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, labels=range(10), zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=range(10))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.title("CNN Confusion Matrix")
plt.show()

confused = cm.copy()
np.fill_diagonal(confused, 0)

if confused.max() > 0:
    a, b = np.unravel_index(np.argmax(confused), confused.shape)
    print("Most confused pair: Digit", a, "predicted as", b,
          "in", confused[a, b], "cases.")
else:
    print("No incorrect predictions.")

# TASK 7: COMPARE CNN CONFIGURATIONS

def build_simple_cnn():
    m = Sequential([
        Input(shape=(32, 32, 1)),
        Conv2D(16, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax")
    ])

    m.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return m

simple_model = build_simple_cnn()

start = time.time()
simple_history = simple_model.fit(
    X_train, y_train,
    validation_split=0.20,
    epochs=10,
    batch_size=64,
    verbose=0
)
simple_time = time.time() - start

simple_pred = np.argmax(simple_model.predict(X_test, verbose=0), axis=1)
simple_scores = evaluate(y_test, simple_pred)

cnn_comparison = pd.DataFrame([
    ["Baseline CNN (2 convolution layers)", cnn_scores[0],
     cnn_scores[3], training_time],
    ["Simple CNN (1 convolution layer)", simple_scores[0],
     simple_scores[3], simple_time]
], columns=["Configuration", "Test Accuracy", "Macro F1", "Training Time"])

print("\nCNN Configuration Comparison:")
print(cnn_comparison.round(4))

if cnn_scores[0] > simple_scores[0]:
    print("Baseline CNN achieved higher accuracy.")
elif simple_scores[0] > cnn_scores[0]:
    print("Simple CNN achieved higher accuracy.")
else:
    print("Both models achieved equal accuracy.")

# TASK 8: COMPARE CNN WITH DENSE NEURAL NETWORK

dense_model = Sequential([
    Input(shape=(32, 32, 1)),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

dense_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

start = time.time()
dense_history = dense_model.fit(
    X_train, y_train,
    validation_split=0.20,
    epochs=10,
    batch_size=64,
    verbose=0
)
dense_time = time.time() - start

dense_pred = np.argmax(dense_model.predict(X_test, verbose=0), axis=1)
dense_scores = evaluate(y_test, dense_pred)

network_comparison = pd.DataFrame([
    ["CNN", *cnn_scores, training_time],
    ["Dense Neural Network", *dense_scores, dense_time]
], columns=["Model", "Accuracy", "Precision", "Recall",
            "Macro F1", "Training Time"])

print("\nCNN vs Dense Neural Network:")
print(network_comparison.round(4))

print("\nCNN uses convolution filters to learn local image patterns.")
print("Dense network flattens the image and treats pixels as input features.")

# Display sample predictions
plt.figure(figsize=(14, 9))

for i in range(min(15, len(X_test))):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_test[i].squeeze(), cmap="gray", vmin=0, vmax=1)

    color = "green" if y_test[i] == y_pred[i] else "red"

    plt.title("True: " + str(y_test[i]) +
              "\nPred: " + str(y_pred[i]), color=color)
    plt.axis("off")

plt.suptitle("CNN Test Predictions: Green = Correct, Red = Incorrect")
plt.tight_layout()
plt.show()

# Probability of one selected image
selected = 0

print("\nSelected image actual digit:", y_test[selected])
print("Predicted digit:", y_pred[selected])

probability_table = pd.DataFrame({
    "Digit": range(10),
    "Probability": probabilities[selected].round(4)
})
print(probability_table)

plt.bar(range(10), probabilities[selected])
plt.xlabel("Digit")
plt.ylabel("Softmax Probability")
plt.title("Class Probabilities")
plt.xticks(range(10))
plt.show()

# TASK 9: FINAL REPORT

print("\n" + "=" * 45)
print("FINAL CNN LAB REPORT")
print("=" * 45)

print("Total images:", len(X))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Image dimensions: 32 x 32 x 1")
print("Number of classes: 10")

print("\nCNN Test Results:")
print("Accuracy:", round(cnn_scores[0], 4))
print("Precision:", round(cnn_scores[1], 4))
print("Recall:", round(cnn_scores[2], 4))
print("F1-score:", round(cnn_scores[3], 4))

print("\nLearning Curve:")
print("Training loss:", round(history.history["loss"][-1], 4))
print("Validation loss:", round(history.history["val_loss"][-1], 4))
print("Training accuracy:", round(history.history["accuracy"][-1], 4))
print("Validation accuracy:", round(history.history["val_accuracy"][-1], 4))

print("\nCNN Configuration Comparison:")
print(cnn_comparison.round(4))

print("\nCNN vs Dense Network:")
print(network_comparison.round(4))

print("\nConclusion:")
print("CNN was trained to classify handwritten digits from 0 to 9.")
print("It was evaluated using accuracy, precision, recall, F1-score,")
print("confusion matrix and sample predictions.")
print("CNN configurations and a dense network were also compared.")

