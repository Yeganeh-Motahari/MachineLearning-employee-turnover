#پروژه ی پیش بینی خروج کارمند
# 1 : ایمپورت کردن کتابخانه ها 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

np.random.seed(42)
n_samples = 500

# 1 : ساخت دیتاست
data = pd.DataFrame({
    "Age": np.random.randint(20, 60, n_samples),
    "Salary": np.random.randint(3000, 15000, n_samples),
    "WorkHours": np.random.randint(20, 60, n_samples),
    "JobStatisfaction": np.random.randint(1, 6, n_samples),
    "DistanceFormHome": np.random.randint(1, 30, n_samples),
    "Department": np.random.choice(["IT", "HR", "Finance", "Sales"], n_samples),
    "LeftCompany": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]) #70% : نرفتن = 0
})

data.to_csv("employee_data.csv", index=False) 
#print(data.head())

# 2 :پیش پردازش داده ها 
encoder = LabelEncoder()
data["Department"] = encoder.fit_transform(data["Department"])


x = data.drop("LeftCompany", axis=1)
y = data["LeftCompany"]


scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.2, random_state=42 )

# 3 : تعریف مدل ها
models = {
    "Naive Bayes" : GaussianNB(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "Decision Tree" : DecisionTreeClassifier(random_state=42)

}

#4 : آموزش و ارزیابی
result = []

for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    result.append({
        "Model" : name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision" : precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred)
    })


#نمایش چند نمونه از پیش بینی ها :
    print(f"\n==== {name} ====")
    sample_index = np.random.choice(len(y_test), size=5, replace=False) # 5تا نمونه تصادفی 
    print("واقعی :", y_test.iloc[sample_index].values)
    print("پیش بینی :", y_pred[sample_index])
    for i in sample_index:
        real = "رفته" if y_test.iloc[i] == 1 else "مونده"
        prediction = "رفته" if y_pred[i] == 1 else "مونده"
        print(f"کارمند {i} : واقعی = {real} | پیش بینی مدل = {prediction}")


result_df = pd.DataFrame(result)
#5: نمایش نتایج
print(result_df)


#6: نمودارها
result_df.set_index("Model").plot(kind="bar", figsize=(8,5))
plt.title("Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1) # محدوده محور ایگرگ از صفر تا یک میشه چون مقیاس این معیارها صفر و یکه
plt.show()