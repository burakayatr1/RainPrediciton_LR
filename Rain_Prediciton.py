import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
data_sample = pd.read_csv("submission.csv")

#print(data.info())
############################################################## corr matrix
"""
corr_matrix = data.corr()
plt.figure(figsize=(10,6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Korelasyon Matrisi")
plt.show()
"""
########################################################### wind direction's effect
"""
data.groupby("winddirection")["rainfall"].mean().sort_values().plot(kind="bar", figsize=(10,5))
plt.ylabel("Ortalama Rainfall")
plt.show()
"""
#######################################################
test_data['winddirection'] = test_data['winddirection'].fillna(test_data['winddirection'].mode()[0])
######################################################## using days as loops
"""
days = np.arange(1, 366)
sin_values = np.sin(2 * np.pi * days / 365)
cos_values = np.cos(2 * np.pi * days / 365)

plt.figure(figsize=(10,5))
plt.plot(days, sin_values, label="Sin(Day)")
plt.plot(days, cos_values, label="Cos(Day)")
plt.xlabel("Gün")
plt.ylabel("Dönüştürülmüş Değer")
plt.title("Sin ve Cos Dönüşümleri ile Günlerin Temsili")
plt.legend()
plt.grid()
plt.show()
"""
data["day_sin"] = np.sin(2 * np.pi * data["day"] / 365)
data["day_cos"] = np.cos(2 * np.pi * data["day"] / 365)
data = data.drop(columns=["day"])

test_data["day_sin"] = np.sin(2 * np.pi * test_data["day"] / 365)
test_data["day_cos"] = np.cos(2 * np.pi * test_data["day"] / 365)
test_data = test_data.drop(columns=["day"])
################################################################# temp range
data["temp_range"] = data["maxtemp"] - data["mintemp"]
test_data["temp_range"] = test_data["maxtemp"] - test_data["mintemp"]
################################################################# past 2 days   
"""
data["rainfall_lag1"] = data["rainfall"].shift(1)
data["rainfall_lag2"] = data["rainfall"].shift(2)
"""
######################################################################
"""
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Yeni Korelasyon Matrisi")
plt.show()
"""
########################################################### feature importance
"""
from sklearn.ensemble import RandomForestRegressor

# Hedef ve bağımsız değişkenleri ayırma
X = data.drop(columns=["rainfall"])  # Rainfall hariç tüm sütunlar
y = data["rainfall"]

# Eksik değerleri doldur (varsa)
X = X.fillna(X.mean())

# Modeli eğit
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X, y)

# Önemli özellikleri görselleştir
feature_importance = pd.Series(rf.feature_importances_, index=X.columns)
feature_importance.sort_values().plot(kind="barh", figsize=(10,5))
plt.xlabel("Özellik Önemi")
plt.ylabel("Değişkenler")
plt.title("Rainfall için Feature Importance")
plt.show()
"""
################################################################## model and scaler
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
"""
X = data.drop(columns=["rainfall","id"])  
y = data["rainfall"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(C = 0.01, max_iter= 100,solver = "liblinear")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = accuracy_score(y_test, y_pred)
print(mse)"""
############################################################### grid search
from sklearn.model_selection import GridSearchCV
"""
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'solver': ['liblinear', 'saga'],
    'max_iter': [200,300,500,1000]}


grid_search = GridSearchCV(LogisticRegression(random_state=42), param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train, y_train)

print(grid_search.best_params_)
"""
################################################################ submissions
X_train = data.drop(columns=["rainfall", "id"])  
y_train = data["rainfall"]

X_test = test_data.drop(columns=['id'])

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

model = LogisticRegression(C=0.01, max_iter=100, solver="liblinear")

model.fit(X_train, y_train)

X_test = scaler.transform(X_test)

y_pred = model.predict_proba(X_test)

y_pred = y_pred[:, 1]

test_data["rainfall"] = y_pred

submission = test_data[['id', 'rainfall']]
submission.to_csv('submission.csv', index=False)

print(submission.head())
print(submission.info())
print(data_sample.info())












