from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from model import LinearRegressionModel
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('/Users/neemayrajan/Desktop/Coding club task 1 /Housing_modified.csv')

print(df.shape) # attribute that shows the number of rows and columns
print(df.columns) # attribute that gives names of columns
df.info() # method that gives quick summary of data set
print(df.describe() ) # method that gives statistical summary of data

print(df.isnull().sum())# checks number of missing values and sums them up per column

label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col]) # transforms and fits the data and stores the transformation in df[col]
    label_encoders[col] = le # shows the fitting so we can revisit later
print(df)
for col, le in label_encoders.items():
    print(f"{col} mapping: {list(le.classes_)}")

X = df.drop('price', axis=1).values# converts all the other columns into a numpy array
y = df['price'].values.reshape(-1, 1)#converts price column into a numpy array


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 42)

std = StandardScaler() # standardizing the features
X_train = std.fit_transform(X_train)
X_test = std.transform(X_test)


model = LinearRegressionModel()#making the object
model.fit(X_train, y_train)


y_pred_test = model.predict(X_test)


mse_train = model.score(X_train, y_train)
mse_test = model.score(X_test, y_test)


r2_test = 1 - np.sum((y_test - y_pred_test)**2) / np.sum((y_test - y_test.mean())**2)
print("Test R²:", r2_test)

print("Training MSE:", mse_train)
print("Test MSE:", mse_test)

resi = y_test - y_pred_test

plt.scatter(y_pred_test, resi)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted')
plt.show()


# Residual distribution
sns.histplot(resi, kde=True, color='blue')
plt.title("Distribution of Residuals")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.show()
