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


for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col]) # transforms and fits the data and stores the transformation in df[col]



X = df.drop('price', axis=1).values# converts all the other columns into a numpy array
y = df['price'].values.reshape(-1, 1)#converts price column into a numpy array


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 42)


#Try normalising/standardising features and compare results
std = StandardScaler() # standardizing the features so the features with higher value dont overpower
X_train = std.fit_transform(X_train) # fit finds mean and std and transform scales
X_test = std.transform(X_test) # here the same mean and std are used as from the training data


model = LinearRegressionModel()#making the object
model.fit(X_train, y_train)


y_pred_test = model.predict(X_test)


mse_train = model.score(X_train, y_train)
mse_test = model.score(X_test, y_test)



r2_test = 1 - np.sum((y_test - y_pred_test)**2) / np.sum((y_test - y_test.mean())**2)
print("Test R²:", r2_test)

print("Training MSE:", mse_train)
print("Test MSE:", mse_test)


print (f" Test R:{r2_test:}")
if r2_test > 0.8:
    print("Excellent model performance")
elif r2_test > 0.6:
    print("Good model performance")

elif r2_test > 0.4:
    print ("Moderate model performance")
else:
    print ("Poor model performance")

#Detect and explain any strong correlations between feature

z = df.drop('price', axis=1)
corr_matrix = z.corr()
print(corr_matrix)

threshold = 0.8
strong = corr_matrix[(corr_matrix > threshold)|(corr_matrix < -threshold)]
print(strong)


# Plot predicted prices vs actual prices (scatter plot).

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_test, color='blue', alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red', linestyle='--', linewidth=2)  #prediction line
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs Predicted')
plt.show()

corr_map = df.corr()
plt.figure(figsize=(9,6))
sns.heatmap(corr_map, cmap='coolwarm', annot=True, center=0,)
plt.title('Correlation Matrix')
plt.show()
#Visualise residuals and discuss your findings.
resi = y_test - y_pred_test

plt.scatter(y_pred_test, resi)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted')
plt.show()


