
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [60, 65, 70, 75, 80, 82, 85, 88, 92, 95],
    'Sleep_Hours': [8, 7, 7, 6, 6, 5, 5, 4, 4, 3],
    'Previous_Score': [50, 55, 58, 62, 65, 68, 70, 74, 78, 82],
    'Marks': [52, 56, 60, 65, 68, 72, 76, 80, 84, 88]
}

df = pd.DataFrame(data)
df.head()
print(df.info())
print(df.describe())

# Check correlation
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
X = df[['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Score']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
result = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(result)

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Performance")
plt.show()
result = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(result)
# Example: Predict marks for a new student
new_student = pd.DataFrame({
    'Hours_Studied': [7],
    'Attendance': [85],
    'Sleep_Hours': [5],
    'Previous_Score': [70]
})

predicted_marks = model.predict(new_student)
print("Predicted Marks:", round(predicted_marks[0], 2))