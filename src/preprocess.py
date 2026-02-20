import pandas as pd
import os
from sklearn.model_selection import train_test_split

print("Starting preprocessing...")

os.makedirs("data/processed", exist_ok=True)

data = pd.read_csv("data/data.csv")

print("\nOriginal Data:")
print(data)

data['salary'].fillna(data['salary'].mean(), inplace=True)
data['bought'].fillna(data['bought'].mode()[0], inplace=True)

print("\nAfter handling missing values:")
print(data)

X = data[['age', 'salary']]
y = data['bought']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nProcessed files saved in data/processed/")
print("Preprocessing complete!")
