#Import all the necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble  import RandomForestClassifier
from sklearn.metrics import classification_report


#Load the dataset
column_names = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Proteins",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
    "Dataset"
]

df = pd.read_csv(
    r"C:\Users\HP\Desktop\git_hub_seprate_projects\ml-tree-analyzer\Indian Liver Patient Dataset (ILPD).csv",
    header=None,
    names=column_names
)

#Check the first few rows and the data types of the columns
print(df.head())
print(df.info())

#Fix the values in datashet
df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

#Drop any rows with missing values
df = df.dropna()

#Split the dataset into features and target variable
X = df.drop("Dataset", axis=1)
y = df["Dataset"]

#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_split=5,min_samples_leaf=2, random_state=1)
model.fit(X_train, y_train)

#Make predictions on the test set
y_pred = model.predict(X_test)

#Find MSE
print(classification_report(y_test, y_pred))

#apple is tasty
print("done")