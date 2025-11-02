# Titanic Dataset - Data Cleaning & Exploratory Data Analysis (EDA)
# Author: Manthan Sanjay Borse
# Task: SCT_DS_2 (Internship Task 2)

# Step 1: Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Step 2: Load dataset
titanic = sns.load_dataset("titanic")

print("✅ Dataset Loaded Successfully")
print("🔹 First 5 rows:")
print(titanic.head())

# Step 3: Basic info
print("\n🔹 Dataset Info:")
print(titanic.info())

# Step 4: Check missing values
print("\n🔹 Missing Values:")
print(titanic.isnull().sum())

# Step 5: Data Cleaning
titanic['age'] = titanic['age'].fillna(titanic['age'].median())
titanic['embarked'] = titanic['embarked'].fillna(titanic['embarked'].mode()[0])
titanic = titanic.drop(columns=['deck'])

# Step 6: Visualization
sns.countplot(x="survived", data=titanic, palette="pastel")
plt.title("Survival Count")
plt.show()

sns.countplot(x="sex", hue="survived", data=titanic, palette="viridis")
plt.title("Survival by Gender")
plt.show()

sns.histplot(titanic['age'], kde=True, bins=30, color="lightblue")
plt.title("Age Distribution of Passengers")
plt.show()

sns.countplot(x="class", hue="survived", data=titanic, palette="Set3")
plt.title("Survival by Passenger Class")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(titanic.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Step 7: Insights
print("\n📊 Key Insights:")
print("- More males traveled than females, but females had higher survival rates.")
print("- 1st class passengers had the best survival chances.")
print("- Younger passengers (especially children) survived more often.")
print("- Age and class significantly affect survival.")

print("\n✅ Analysis Completed Successfully by Manthan Borse!")
