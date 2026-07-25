import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


data = {
    "Customer_ID": [101, 102, 103, 104, 104, 106, 107, 108, 109, 110],
    "Name": ["Alice", "Bob", "Charli", "David", "David", "Eva", "Frank", "Grace", "Hary", "Ivy"],
    "Age": [25, 200, 35, -5, 28, 45, np.nan, 38, 29, 150],
    "Salary": [50000, np.nan, 65000, 70000, 70000, 80000, np.nan, 120000, 40000, 500000],
    "Gender": ["Female", "Male", "Male", "Male", "Male", "Female", "Male", "Female", "Female", "Female"],
    "City": ["Delhi", "Mumbai", "Delhi", "Chennai", "Chennai", "Banglore", "Bangalore", "Delhi", "Mumabi", "Mumbai"],
    "Joining_Date": ["01-01-2023", "2023/02/15", "15-Mar-2023", "2023-04-10", "2023-04-10", "05/05/2023", "2023.06.01", "07-Jul-2023", "2023/08/10", "10-09-2023"],
    "Currency": ["USD", "INR", "USD", "EUR", "EUR", "USD", "INR", "USD", "USD", "EUR"],
    "Monthly_Spending": [1500, 2000, 1800, 1700, 1700, 3000, 2500, 4000, 1600, 100000]
}
df = pd.DataFrame(data)


df.to_csv("Original_Customer_Data.csv", index=False)
print("[+] Original dataset saved to 'Original_Customer_Data.csv'")


clean = df.copy()


clean = clean.drop_duplicates(subset="Customer_ID")


clean["City"] = clean["City"].replace({
    "Banglore": "Bangalore",
    "Mumabi": "Mumbai"
})


clean["Joining_Date"] = pd.to_datetime(
    clean["Joining_Date"],
    errors="coerce",
    dayfirst=True
)


clean.loc[(clean["Age"] < 0) | (clean["Age"] > 100), "Age"] = np.nan


rates = {"INR": 1, "USD": 83, "EUR": 90}
clean["Salary_INR"] = clean.apply(
    lambda x: x["Salary"] * rates[x["Currency"]] if pd.notnull(x["Salary"]) else np.nan,
    axis=1
)


clean["Salary_INR"] = clean["Salary_INR"].fillna(clean["Salary_INR"].median())
clean["Age"] = clean["Age"].fillna(clean["Age"].median())

scaler = StandardScaler()
clean["Salary_Standardized"] = scaler.fit_transform(clean[["Salary_INR"]])

minmax = MinMaxScaler()
clean["Salary_Normalized"] = minmax.fit_transform(clean[["Salary_INR"]])

label = LabelEncoder()
clean["Gender_Label"] = label.fit_transform(clean["Gender"])

city_encoded = pd.get_dummies(clean["City"], prefix="City", dtype=int)
clean = pd.concat([clean, city_encoded], axis=1)


clean["Annual_Income"] = clean["Salary_INR"] * 12

clean["Age_Group"] = pd.cut(
    clean["Age"],
    bins=[0, 18, 30, 45, 60, 100],
    labels=["Child", "Young", "Adult", "Senior", "Old"]
)

clean["Spending_Category"] = pd.cut(
    clean["Monthly_Spending"],
    bins=[0, 1800, 3000, 1000000],
    labels=["Low", "Medium", "High"]
)

clean["Customer_Value_Index"] = clean["Annual_Income"] / clean["Monthly_Spending"]


output_filename = "Cleaned_Customer_Data.csv"
clean.to_csv(output_filename, index=False)
print(f"[+] Cleaned preprocessed dataset successfully exported to: '{output_filename}'")


comparison = pd.DataFrame({
    "Original_Missing_Values": df.isnull().sum(),
    "Cleaned_Missing_Values": clean.isnull().sum()
})
comparison.to_csv("Data_Quality_Report.csv")
print("[+] Data Quality Summary exported to: 'Data_Quality_Report.csv'")