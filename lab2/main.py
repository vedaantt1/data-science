import pandas as pd
import numpy as np


def load_dataset(file_name):
    try:
        df = pd.read_csv(file_name)
        print("\n[+] Dataset Loaded Successfully.")
        return df
    except Exception as e:
        print("\n[-] Error Loading Dataset:", e)
        return None


def inspect_dataset(df):
    print("\n-------------------------------")
    print("FIRST 5 RECORDS")
    print("-------------------------------")
    print(df.head(5))
    print("\n-------------------------------")
    print("LAST 5 RECORDS")
    print("-------------------------------")
    print(df.tail(5))
    print("\nDataset Shape :", df.shape)
    print("\nColumn Names :", df.columns.tolist())


def profiling_report(df):
    print("\n===================================================")
    print("DATASET PROFILING REPORT")
    print("===================================================")
    print("\n--- Data Types ---")
    print(df.dtypes)
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Duplicate Records --- :", df.duplicated().sum())
    print("\n--- Memory Usage ---")
    print(df.memory_usage(deep=True))
    print("\n--- Unique Values ---")
    for column in df.columns:
        print(f"{column} : {df[column].nunique()}")


def classify_attributes(df):
    numerical = []
    categorical = []
    ordinal = []
    
    ordinal_columns = [
        "Admission_Status",
        "Reservation_Category",
        "Branch_Preference"
    ]
    
    for column in df.columns:
        if column in ordinal_columns:
            ordinal.append(column)
        elif pd.api.types.is_numeric_dtype(df[column]):
            numerical.append(column)
        else:
            categorical.append(column)
            
    print("\n===============================")
    print("ATTRIBUTE CLASSIFICATION")
    print("===============================")
    print("\nNumerical Features  :", numerical)
    print("\nCategorical Features:", categorical)
    print("\nOrdinal Features    :", ordinal)


def check_inconsistencies(df):
    print("\n===================================")
    print("DATA QUALITY ANALYSIS")
    print("===================================")
    
    if "Application_No" in df.columns:
        duplicate_ids = df[df["Application_No"].duplicated(keep=False)]
        print("\n--- Duplicate Application Numbers ---")
        if duplicate_ids.empty:
            print("No Duplicate Records Found.")
        else:
            print(duplicate_ids[["Application_No", "Name"]])

    if "Entrance_Exam_Score" in df.columns:
        invalid_marks = df[(df["Entrance_Exam_Score"] < 0) | (df["Entrance_Exam_Score"] > 100)]
        print(f"\n--- Invalid Entrance Scores (< 0 or > 100): {len(invalid_marks)} records found ---")
        if not invalid_marks.empty:
            print(invalid_marks[["Application_No", "Entrance_Exam_Score"]])

    if "Board_Percentage" in df.columns:
        invalid_percentage = df[(df["Board_Percentage"] < 0) | (df["Board_Percentage"] > 100)]
        print(f"\n--- Invalid Board Percentages (< 0 or > 100): {len(invalid_percentage)} records found ---")
        if not invalid_percentage.empty:
            print(invalid_percentage[["Application_No", "Board_Percentage"]])

    if "Age" in df.columns:
        invalid_age = df[(df["Age"] < 16) | (df["Age"] > 30)]
        print(f"\n--- Invalid Age (< 16 or > 30): {len(invalid_age)} records found ---")
        if not invalid_age.empty:
            print(invalid_age[["Application_No", "Age"]])


def admission_statistics(df):
    print("\n===================================")
    print("ADMISSION STATISTICS REPORT")
    print("===================================")
    
    if "Branch_Preference" in df.columns:
        print("\n--- Branch Wise Applications ---")
        print(df["Branch_Preference"].value_counts())
        
    if "Reservation_Category" in df.columns:
        print("\n--- Reservation Category Breakdown ---")
        print(df["Reservation_Category"].value_counts())
        
    if "Admission_Status" in df.columns:
        print("\n--- Admission Status Summary ---")
        print(df["Admission_Status"].value_counts())
        
    if "Family_Income" in df.columns:
        print(f"\n--- Average Family Income ---: ${df['Family_Income'].mean():,.2f}")
        
    if "Entrance_Exam_Score" in df.columns:
        print(f"\n--- Entrance Exam Stats ---")
        print(f"Highest Score: {df['Entrance_Exam_Score'].max()}")
        print(f"Lowest Score : {df['Entrance_Exam_Score'].min()}")


def clean_dataset(df):
    df_clean = df.copy()
    
    # Remove duplicate rows
    df_clean = df_clean.drop_duplicates(subset=["Application_No"])
    
    # Filter valid range values
    if "Age" in df_clean.columns:
        df_clean = df_clean[(df_clean["Age"] >= 16) & (df_clean["Age"] <= 30)]
        
    if "Entrance_Exam_Score" in df_clean.columns:
        df_clean = df_clean[(df_clean["Entrance_Exam_Score"] >= 0) & (df_clean["Entrance_Exam_Score"] <= 100)]
        
    if "Board_Percentage" in df_clean.columns:
        df_clean = df_clean[(df_clean["Board_Percentage"] >= 0) & (df_clean["Board_Percentage"] <= 100)]
        
    return df_clean


def export_dataset(df, filename="UniversityAdmission_Cleaned.csv"):
    df.to_csv(filename, index=False)
    print(f"\n[+] Cleaned Dataset Exported Successfully to '{filename}'.")


def main():
    file_name = input("Enter Dataset Name (or press Enter for 'admission_data.csv'): ").strip()
    if not file_name:
        file_name = "admission_data.csv"
        
    df = load_dataset(file_name)
    if df is not None:
        inspect_dataset(df)
        profiling_report(df)
        classify_attributes(df)
        check_inconsistencies(df)
        admission_statistics(df)
        
        clean_df = clean_dataset(df)
        export_dataset(clean_df)

if __name__ == "__main__":
    main()