import pandas as pd
import numpy as np
import glob
import os

def generate_sample_junction_files():
    print("[!] No 'Junction_*.csv' files found. Generating sample sensor datasets...")
    
    data_a = """Timestamp,Location,Vehicle_Count,Average_Speed,Weather,Signal_Time,Accidents,Congestion_Level
2026-03-01 08:00,Junction_A,120,45.5,Clear,60,0,Medium
2026-03-01 08:05,Junction_A,140,38.0,Clear,60,0,High
2026-03-01 08:10,Junction_A,-5,50.0,Clear,45,0,Invalid_Level
2026-03-01 08:15,Junction_A,110,,Clear,60,1,Medium
2026-03-01 08:15,Junction_A,110,42.0,Clear,60,1,Medium"""  # Duplicate timestamp

    data_b = """Timestamp,Location,Vehicle_Count,Average_Speed,Weather,Signal_Time,Accidents,Congestion_Level
2026-03-01 08:00,Junction_B,85,55.0,Rainy,45,0,Low
2026-03-01 08:05,Junction_B,90,-12.0,Rainy,45,0,Low
2026-03-01 08:10,Junction_B,210,22.0,Rainy,-30,2,High
2026-03-01 08:15,Junction_B,,30.0,Rainy,60,0,High"""

    data_c = """Timestamp,Location,Vehicle_Count,Average_Speed,Weather,Signal_Time,Accidents,Congestion_Level
2026-03-01 08:00,Junction_C,300,15.0,Foggy,90,1,High
2026-03-01 08:05,Junction_C,280,18.5,Foggy,90,0,High
2026-03-01 08:10,Junction_C,250,20.0,Foggy,75,0,Medium
2026-03-01 08:15,Junction_C,190,32.0,Foggy,60,0,Low"""

    with open("Junction_A.csv", "w") as f: f.write(data_a)
    with open("Junction_B.csv", "w") as f: f.write(data_b)
    with open("Junction_C.csv", "w") as f: f.write(data_c)
    print("[+] Created Junction_A.csv, Junction_B.csv, and Junction_C.csv successfully.\n")


def load_datasets():
    files = glob.glob("Junction_*.csv")
    if len(files) == 0:
        generate_sample_junction_files()
        files = glob.glob("Junction_*.csv")
        
    dataframes = []
    for file in files:
        print("[+] Loading :", file)
        df = pd.read_csv(file)
        dataframes.append(df)
    return dataframes


def merge_datasets(dataframes):
    merged_df = pd.concat(dataframes, ignore_index=True)
    print("\n[+] Datasets merged successfully.")
    print("Total Ingested Records :", merged_df.shape[0])
    return merged_df


def inspect_dataset(df):
    print("\n==============================")
    print("DATASET INFORMATION")
    print("==============================")
    print(df.head())
    print("\nShape :", df.shape)
    print("\n--- Data Types ---")
    print(df.dtypes)


def missing_value_report(df):
    print("\n==============================")
    print("MISSING VALUE REPORT")
    print("==============================")
    missing = df.isnull().sum()
    percentage = (missing / len(df)) * 100
    report = pd.DataFrame({
        "Missing Values": missing,
        "Percentage (%)": percentage.round(2)
    })
    print(report)


def detect_corrupted_records(df):
    print("\n==============================")
    print("CORRUPTED RECORD ANALYSIS")
    print("==============================")
    print("\n--- Negative Vehicle Count ---")
    print(df[df["Vehicle_Count"] < 0])
    
    print("\n--- Negative Average Speed ---")
    print(df[df["Average_Speed"] < 0])
    
    print("\n--- Invalid Congestion Category ---")
    print(df[~df["Congestion_Level"].isin(["Low", "Medium", "High"])])
    
    print("\n--- Negative Signal Time ---")
    print(df[df["Signal_Time"] < 0])


def duplicate_timestamp(df):
    print("\n==============================")
    print("DUPLICATE TIMESTAMP REPORT")
    print("==============================")
    duplicates = df[df.duplicated(
        subset=["Timestamp", "Location"],
        keep=False
    )]
    if duplicates.empty:
        print("No Duplicate Timestamp Records Found")
    else:
        print(duplicates)



def compare_imputation(df):
    print("\n==============================")
    print("IMPUTATION TECHNIQUES COMPARED")
    print("==============================")
    numerical = ["Vehicle_Count", "Average_Speed", "Signal_Time", "Accidents"]

    mean_df = df.copy()
    median_df = df.copy()
    mode_df = df.copy()

    for col in numerical:
        if col in df.columns:
            mean_df[col] = mean_df[col].fillna(mean_df[col].mean())
            median_df[col] = median_df[col].fillna(median_df[col].median())
            mode_df[col] = mode_df[col].fillna(mode_df[col].mode()[0] if not mode_df[col].mode().empty else 0)

    print("[+] Mean Imputation Completed")
    print("[+] Median Imputation Completed (Applied to working DataFrame)")
    print("[+] Mode Imputation Completed")
    return median_df


def traffic_density(df):
    print("\n==============================")
    print("TRAFFIC DENSITY REPORT BY LOCATION")
    print("==============================")
    report = df.groupby("Location").agg(
        Total_Vehicles=("Vehicle_Count", "sum"),
        Average_Speed=("Average_Speed", "mean"),
        Total_Accidents=("Accidents", "sum"),
        Average_Signal_Time=("Signal_Time", "mean")
    )
    print(report)
    print("\nMost Congested Location (Highest Total Vehicles):", report["Total_Vehicles"].idxmax())


def clean_dataset(df):
    # Drop full row duplicates
    df_clean = df.drop_duplicates(subset=["Timestamp", "Location"])
    
    # Filter out corrupted negative entries
    if "Vehicle_Count" in df_clean.columns:
        df_clean = df_clean[df_clean["Vehicle_Count"] >= 0]
    if "Average_Speed" in df_clean.columns:
        df_clean = df_clean[df_clean["Average_Speed"] >= 0]
    if "Signal_Time" in df_clean.columns:
        df_clean = df_clean[df_clean["Signal_Time"] >= 0]
        
    return df_clean


def export_dataset(df):
    filename = "Traffic_Management_Cleaned.csv"
    df.to_csv(filename, index=False)
    print(f"\n[+] Processed Dataset Saved Successfully to '{filename}'.")


def main():
    datasets = load_datasets()
    if datasets is None:
        return
        
    traffic_df = merge_datasets(datasets)

    inspect_dataset(traffic_df)
    missing_value_report(traffic_df)
    detect_corrupted_records(traffic_df)
    duplicate_timestamp(traffic_df)
    
    # Impute missing values
    traffic_df = compare_imputation(traffic_df)
    
    # Generate Density Report prior to filtering bad rows
    traffic_density(traffic_df)
    
    # Perform standard quality filtering and export
    traffic_df = clean_dataset(traffic_df)
    export_dataset(traffic_df)

if __name__ == "__main__":
    main()