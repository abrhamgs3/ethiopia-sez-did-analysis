import pandas as pd
import os

# Path to the Excel file
AID_XLSX = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\raw\CLG_Global_Export\CLG_Global1.0_Filtered.xlsx"

# Load the first sheet and print the column names
if __name__ == "__main__":
    df = pd.read_excel(AID_XLSX)
    print("Column names in the Excel file:")
    print(list(df.columns))
