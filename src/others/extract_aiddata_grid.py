import requests
import os

# Example AidData download URL (replace with the actual URL you need)
AIDDATA_URL = "https://www.aiddata.org/data/aiddata-countries-latest.csv"
OUT_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\tabular\AidData.csv"

def download_aiddata():
    response = requests.get(AIDDATA_URL)
    if response.status_code == 200:
        with open(OUT_PATH, "wb") as f:
            f.write(response.content)
        print(f"AidData downloaded to {OUT_PATH}")
    else:
        print(f"Failed to download. Status code: {response.status_code}")

if __name__ == "__main__":
    download_aiddata()