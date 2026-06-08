import os
import pandas as pd

CSV_FILE = "outputs/prediction.csv"

def init_csv():
    if not os.path.exists("outputs"):
        os.makedirs("outputs")

    if not os.path.exists(CSV_FILE):
        df = pd.DataFrame(columns=["image_name", "label", "confidence"])
        df.to_csv(CSV_FILE, index=False)

def save_prediction(image_name, label, confidence):
    init_csv()

    df = pd.DataFrame([{
        "image_name": image_name,
        "label": label,
        "confidence": confidence
    }])

    df.to_csv(CSV_FILE, mode='a', header=False, index=False)