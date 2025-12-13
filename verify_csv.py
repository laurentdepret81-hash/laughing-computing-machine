import pandas as pd
try:
    df = pd.read_csv("training_stats.csv")
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    print("SUCCESS: CSV read and timestamp parsed correctly.")
    print(f"Rows: {len(df)}")
    print(df.head(1))
except Exception as e:
    print(f"FAILURE: {e}")
