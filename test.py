import pandas as pd
import numpy as np

df = pd.read_csv("artifacts/raw/data.csv")

X_np = df[
    ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
].to_numpy()

np.save("artifacts/processed/X_train.npy", X_np)