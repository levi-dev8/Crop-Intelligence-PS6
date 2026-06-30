import pandas as pd
from breizhcrops import BreizhCrops

# Load the full dataset
dataset = BreizhCrops(
    region="frh01",
    root="./data",
    load_timeseries=True
)

# Get the metadata table
df = dataset.index

# Select the crop classes you want
selected = ["wheat", "barley", "corn"]

# Take 1000 samples from each class
mini = (
    df[df["classname"].isin(selected)]
    .groupby("classname", group_keys=False)
    .sample(n=1000, random_state=42)
)

# Save the new CSV
mini = mini.reset_index()
mini.to_csv("mini_dataset.csv", index=False)

print("New mini_dataset.csv created!")
print(mini["classname"].value_counts())