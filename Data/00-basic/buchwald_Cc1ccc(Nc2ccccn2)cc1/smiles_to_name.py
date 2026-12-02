import pandas as pd
import json
csv_file = "reaction_dataset_smiles.csv"
df = pd.read_csv(csv_file)

json_file = "names_maps.json"
with open(json_file, "r") as f:
    names_maps = json.load(f)

df_2 = df.replace(names_maps)
df_2.to_csv("reaction_dataset_name.csv", index=False)