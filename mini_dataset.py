import pandas as pd
from torch.utils.data import Dataset
from breizhcrops import BreizhCrops

class MiniBreizhDataset(Dataset):

    def __init__(self):

        self.full = BreizhCrops(
            region="frh01",
            root="./data",
            load_timeseries=True
        )

        self.df = pd.read_csv("mini_dataset.csv")

        self.label_map = {
            "barley": 0,
            "wheat": 1,
            "corn": 2
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        real_idx = row.name

        raw_x, _, pid = self.full[real_idx]

        raw_x = raw_x.float()

        # Normalize ONLY for the classifier
        mean = raw_x.mean(dim=0, keepdim=True)
        std = raw_x.std(dim=0, keepdim=True) + 1e-6

        normalized_x = (raw_x - mean) / std

        label = self.label_map[row["classname"]]

        return raw_x, normalized_x, label, pid