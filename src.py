import numpy as np
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import Dataset
import json

feat_names = [
    "lst_day", "mslp", "ndvi",
    "pop_dens", "rel_hum", "ssrd",
    "sst", "swvl1", "t2m_mean",
    "tp", "vpd", "ws10",
    "lat", "lon"
]

# load normalization statistics
def load_stats(path):
    with open(path / "seas_npy_update" / "stats_vars.json", "r") as f:
        return json.load(f)


class SeasFire(Dataset):

    LABELS = {
        'Fire':1,
        'No_Fire':0
    }

    SPLITS = ["train", "val", "test"]

    TRAIN_YEARS = ["2002", "2003", "2004",
               "2005", "2006", "2007",
               "2008", "2009", "2010",
               "2011", "2012", "2013",
               "2014", "2015", "2016",
               "2017"]

    def __init__(self, path, split, feature_names, stats, subset = None):

        if split not in self.SPLITS:
            raise ValueError(
                f"Use one of list {self.SPLITS}"
            )
        self.split = split
        self.feature_names = feature_names
        self.stats = stats
        split_path = path/"seas_npy_update"/self.split

        if subset is None:
            if split == "train":
                subset = random.sample(self.TRAIN_YEARS,3)
            elif split == "val":
                subset = ["2018", "2019"]
            elif split == "test":
                subset = ["2019", "2020"]

        self.subset = subset
       
        X, y = [], []
        for year in subset:
            path_year = split_path/year
            features = []
            targets = []
            for input in path_year.glob("*_inputs.npy"):

                feats_id = input.stem.replace("_inputs", "")

                target = path_year / f"{feats_id}_targets.npy"

                if target.exists():
                    features.append(np.load(input))
                    targets.append(np.load(target))

            X.append(np.stack(features, axis=0))
            y.append(np.stack(targets, axis=0))

        self.X = np.concatenate(X, axis = 0)
        self.y = np.concatenate(y, axis = 0)
        self.X= self.normalize_feats(self.X, self.feature_names, self.stats)


    def normalize_feats(self, data,feature_names, stats):
        """
        For each feature, takes normalization values from json and normalizes. This function is run
        within read_train_data

        Parameters:
        - data: data to be normalized
        - feature_names: array with names for the features
        - stats: json document with the means and standard deviations for each feature 

        Returns:
        - normalized data, calculated as (data-means)/stds
        """
        means = np.array([
            stats[f"{feat}_mean"] for feat in feature_names
        ]).reshape(1,len(feature_names),1,1)

        stds = np.array([
            stats[f"{feat}_std"] for feat in feature_names
        ]).reshape(1,len(feature_names),1,1)
        # normalize each feature using its mean and standard deviation
        data_norm = (data - means) / stds
        
        # replace missing values by 0 (mean of the normalized feature)
        data_norm = np.where(np.isnan(data_norm), 0.0, data_norm)
        
        return data_norm
    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        X = torch.tensor(self.X[index], dtype = torch.float32)
        y = torch.tensor(self.y[index], dtype = torch.float32)

        return X,y



def read_train_data(path,feature_names, stats,
                     balanced = False, subset = None):
    """
    Loads and normalizes data. Can be used for train, test or validation data.

    Parameters:
    - path: Path to the folders with training data
    - feature_names: array with column names
    - stats: json document with the means and standard deviations for each feature
    - balanced: boolean, if True, filters out instances where the target as no "Fire" values
    - subset: if None, selects 3 training years at random, otherwise it needs to be an array with
        years (max length 3)
    
    Returns:
    - X_train_norm: dataframe of 3 different years with normalized features
    - y_train: dataframe with targets for 3 different years

    """

    # Selecting training years
    if not subset:
        train_years = ["2002", "2003", "2004",
               "2005", "2006", "2007",
               "2008", "2009", "2010",
               "2011", "2012", "2013",
               "2014", "2015", "2016",
               "2017"]
        subset = random.sample(train_years, 3)
        print("Selected years:", subset)

    if balanced != False:
        print("TBD")

    X_train = []
    y_train = []
    for year in subset:
        path_year = path/year
        features = []
        targets = []
        for input in path_year.glob("*_inputs.npy"):

            feats_id = input.stem.replace("_inputs", "")

            target = path_year / f"{feats_id}_targets.npy"

            if target.exists():
                features.append(np.load(input))
                targets.append(np.load(target))

        X_train.append(np.stack(features, axis=0))
        y_train.append(np.stack(targets, axis=0))

    X_train = np.concatenate(X_train, axis = 0)
    y_train = np.concatenate(y_train, axis = 0)
    X_train_norm = normalize_feats(X_train, feature_names, stats)

    return X_train_norm, y_train


