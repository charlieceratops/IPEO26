import numpy as np
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

def normalize_feats(data,feature_names, stats):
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

    return(data-means)/stds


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


def preprocess(path, feat_names, stats,
               subset_train = None, subset_val = ["2018", "2019"],
                subset_test = ["2019", "2020"],balanced = False):
    """
    Potential structuring function running all the needed preprocessing

    To be run on if_main?
    """
    train_path = path/ "seas_npy_update" / "train"
    X_train, y_train = read_train_data(train_path, feat_names, stats,
                                       balanced=balanced, subset=subset_train)

    val_path = path/ "seas_npy_update" / "val"
    X_val, y_val = read_train_data(val_path, feat_names, stats,
                                           balanced=balanced, subset=subset_val)

    test_path = path/ "seas_npy_update" / "test"
    X_test, ground_truth = read_train_data(test_path, feat_names, stats,
                                               balanced=False, subset=subset_test)

    return X_train, y_train, X_val, y_val, X_test, ground_truth


def create_dataloader(X,y,batch_size, num_workers):
    """
    Creates a dataloader for a dataset

    Parameters:
        - X: dataset
        - y: labels
        - batch_size (int): number of batches
        - num_workers (int): number of workers
    
    Returns:
        - DataLoader object with the configuration
    """


    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    data = TensorDataset(X_tensor,y_tensor)
    return DataLoader(dataset = data,
                      batch_size = batch_size,
                     shuffle = True,
                     num_workers = num_workers)

