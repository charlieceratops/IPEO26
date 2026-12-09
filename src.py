import numpy as np
import random
from pathlib import Path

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
    Loads and normalizes training data.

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