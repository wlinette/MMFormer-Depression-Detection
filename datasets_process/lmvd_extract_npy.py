#-*- coding: utf-8 -*-
"""
@author: Md Rezwanul Haque
"""
import os
from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn import preprocessing


LANDMARKS = [f"{axis}_{i}" for axis in ("x", "y") for i in range(68)]

def extract_visual_features(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith('.csv'):
                input_file = os.path.join(root, file)
                print(input_file)

                relative_path = os.path.relpath(input_file, input_folder)
                output_subfolder = os.path.join(output_folder, os.path.dirname(relative_path))
                os.makedirs(output_subfolder, exist_ok=True)
                output_file = os.path.join(output_subfolder, f"{os.path.splitext(file)[0]}_visual.npy")

                if not os.path.exists(output_file):
                    extract_features_single(input_file, output_file)

    print(f"Features extracted successfully and saved to {output_folder}")

def extract_features_single(input_file, output_file, *, chunksize=None, dtype=None):
    """Downsample and standardize a landmark CSV, then write a NumPy array.

    The default reader accepts the original CSV format and keeps float64
    output. Pass a chunksize for large files and a dtype for compact output.
    """
    columns = ["frame", *LANDMARKS]
    if chunksize is None:
        data = pd.read_csv(input_file, sep=r",\s*|\s*,\s*", engine="python")[columns]
        print(data.head())
        source = nullcontext((data,))
    else:
        source = pd.read_csv(input_file, skipinitialspace=True, usecols=columns, chunksize=chunksize)

    with source as chunks:
        selected = [
            chunk.loc[(chunk["frame"] - 1) % 30 == 0, LANDMARKS].to_numpy(dtype=np.float64)
            for chunk in chunks
        ]
    features = np.concatenate(selected) if selected else np.empty((0, len(LANDMARKS)))
    if not len(features):
        raise ValueError(f"Empty landmark sequence in {input_file}")
    features = preprocessing.scale(features, axis=1)
    if dtype is not None:
        features = features.astype(dtype)
    np.save(output_file, features, allow_pickle=False)


if __name__ == '__main__':
    # Example usage
    extract_visual_features('../data/LMVD_Feature/Video_feature', '../data/lmvd-dataset/visual')
