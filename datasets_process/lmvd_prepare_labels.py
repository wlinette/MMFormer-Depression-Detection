#-*- coding: utf-8 -*-
"""
@author: Md Rezwanul Haque
"""
import pandas as pd
from sklearn.utils import shuffle


# The Figshare release omits sample 1424.
POSITIVE = tuple(range(1, 602)) + tuple(range(1117, 1424))
NEGATIVE = tuple(range(602, 1117)) + tuple(range(1425, 1825))

# Function to format indices based on their value
def format_index(i):
    if i <= 601:
        return f'{i:03d}'  # Three-digit zero-padded (e.g., '001', '601')
    else:
        return f'{i:04d}' # Four-digit without padding (e.g., '1117', '1423')

# Function to assign folds with exact 7:1:2 ratio
def assign_folds_exact(df, train_ratio=0.7, valid_ratio=0.1, test_ratio=0.2):
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

    # Total counts
    total_samples = len(df)
    train_count = int(total_samples * train_ratio)
    valid_count = int(total_samples * valid_ratio)
    test_count = total_samples - train_count - valid_count  # Ensure total adds up

    # Split per label
    depression_df = df[df['label'] == 'depression']
    normal_df = df[df['label'] == 'normal']

    # Calculate counts per label
    total_depression = len(depression_df)
    total_normal = len(normal_df)

    # Depression splits
    depression_train_count = int(total_depression * train_ratio)
    depression_valid_count = int(total_depression * valid_ratio)
    depression_test_count = total_depression - depression_train_count - depression_valid_count

    # Normal splits
    normal_train_count = int(total_normal * train_ratio)
    normal_valid_count = int(total_normal * valid_ratio)
    normal_test_count = total_normal - normal_train_count - normal_valid_count

    # Assign folds for depression
    depression_df = shuffle(depression_df, random_state=42)
    depression_train = depression_df.iloc[:depression_train_count].copy()
    depression_valid = depression_df.iloc[depression_train_count:depression_train_count + depression_valid_count].copy()
    depression_test = depression_df.iloc[depression_train_count + depression_valid_count:].copy()

    depression_train['fold'] = 'train'
    depression_valid['fold'] = 'valid'
    depression_test['fold'] = 'test'

    # Assign folds for normal
    normal_df = shuffle(normal_df, random_state=42)
    normal_train = normal_df.iloc[:normal_train_count].copy()
    normal_valid = normal_df.iloc[normal_train_count:normal_train_count + normal_valid_count].copy()
    normal_test = normal_df.iloc[normal_train_count + normal_valid_count:].copy()

    normal_train['fold'] = 'train'
    normal_valid['fold'] = 'valid'
    normal_test['fold'] = 'test'

    # Combine all splits
    result_df = pd.concat([
        depression_train, depression_valid, depression_test,
        normal_train, normal_valid, normal_test
    ], ignore_index=True)

    return result_df

def build_lmvd_labels():
    """Build the original label table and fixed 70/10/20 split."""
    depression_df = pd.DataFrame({'index': [format_index(i) for i in POSITIVE], 'label': 'depression'})
    normal_df = pd.DataFrame({'index': [format_index(i) for i in NEGATIVE], 'label': 'normal'})
    labels = pd.concat([depression_df, normal_df], ignore_index=True)
    return assign_folds_exact(shuffle(labels, random_state=42))


if __name__ == '__main__':
    result_df = build_lmvd_labels()
    output_file = '../data/lmvd-dataset/lmvd_labels.csv'
    result_df.to_csv(output_file, index=False)
    print(f"CSV file saved as {output_file}")
    print("\nDistribution of folds:")
    print(result_df.groupby(['label', 'fold']).size())
