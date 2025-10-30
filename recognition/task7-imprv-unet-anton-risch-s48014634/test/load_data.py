import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import Dataset

# test script to check dataset loading is working

# initialise dataset
dataset = Dataset("data")

# get basic info
print(f"available cases: {dataset.get_case_ids()}")
print(f"weeks for Case_042: {dataset.get_weeks_for_case('042')}")

# test 3d data loading with proper normalisation (zero mean, unit variance)
print("\ntesting 3d data loading")
mr_images, labels = dataset.load_images_3D(normImage=True, orient=True)
print(f"loaded 3d MR images shape: {mr_images.shape}")
print(f"loaded 3d labels shape: {labels.shape}")

# test specific 3d cases only
print("\ntesting specific cases")
mr_images_specific, labels_specific = dataset.load_images_3D(
    case_ids=['042', '041'], normImage=True, orient=True)
print(f"specific cases MR images shape: {mr_images_specific.shape}")
print(f"specific cases labels shape: {labels_specific.shape}")

# test specific 3d week only
print("\ntesting specific week")
mr_images_week, labels_week = dataset.load_images_3D(
    week='Week0', normImage=True, orient=True)
print(f"Week0 MR images shape: {mr_images_week.shape}")
print(f"week0 labels shape: {labels_week.shape}")

# create train/test split for 3d data
print("\ntesting train/test split")
train_cases, test_cases = dataset.create_train_test_split(test_ratio=0.2)
print(f"training cases: {train_cases}")
print(f"test cases: {test_cases}")

# load training and test data
train_mr, train_labels = dataset.load_images_3D(
    case_ids=train_cases, normImage=True, orient=True)
test_mr, test_labels = dataset.load_images_3D(
    case_ids=test_cases, normImage=True, orient=True)

print(
    f"loaded {len(train_mr)} training 3D images and {len(test_mr)} test 3D images")
print(
    f"loaded {len(train_labels)} training 3D labels and {len(test_labels)} test 3D labels")

# verify training and test data are normalised
print(f"\nchecking training and test data are normalised")
print(f"training MR mean: {train_mr.mean():.6f}, std: {train_mr.std():.6f}")
print(f"test MR mean: {test_mr.mean():.6f}, std: {test_mr.std():.6f}")
