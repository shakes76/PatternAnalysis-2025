from dataset import Dataset

# temporary test script to check dataset is working

# initialise dataset
dataset = Dataset("data")

# get basic info
print(f"available cases: {dataset.get_case_ids()}")
print(f"weeks for Case_042: {dataset.get_weeks_for_case('042')}")

# # load all 2D data
# mr_images, labels = dataset.load_images_2D(normImage=True, categorical=True)

# # load specific 2D cases only
# mr_images, labels = dataset.load_images_2D(
#     case_ids=['042', '041'], normImage=True)

# # load specific 2D week only
# mr_images, labels = dataset.load_images_2D(week='Week0', normImage=True)

# load 3D data with orientation correction
mr_images, labels = dataset.load_images_3D(normImage=True, orient=True)

# create train/test split
train_cases, test_cases = dataset.create_train_test_split(test_ratio=0.2)
train_mr, train_labels = dataset.load_images_2D(
    case_ids=train_cases, normImage=True)
test_mr, test_labels = dataset.load_images_2D(
    case_ids=test_cases, normImage=True)

print(f"loaded {len(train_mr)} training images and {len(test_mr)} test images")
print(
    f"loaded {len(train_labels)} training labels and {len(test_labels)} test labels")
