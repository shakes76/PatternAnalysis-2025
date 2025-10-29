import numpy as np
import nibabel as nib
from tqdm import tqdm
import SimpleITK as sitk
import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional, Dict


class Dataset:
    def __init__(self, data_path: str):
        """
        initialise Dataset with path to data directory

        Args:
            data_path: path to the data directory containing semantic_MRs and semantic_labels folders
        """
        self.data_path = Path(data_path)
        self.mr_path = self.data_path / "semantic_MRs"
        self.labels_path = self.data_path / "semantic_labels"

        # validate path exists
        if not self.data_path.exists():
            raise ValueError(f"data path does not exist: {data_path}")
        if not self.mr_path.exists():
            raise ValueError(f"MR images path does not exist: {self.mr_path}")
        if not self.labels_path.exists():
            raise ValueError(f"labels path does not exist: {self.labels_path}")

        # discover available files
        self._discover_files()

    @staticmethod
    def _create_affine_from_sitk(sitk_image):
        """
        create affine matrix from SimpleITK image properties

        Args:
            sitk_image: SimpleITK Image object

        Returns:
            numpy.ndarray: 4x4 affine matrix
        """
        direction = np.array(sitk_image.GetDirection()).reshape(3, 3)
        spacing = np.array(sitk_image.GetSpacing())
        origin = np.array(sitk_image.GetOrigin())

        # create affine matrix
        affine = np.eye(4)
        affine[:3, :3] = direction * spacing
        affine[:3, 3] = origin

        return affine

    def _discover_files(self):
        """discover all available MR images and their corresponding labels"""
        # get all MR image files
        mr_files = list(self.mr_path.glob("*.nii.gz"))
        mr_files.sort()

        # get all label files
        label_files = list(self.labels_path.glob("*.nii.gz"))
        label_files.sort()

        # create mapping between MR images and labels
        self.image_pairs = []
        self.case_info = {}

        for mr_file in mr_files:
            # extract case info from filename: Case_XXX_WeekY_LFOV.nii.gz
            mr_name = mr_file.stem.replace('.nii', '')  # remove .nii.gz
            parts = mr_name.split('_')

            if len(parts) >= 4:
                case_id = parts[1]  # case_XXX
                week = parts[2]     # week_Y

                # find corresponding label file
                label_name = mr_name.replace('LFOV', 'SEMANTIC_LFOV')
                label_file = self.labels_path / f"{label_name}.nii.gz"

                if label_file.exists():
                    self.image_pairs.append((mr_file, label_file))

                    # store case information
                    if case_id not in self.case_info:
                        self.case_info[case_id] = []
                    self.case_info[case_id].append({
                        'week': week,
                        'mr_file': mr_file,
                        'label_file': label_file
                    })

        print(f"discovered {len(self.image_pairs)} image-label pairs")
        print(f"found {len(self.case_info)} unique cases")

    def get_case_ids(self) -> List[str]:
        """get list of all case IDs"""
        return list(self.case_info.keys())

    def get_weeks_for_case(self, case_id: str) -> List[str]:
        """get list of weeks available for a specific case"""
        if case_id not in self.case_info:
            raise ValueError(f"case '{case_id}' not found")
        return [info['week'] for info in self.case_info[case_id]]

    def get_files_for_case_week(self, case_id: str, week: str) -> Tuple[Path, Path]:
        """get MR and label files for a specific case and week"""
        if case_id not in self.case_info:
            raise ValueError(f"case '{case_id}' not found")

        for info in self.case_info[case_id]:
            if info['week'] == week:
                return info['mr_file'], info['label_file']

        raise ValueError(f"week '{week}' not found for case '{case_id}'")

    def get_all_pairs(self) -> List[Tuple[Path, Path]]:
        """get all MR-label file pairs"""
        return self.image_pairs.copy()

    def get_pairs_by_cases(self, case_ids: List[str]) -> List[Tuple[Path, Path]]:
        """get MR-label pairs for specific cases"""
        pairs = []
        for case_id in case_ids:
            if case_id in self.case_info:
                for info in self.case_info[case_id]:
                    pairs.append((info['mr_file'], info['label_file']))
        return pairs

    def get_pairs_by_week(self, week: str) -> List[Tuple[Path, Path]]:
        """get MR-label pairs for a specific week"""
        pairs = []
        for case_id, case_info in self.case_info.items():
            for info in case_info:
                if info['week'] == week:
                    pairs.append((info['mr_file'], info['label_file']))
        return pairs

    def load_images_2D(self, case_ids: Optional[List[str]] = None, week: Optional[str] = None,
                       normImage: bool = False, categorical: bool = False,
                       dtype=np.float32, getAffines: bool = False, early_stop: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        load 2D MR images and labels

        Args:
            case_ids: list of case IDs to load. if None, loads all cases
            week: specific week to load. if None, loads all weeks
            normImage: whether to normalize images
            categorical: whether to convert labels to categorical format
            dtype: data type for the arrays
            getAffines: whether to return affine matrices
            early_stop: whether to stop loading early for testing

        Returns:
            tuple of (images, labels) or (images, labels, affines) if getAffines is True
        """
        if case_ids is not None and week is not None:
            pairs = []
            for case_id in case_ids:
                try:
                    mr_file, label_file = self.get_files_for_case_week(
                        case_id, week)
                    pairs.append((mr_file, label_file))
                except ValueError:
                    continue
        elif case_ids is not None:
            pairs = self.get_pairs_by_cases(case_ids)
        elif week is not None:
            pairs = self.get_pairs_by_week(week)
        else:
            pairs = self.get_all_pairs()

        if not pairs:
            raise ValueError(
                "No valid image pairs found for the given criteria")

        # separate MR and label files
        mr_files = [pair[0] for pair in pairs]
        label_files = [pair[1] for pair in pairs]

        # load MR images
        mr_images = self.load_data_2D(mr_files, normImage=normImage, categorical=False,
                                      dtype=dtype, getAffines=getAffines, early_stop=early_stop)

        # load labels
        label_images = self.load_data_2D(label_files, normImage=False, categorical=categorical,
                                         dtype=np.uint8 if categorical else dtype,
                                         getAffines=getAffines, early_stop=early_stop)

        if getAffines:
            # images, labels, affines
            return mr_images[0], label_images[0], mr_images[1]
        else:
            return mr_images, label_images

    def load_images_3D(self, case_ids: Optional[List[str]] = None, week: Optional[str] = None,
                       normImage: bool = False, categorical: bool = False,
                       dtype=np.float32, getAffines: bool = False, orient: bool = False,
                       early_stop: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        load 3D MR images and labels

        Args:
            case_ids: list of case IDs to load. if None, loads all cases
            week: specific week to load. if None, loads all weeks
            normImage: whether to normalize images
            categorical: whether to convert labels to categorical format
            dtype: data type for the arrays
            getAffines: whether to return affine matrices
            orient: whether to apply orientation correction
            early_stop: whether to stop loading early for testing

        Returns:
            tuple of (images, labels) or (images, labels, affines) if getAffines is True
        """
        if case_ids is not None and week is not None:
            pairs = []
            for case_id in case_ids:
                try:
                    mr_file, label_file = self.get_files_for_case_week(
                        case_id, week)
                    pairs.append((mr_file, label_file))
                except ValueError:
                    continue
        elif case_ids is not None:
            pairs = self.get_pairs_by_cases(case_ids)
        elif week is not None:
            pairs = self.get_pairs_by_week(week)
        else:
            pairs = self.get_all_pairs()

        if not pairs:
            raise ValueError(
                "No valid image pairs found for the given criteria")

        # separate MR and label files
        mr_files = [pair[0] for pair in pairs]
        label_files = [pair[1] for pair in pairs]

        # load MR images
        mr_images = self.load_data_3D(mr_files, normImage=normImage, categorical=False,
                                      dtype=dtype, getAffines=getAffines, orient=orient,
                                      early_stop=early_stop)

        # load labels
        label_images = self.load_data_3D(label_files, normImage=False, categorical=categorical,
                                         dtype=np.uint8 if categorical else dtype,
                                         getAffines=getAffines, orient=orient, early_stop=early_stop)

        if getAffines:
            # images, labels, affines
            return mr_images[0], label_images[0], mr_images[1]
        else:
            return mr_images, label_images

    def create_train_test_split(self, test_cases: Optional[List[str]] = None,
                                test_ratio: float = 0.2, random_seed: int = 420) -> Tuple[List[str], List[str]]:
        """
        create train/test split based on cases

        Args:
            test_cases: specific cases to use for testing. if None, randomly selects cases
            test_ratio: ratio of cases to use for testing (ignored if test_cases is provided)
            random_seed: random seed for reproducible splits

        Returns:
            tuple of (train_cases, test_cases)
        """
        all_cases = self.get_case_ids()

        if test_cases is not None:
            train_cases = [
                case for case in all_cases if case not in test_cases]
            return train_cases, test_cases
        else:
            np.random.seed(random_seed)
            n_test = int(len(all_cases) * test_ratio)
            test_cases = np.random.choice(
                all_cases, size=n_test, replace=False).tolist()
            train_cases = [
                case for case in all_cases if case not in test_cases]
            return train_cases, test_cases

    @staticmethod
    def to_channels(arr: np.ndarray, dtype=np.uint8) -> np.ndarray:
        """
        Convert a 2D array to a 3D array with channels.

        Args:
            arr: The 2D array to convert.
            dtype: The dtype of the resulting array.

        Returns:
            The 3D array with channels.

        Example:
            >>> arr = np.array([[0, 1, 2], [0, 1, 2]])
            >>> to_channels(arr)
            array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]]])
        """
        channels = np.unique(arr)
        res = np.zeros(arr.shape + (len(channels),), dtype=dtype)
        for c in channels:
            c = int(c)
            res[..., c:c+1][arr == c] = 1

        return res

    # load medical image functions

    @classmethod
    def load_data_2D(cls, imageNames, normImage=False, categorical=False, dtype=np.float32, getAffines=False, early_stop=False):
        '''
        load medical image data from names , cases list provided into a list for each

        this function pre - allocates 4 D arrays for conv2d to avoid excessive memory usage

        normImage : bool ( normalise the image 0.0 -1.0)
        early_stop : stop loading pre - maturely , leaves arrays mostly empty , for quick loading and testing scripts
        '''
        affines = []

        # get fixed size
        num = len(imageNames)
        first_case = nib.load(imageNames[0]).get_fdata(
            caching='unchanged')
        if len(first_case.shape) == 3:
            first_case = first_case[:, :, 0]  # sometimes extra dims, remove

        if categorical:
            first_case = cls.to_channels(first_case, dtype=dtype)
            rows, cols, channels = first_case.shape
            images = np.zeros((num, rows, cols, channels), dtype=dtype)
        else:
            rows, cols = first_case.shape
            images = np.zeros((num, rows, cols), dtype=dtype)

        for i, inName in enumerate(tqdm(imageNames)):
            niftiImage: nib.Nifti1Image = nib.load(inName)
            inImage: np.ndarray = niftiImage.get_fdata(
                caching='unchanged')  # read disk only
            affine: np.ndarray = niftiImage.affine

            if len(inImage.shape) == 3:
                # sometimes extra dims in HipMRI_study data
                inImage = inImage[:, :, 0]

            inImage = inImage.astype(dtype)
            if normImage:
                # inImage = inImage / np.linalg.norm(inImage)
                # inImage = 255. * inImage / inImage.max()
                inImage = (inImage - inImage.mean()) / inImage.std()
            if categorical:
                inImage = cls.to_channels(inImage, dtype=dtype)
                images[i, :, :, :] = inImage
            else:
                images[i, :, :] = inImage

            affines.append(affine)
            if i > 20 and early_stop:
                break

        if getAffines:
            return images, affines
        else:
            return images

    def load_data_3D(self, imageNames, normImage=False, categorical=False, dtype=np.float32,
                     getAffines=False, orient=False, early_stop=False):
        '''
        Load medical image data from names , cases list provided into a list for each .
        This function pre - allocates 5 D arrays for conv3d to avoid excessive memory usage .
        normImage : bool ( normalise the image 0.0 -1.0)
        orient : Apply orientation and resample image ? Good for images with large slice thickness or anisotropic resolution
        dtype : Type of the data . If dtype = np .uint8 , it is assumed that the data is labels
        early_stop : Stop loading pre - maturely ? Leaves arrays mostly empty , for quick loading and testing scripts .
        '''
        affines = []

        # interp = 'continuous'
        interp = 'linear'
        if dtype == np.uint8:  # assume labels
            interp = 'nearest'

        # get fixed size
        num = len(imageNames)
        niftiImage = nib.load(imageNames[0])
        if orient:
            # convert nibabel image to simpleitk for orientation
            sitk_image = sitk.GetImageFromArray(niftiImage.get_fdata())
            sitk_image.SetSpacing(
                list(map(float, niftiImage.header.get_zooms())))
            sitk_image.SetOrigin(niftiImage.affine[:3, 3])
            sitk_image.SetDirection(niftiImage.affine[:3, :3].flatten())

            # apply orientation (RAS+ orientation)
            orient_filter = sitk.DICOMOrientImageFilter()
            orient_filter.SetDesiredCoordinateOrientation('RAS')
            sitk_image = orient_filter.Execute(sitk_image)

            # create affine matrix from simpleitk image properties
            affine = self._create_affine_from_sitk(sitk_image)

            niftiImage = nib.Nifti1Image(
                sitk.GetArrayFromImage(sitk_image), affine)
            # testResultName = "oriented.nii.gz "
            # niftiImage.to_filename (testResultName)
        first_case = niftiImage.get_fdata(caching='unchanged')
        if len(first_case.shape) == 4:
            # sometimes extra dims , remove
            first_case = first_case[:, :, :, 0]
        if categorical:
            first_case = self.to_channels(first_case, dtype=dtype)
            rows, cols, depth, channels = first_case.shape
            images = np.zeros(
                (num, rows, cols, depth, channels), dtype=dtype)
        else:
            rows, cols, depth = first_case.shape
            images = np.zeros((num, rows, cols, depth), dtype=dtype)

        for i, inName in enumerate(tqdm(imageNames)):
            niftiImage = nib.load(inName)
            if orient:
                # convert nibabel image to simpleitk for orientation
                sitk_image = sitk.GetImageFromArray(niftiImage.get_fdata())
                sitk_image.SetSpacing(
                    list(map(float, niftiImage.header.get_zooms())))
                sitk_image.SetOrigin(niftiImage.affine[:3, 3])
                sitk_image.SetDirection(niftiImage.affine[:3, :3].flatten())

                # apply orientation (RAS+ orientation)
                orient_filter = sitk.DICOMOrientImageFilter()
                orient_filter.SetDesiredCoordinateOrientation('RAS')
                sitk_image = orient_filter.Execute(sitk_image)

                # create affine matrix from simpleitk image properties
                affine = self._create_affine_from_sitk(sitk_image)

                niftiImage = nib.Nifti1Image(
                    sitk.GetArrayFromImage(sitk_image), affine)
            # read disk only
            inImage = niftiImage.get_fdata(caching='unchanged')
            affine = niftiImage.affine
            if len(inImage.shape) == 4:
                # sometimes extra dims in HipMRI_study data
                inImage = inImage[:, :, :, 0]

            inImage = inImage[:, :, :depth]  # clip slices
            inImage = inImage.astype(dtype)
            if normImage:
                # inImage = inImage / np.linalg.norm(inImage)
                # inImage = 255. * inImage / inImage.max()
                inImage = (inImage - inImage.mean()) / inImage.std()
            if categorical:
                inImage = self.to_channels(inImage, dtype=dtype)
                # images[i, :, :, :, :] = inImage
                images[i, :inImage.shape[0], :inImage.shape[1],
                       # with pad
                       :inImage.shape[2], :inImage.shape[3]] = inImage
            else:
                # images[i, :, :, :] = inImage
                images[i, :inImage.shape[0], :inImage.shape[1],
                       :inImage.shape[2]] = inImage  # with pad

            affines.append(affine)
            if i > 20 and early_stop:
                break

        if getAffines:
            return images, affines
        else:
            return images
