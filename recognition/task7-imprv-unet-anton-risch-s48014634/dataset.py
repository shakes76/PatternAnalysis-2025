import numpy as np
import nibabel as nib
from tqdm import tqdm
import SimpleITK as sitk


class Dataset:
    def __init__(self, data_path: str):
        self.data_path = data_path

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
        Load medical image data from names , cases list provided into a list for each .

        This function pre - allocates 4 D arrays for conv2d to avoid excessive memory usage .

        normImage : bool ( normalise the image 0.0 -1.0)
        early_stop : Stop loading pre - maturely , leaves arrays mostly empty , for quick loading and testing scripts .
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
            sitk_image.SetSpacing(niftiImage.header.get_zooms())
            sitk_image.SetOrigin(niftiImage.affine[:3, 3])
            sitk_image.SetDirection(niftiImage.affine[:3, :3].flatten())

            # apply orientation (RAS+ orientation)
            orient_filter = sitk.OrientImageFilter()
            orient_filter.SetDesiredCoordinateOrientation(sitk.sitkRAS)
            sitk_image = orient_filter.Execute(sitk_image)

            # convert back to nibabel format
            niftiImage = nib.Nifti1Image(sitk.GetArrayFromImage(sitk_image),
                                         sitk_image.GetOrigin(),
                                         sitk_image.GetSpacing())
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
                sitk_image.SetSpacing(niftiImage.header.get_zooms())
                sitk_image.SetOrigin(niftiImage.affine[:3, 3])
                sitk_image.SetDirection(niftiImage.affine[:3, :3].flatten())

                # apply orientation (RAS+ orientation)
                orient_filter = sitk.OrientImageFilter()
                orient_filter.SetDesiredCoordinateOrientation(sitk.sitkRAS)
                sitk_image = orient_filter.Execute(sitk_image)

                # convert back to nibabel format
                niftiImage = nib.Nifti1Image(sitk.GetArrayFromImage(sitk_image),
                                             sitk_image.GetOrigin(),
                                             sitk_image.GetSpacing())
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
