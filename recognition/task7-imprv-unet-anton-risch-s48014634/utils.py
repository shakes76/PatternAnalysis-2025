import torch
import numpy as np
from scipy.ndimage import rotate, zoom
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def calc_dice_score(pred, target, num_classes, epsilon=1e-8):
    """
    calc average dice score across all classes

    Args:
        pred: predicted labels (batch_size, h, w, d) - already argmax'd
        target: ground truth labels (batch_size, h, w, d)
        num_classes: number of classes
        epsilon: small value to avoid division by zero

    Returns:
        average dice score across all classes
    """
    dice_scores = []

    for class_idx in range(num_classes):
        pred_class = (pred == class_idx).float()
        target_class = (target == class_idx).float()

        intersection = torch.sum(pred_class * target_class)
        union = torch.sum(pred_class) + torch.sum(target_class)

        dice = (2.0 * intersection + epsilon) / (union + epsilon)
        dice_scores.append(dice)

    return torch.mean(torch.stack(dice_scores))


def augment_3d_volume(mr_volume: np.ndarray, label_volume: np.ndarray,
                      rotation_range: float = 15.0, scale_range: tuple = (0.9, 1.1),
                      gamma_range: tuple = (0.8, 1.2), flip_prob: float = 0.5,
                      apply_prob: float = 0.5) -> tuple:
    """
    apply 3D augmentation transforms to MR volume and corresponding labels

    based on suggestions created by ChatGPT for common medical image processing tasks 
    (irregular spacing, anisotropic resolution, etc.).

    Args:
        mr_volume: input MR image volume (H, W, D)
        label_volume: corresponding label volume (H, W, D)
        rotation_range: maximum rotation angle in degrees (±rotation_range)
        scale_range: tuple of (min_scale, max_scale) for uniform scaling
        gamma_range: tuple of (min_gamma, max_gamma) for gamma correction
        flip_prob: probability of applying left-right flip
        apply_prob: probability of applying any augmentation (default 0.5)

    Returns:
        tuple of (augmented_mr_volume, augmented_label_volume)
    """
    # decide whether to apply augmentation
    if np.random.random() > apply_prob:
        return mr_volume.copy(), label_volume.copy()

    mr_aug = mr_volume.copy()
    label_aug = label_volume.copy()

    # random 3D rotation (±rotation_range degrees around each axis)
    if np.random.random() < 0.5:  # 50% chance
        axes = [(0, 1), (0, 2), (1, 2)]  # rotation planes
        axis = axes[np.random.randint(0, 3)]
        angle = np.random.uniform(-rotation_range, rotation_range)

        # apply same rotation to both MR and labels
        # use order=0 for labels (nearest neighbor) to preserve label values
        mr_aug = rotate(mr_aug, angle, axes=axis, reshape=False,
                        order=1, mode='constant', cval=0)
        label_aug = rotate(label_aug, angle, axes=axis,
                           reshape=False, order=0, mode='constant', cval=0)

    # random 3D scaling (uniform scaling 0.9-1.1x)
    if np.random.random() < 0.5:  # 50% chance
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        zoom_factors = (scale_factor, scale_factor, scale_factor)

        # apply same scaling to both MR and labels
        mr_aug = zoom(mr_aug, zoom_factors, order=1, mode='constant', cval=0)
        label_aug = zoom(label_aug, zoom_factors,
                         order=0, mode='constant', cval=0)

        # crop or pad to original size
        H, W, D = mr_volume.shape
        H_aug, W_aug, D_aug = mr_aug.shape

        if H_aug > H or W_aug > W or D_aug > D:
            # crop to original size (center crop)
            start_h = (H_aug - H) // 2
            start_w = (W_aug - W) // 2
            start_d = (D_aug - D) // 2
            mr_aug = mr_aug[start_h:start_h+H,
                            start_w:start_w+W, start_d:start_d+D]
            label_aug = label_aug[start_h:start_h+H,
                                  start_w:start_w+W, start_d:start_d+D]
        else:
            # pad to original size (center pad)
            pad_h = (H - H_aug) // 2
            pad_w = (W - W_aug) // 2
            pad_d = (D - D_aug) // 2
            mr_aug = np.pad(mr_aug, ((pad_h, H-H_aug-pad_h), (pad_w, W-W_aug-pad_w), (pad_d, D-D_aug-pad_d)),
                            mode='constant', constant_values=0)
            label_aug = np.pad(label_aug, ((pad_h, H-H_aug-pad_h), (pad_w, W-W_aug-pad_w), (pad_d, D-D_aug-pad_d)),
                               mode='constant', constant_values=0)

    # random gamma correction (gamma sampled from [0.8, 1.2])
    if np.random.random() < 0.5:  # 50% chance
        gamma = np.random.uniform(gamma_range[0], gamma_range[1])
        # apply only to MR volume, not labels
        mr_min, mr_max = mr_aug.min(), mr_aug.max()
        if mr_max > mr_min:
            mr_aug = (mr_aug - mr_min) / (mr_max -
                                          mr_min)  # normalise to [0, 1]
            mr_aug = mr_aug ** gamma
            mr_aug = mr_aug * (mr_max - mr_min) + mr_min  # denormalise

    # random left-right flipping (flip along first spatial dimension)
    if np.random.random() < flip_prob:
        mr_aug = np.flip(mr_aug, axis=0)
        label_aug = np.flip(label_aug, axis=0)

    return mr_aug, label_aug


def calc_mean_surface_distance(pred, target, num_classes, spacing=(1.68, 1.68, 1.56)):
    """
    calc MSD between predicted and target segmentations

    Args:
        pred: predicted labels tensor or numpy array (h, w, d) or (batch, h, w, d)
        target: ground truth labels tensor or numpy array (h, w, d) or (batch, h, w, d)
        num_classes: number of classes
        spacing: voxel spacing in mm (dx, dy, dz) default from notes

    Returns:
        dict mapping class_name -> MSD value in mm
    """
    class_names = ['background', 'bladder',
                   'body', 'bone', 'rectum', 'prostate']
    msd_dict = {}

    # convert to numpy if tensor
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()

    # remove batch dimension if present (take first item)
    if pred.ndim == 4:
        pred = pred[0]
    if target.ndim == 4:
        target = target[0]

    for class_idx in range(num_classes):
        # create binary masks
        pred_mask = (pred == class_idx).astype(bool)
        target_mask = (target == class_idx).astype(bool)

        # check if masks are non-empty
        if not np.any(pred_mask) or not np.any(target_mask):
            msd_dict[class_names[class_idx]] = np.inf
            continue

        # extract surface points by erosion
        # surface = original mask - eroded mask
        pred_surface = pred_mask & ~binary_erosion(pred_mask)
        target_surface = target_mask & ~binary_erosion(target_mask)

        # check if surfaces exist
        if not np.any(pred_surface) or not np.any(target_surface):
            msd_dict[class_names[class_idx]] = np.inf
            continue

        # get coordinates of surface points
        pred_surface_coords = np.array(np.where(pred_surface)).T
        target_surface_coords = np.array(np.where(target_surface)).T

        # apply spacing to coordinates
        pred_surface_coords = pred_surface_coords * np.array(spacing)
        target_surface_coords = target_surface_coords * np.array(spacing)

        # use KDTree for efficient nearest neighbor search without building full distance matrix
        # build tree from target surface points
        target_tree = cKDTree(target_surface_coords)
        # query with pred surface points to find nearest target point for each pred point
        min_distances, _ = target_tree.query(pred_surface_coords, k=1)

        # mean surface distance
        msd = np.mean(min_distances)
        msd_dict[class_names[class_idx]] = float(msd)

    return msd_dict


def calc_hausdorff_distance(pred, target, num_classes, spacing=(1.68, 1.68, 1.56), percentile=95):
    """
    calc hausdorff distance between predicted and target segmentations

    Args:
        pred: predicted labels tensor or numpy array (h, w, d) or (batch, h, w, d)
        target: ground truth labels tensor or numpy array (h, w, d) or (batch, h, w, d)
        num_classes: number of classes
        spacing: voxel spacing in mm (dx, dy, dz) default from notes
        percentile: percentile for robust hausdorff distance (default 95)

    Returns:
        dict mapping class_name -> HD value in mm
    """
    class_names = ['background', 'bladder',
                   'body', 'bone', 'rectum', 'prostate']
    hd_dict = {}

    # convert to numpy if tensor
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()

    # remove batch dimension if present (take first item)
    if pred.ndim == 4:
        pred = pred[0]
    if target.ndim == 4:
        target = target[0]

    for class_idx in range(num_classes):
        # create binary masks
        pred_mask = (pred == class_idx)
        target_mask = (target == class_idx)

        # check if masks are non-empty
        if not np.any(pred_mask) or not np.any(target_mask):
            hd_dict[class_names[class_idx]] = np.inf
            continue

        # extract surface points by erosion (surface = mask & (not eroded_mask))
        pred_eroded = binary_erosion(pred_mask)
        target_eroded = binary_erosion(target_mask)
        pred_surface = np.logical_and(pred_mask, np.logical_not(pred_eroded))
        target_surface = np.logical_and(target_mask, np.logical_not(target_eroded))

        # check if surfaces exist
        if not np.any(pred_surface) or not np.any(target_surface):
            hd_dict[class_names[class_idx]] = np.inf
            continue

        # get coordinates of surface points
        pred_surface_coords = np.array(np.where(pred_surface)).T
        target_surface_coords = np.array(np.where(target_surface)).T

        # apply spacing to coordinates
        pred_surface_coords = pred_surface_coords * np.array(spacing)
        target_surface_coords = target_surface_coords * np.array(spacing)

        # use KDTree for efficient nearest neighbor search without building full distance matrix
        # forward: pred -> target
        target_tree = cKDTree(target_surface_coords)
        min_distances_forward, _ = target_tree.query(pred_surface_coords, k=1)
        hd_forward = np.percentile(min_distances_forward, percentile)

        # reverse: target -> pred
        pred_tree = cKDTree(pred_surface_coords)
        min_distances_reverse, _ = pred_tree.query(target_surface_coords, k=1)
        hd_reverse = np.percentile(min_distances_reverse, percentile)

        # symmetric hausdorff distance
        hd = max(hd_forward, hd_reverse)
        hd_dict[class_names[class_idx]] = float(hd)

    return hd_dict
