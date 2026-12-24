import os
import hashlib
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
if __package__:
    from .split_data import SEMANTIC_PREFIX, SIZE, YOLOP
    from .pseudo_supervision import resolve_pseudo_weight, yolop_exclusions
    from .semantic_supervision import DEFAULT_SEMANTIC_WEIGHT, validate_semantic_weight
else:
    from split_data import SEMANTIC_PREFIX, SIZE, YOLOP
    from pseudo_supervision import resolve_pseudo_weight, yolop_exclusions
    from semantic_supervision import DEFAULT_SEMANTIC_WEIGHT, validate_semantic_weight

# Skip albumentations' online version check: on Windows every DataLoader worker re-imports this module
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# Fallback block to safely import albumentations
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False

# Parallelism comes from DataLoader workers; OpenCV's own thread pool per worker only adds memory and contention
cv2.setNumThreads(0)


# LF4 review of g3_lane_v1. These BDD frames still supervise road and ego.
LF4_LANE_EXCLUSIONS = frozenset({
    "bdd100k_2eb775ea-4149895d.png",
    "bdd100k_3e6c7988-fc7228c7.png",
    "bdd100k_70645727-d7bf9a15.png",
    "bdd100k_75cdb8c0-08de301f.png",
    "bdd100k_94bd6fb3-313c940f.png",
    "bdd100k_9aae6ee4-72a0a5a8.png",
})


def validation_transform(image_size=SIZE, *, base=False):
    """Transform RGB images and any accompanying masks for evaluation or inference."""
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations is required for validation and inference")
    width, height = image_size
    mean, std = ((0, 0, 0), (1, 1, 1)) if base else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return A.Compose([
        A.Resize(height, width, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], additional_targets={"drivable": "mask", "lanes": "mask", "ego": "mask"})


class TwinLiteNetDataset(Dataset):
    """
    Custom PyTorch Dataset for TwinLiteNet.
    Reads images, drivable area masks, and lane masks.
    Applies real-time spatial and pixel-level augmentations.
    """
    # Ignore value in tensors for void pixels, unsupported heads and uncertain pseudo labels.
    LANE_IGNORE = 255

    def __init__(self, data_dir, image_size=SIZE, is_train=True, transform=None,
                 with_ego=False, geometric_aug=False, pseudo_lanes=False, pseudo_weight=None,
                 pseudo_dir_name="masks_lanes_pseudo", *, bdd_lane_root=None, validation_hashes=None):
        """
        Args:
            data_dir (str): Path to either 'data/processed/g3/train' or 'data/processed/g3/val'
            image_size (tuple): Format (width, height) to resize inputs
            is_train (bool): Active state for training augmentations
            transform (albumentations.Compose): Custom transforms to apply
            with_ego (bool): Also return the ego-lane mask from masks_ego/ (built by make_ego_masks.py)
            geometric_aug (bool): Add random scale/shift/rotate (like the base paper's random_perspective)
            pseudo_lanes (bool): Supervise IDD lanes with teacher pseudo labels from masks_lanes_pseudo/
                (built by make_pseudo_lanes.py); uncertain pixels become LANE_IGNORE
            pseudo_weight (float): per-image lane weight (YOLOP 0.25, self-training 0.5, zero disables)
            pseudo_dir_name (str): folder of pseudo labels inside data_dir (masks_lanes_pseudo = self-training,
                masks_lanes_pseudo_yolop = YOLOP + OpenCV teacher)
            bdd_lane_root: Optional LF2 mask root. LF4 exclusions apply to LF2 training only.
                The default retains the original g3 labels.
            validation_hashes: Optional g3 manifest hashes by filename for standalone scoring.
        """
        self.data_dir = data_dir
        self.validation_hashes = validation_hashes
        self.image_size = image_size
        self.is_train = is_train
        self.with_ego = with_ego
        self.geometric_aug = geometric_aug

        # Define paths to files
        self.img_dir = os.path.join(data_dir, "images")
        self.drivable_dir = os.path.join(data_dir, "masks_drivable")
        self.lanes_dir = os.path.join(data_dir, "masks_lanes")
        self.ego_dir = os.path.join(data_dir, "masks_ego")
        if with_ego and not os.path.isdir(self.ego_dir):
            raise FileNotFoundError(f"'{self.ego_dir}' not found; run twin/src/utils/make_ego_masks.py first")
        if pseudo_lanes and not is_train:
            raise ValueError("Pseudo labels are training-only")
        if os.path.basename(os.path.normpath(pseudo_dir_name)).casefold() == YOLOP.casefold():
            pseudo_dir_name = YOLOP
        self.pseudo_weight = resolve_pseudo_weight(pseudo_weight, pseudo_dir_name)
        self.pseudo_lanes = pseudo_lanes and self.pseudo_weight > 0
        self.yolop_lanes = self.pseudo_lanes and pseudo_dir_name == YOLOP
        self.lane_exclusions = yolop_exclusions() if self.yolop_lanes else frozenset()
        self.pseudo_dir = os.path.join(data_dir, pseudo_dir_name)
        if self.pseudo_lanes and not os.path.isdir(self.pseudo_dir):
            raise FileNotFoundError(f"'{self.pseudo_dir}' not found; run make_pseudo_lanes.py or make_yolop_lanes.py first")
        
        # Load and align all filenames
        self.filenames = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.bdd_lanes = {}
        self.bdd_lane_exclusions = frozenset()
        if bdd_lane_root is not None:
            if __package__:
                from .prepare_lane_masks import lane_index
            else:
                from prepare_lane_masks import lane_index
            self.bdd_lanes = lane_index(data_dir, bdd_lane_root, self.filenames)
            if is_train and os.path.basename(os.path.normpath(data_dir)) == "train":
                self.bdd_lane_exclusions = LF4_LANE_EXCLUSIONS.intersection(self.bdd_lanes)
        
        # Fallback to default augmentations if none provided
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms()

    def _get_default_transforms(self):
        """Defines basic resizing, weather simulation, and tensor conversion."""
        if not ALBUMENTATIONS_AVAILABLE:
            # The manual fallback skips ImageNet normalisation, which infer.py always applies,
            # so training without albumentations would silently mismatch inference.
            raise ImportError("albumentations is required for TwinLiteNetDataset (pip install albumentations)")
            
        height, width = self.image_size[1], self.image_size[0]
        targets = {'drivable': 'mask', 'lanes': 'mask', 'ego': 'mask'}

        if self.is_train:
            # Geometric variety: the same affine warp is applied to the image and every mask
            # Padding has no annotation. Nearest-neighbour preserves 0/1/ignore.
            geometric = [A.Affine(scale=(0.75, 1.25), translate_percent=(-0.1, 0.1), rotate=(-10, 10),
                                  border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=self.LANE_IGNORE, p=0.5)] \
                if self.geometric_aug else []
            # Training augmentations simulating rain, lens flare, and camera noise
            return A.Compose([
                A.Resize(height, width),
                *geometric,
                # Environmental/sensor noise simulation
                A.OneOf([
                    A.RandomRain(rain_type="heavy", brightness_coefficient=0.8, p=0.3),
                    # src_radius 200 (default 400 is tuned for larger frames and costs ~140 ms/img at 640x360)
                    A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=200, p=0.3),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3)
                ], p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HorizontalFlip(p=0.5),
                # Standard normalization (ImageNet distribution)
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ], additional_targets=targets)
        return validation_transform(self.image_size)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        
        # Construct absolute file paths
        img_path = os.path.join(self.img_dir, filename)
        drivable_path = os.path.join(self.drivable_dir, filename)
        lanes_path = os.path.join(self.lanes_dir, filename)
        
        # Load image as RGB (OpenCV reads BGR by default, swap channels)
        image = cv2.imread(img_path)
        if self.validation_hashes is not None:
            expected_hashes = self.validation_hashes[filename]
            if image is None or hashlib.sha256(image).hexdigest() != expected_hashes[0]:
                raise ValueError(f"Missing or altered validation image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load masks in grayscale (0 to 255)
        # Note: In case masks are saved with different extensions, look for matching filename stem
        drivable_mask = cv2.imread(drivable_path, cv2.IMREAD_GRAYSCALE)
        if filename in self.bdd_lanes:
            path, expected = self.bdd_lanes[filename]
            lanes_mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if (lanes_mask is None or lanes_mask.shape != SIZE[::-1] or lanes_mask.dtype != np.uint8
                    or hashlib.sha256(lanes_mask).hexdigest() != expected):
                raise ValueError(f"Missing or altered LF2 lane mask: {path}")
        else:
            lanes_mask = cv2.imread(lanes_path, cv2.IMREAD_GRAYSCALE)
        if self.validation_hashes is not None:
            if drivable_mask is None or hashlib.sha256(drivable_mask).hexdigest() != expected_hashes[1]:
                raise ValueError(f"Missing or altered validation road mask: {drivable_path}")
            if filename not in self.bdd_lanes and (
                    lanes_mask is None or hashlib.sha256(lanes_mask).hexdigest() != expected_hashes[2]):
                raise ValueError(f"Missing or altered g3 lane mask: {lanes_path}")
        
        semantic = filename.startswith(SEMANTIC_PREFIX)
        is_idd = filename.startswith("idd_lite_")
        if semantic or is_idd:
            # Class-ID datasets store void as 128 on disk, and road as 255.
            drivable_mask = np.where(drivable_mask == 128, self.LANE_IGNORE,
                                     drivable_mask == 255).astype(np.uint8)
        else:
            _, drivable_mask = cv2.threshold(drivable_mask, 127, 1, cv2.THRESH_BINARY)
        _, lanes_mask = cv2.threshold(lanes_mask, 127, 1, cv2.THRESH_BINARY)
        if semantic or is_idd:
            lanes_mask.fill(self.LANE_IGNORE)
        lane_weight = 0.0 if is_idd or semantic else 1.0

        # IDD frames with teacher pseudo labels: confident lane / not-lane pixels supervise at reduced weight,
        # uncertain pixels are ignored by the loss
        if self.pseudo_lanes and is_idd and filename not in self.lane_exclusions:
            pseudo = cv2.imread(os.path.join(self.pseudo_dir, filename), cv2.IMREAD_GRAYSCALE)
            if pseudo is None:
                raise ValueError(f"Missing pseudo label for {filename}")
            lanes_mask = np.where(pseudo == 255, 1, np.where(pseudo == 0, 0, self.LANE_IGNORE)).astype(np.uint8)
            # Keep the original teacher files intact. Void carries no supervision.
            lanes_mask[drivable_mask == self.LANE_IGNORE] = self.LANE_IGNORE
            if np.any(lanes_mask != self.LANE_IGNORE):
                lane_weight = self.pseudo_weight

        # Apply transforms safely
        ego_tensor = None
        if self.transform:
            masks = {'drivable': drivable_mask, 'lanes': lanes_mask}
            if self.with_ego:
                ego_mask = cv2.imread(os.path.join(self.ego_dir, filename), cv2.IMREAD_GRAYSCALE)
                if self.validation_hashes is not None and (
                        ego_mask is None or hashlib.sha256(ego_mask).hexdigest() != expected_hashes[3]):
                    raise ValueError(f"Missing or altered validation ego mask: {filename}")
                _, masks['ego'] = cv2.threshold(ego_mask, 127, 1, cv2.THRESH_BINARY)
            augmented = self.transform(image=image, **masks)
            image_tensor = augmented['image']
            drivable_tensor = augmented['drivable'].long()
            lanes_tensor = augmented['lanes'].long()
            if self.with_ego:
                ego_tensor = augmented['ego'].long()
                if is_idd or semantic:
                    # Only full BDD examples carry own-lane supervision.
                    ego_tensor = torch.full_like(ego_tensor, self.LANE_IGNORE)
        else:
            # Basic fallback if Albumentations is not installed
            # Resize manually
            h, w = self.image_size[1], self.image_size[0]
            image = cv2.resize(image, (w, h))
            drivable_mask = cv2.resize(drivable_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            lanes_mask = cv2.resize(lanes_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # Simple conversion to PyTorch Tensors
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            drivable_tensor = torch.from_numpy(drivable_mask).long()
            lanes_tensor = torch.from_numpy(lanes_mask).long()

        # Apply LF4 after decoding, integrity checks and transforms, including any padding.
        # YOLOP background is unreliable once the last visible lane leaves the crop.
        empty_yolop = self.yolop_lanes and is_idd and lane_weight > 0 and not (lanes_tensor == 1).any()
        if filename in self.bdd_lane_exclusions or empty_yolop:
            lanes_tensor = torch.full_like(lanes_tensor, self.LANE_IGNORE)
            lane_weight = 0.0

        lane_valid_tensor = torch.tensor(lane_weight, dtype=torch.float32)
        sample = (image_tensor, drivable_tensor, lanes_tensor, lane_valid_tensor)
        return (*sample, ego_tensor) if ego_tensor is not None else sample


class TwinDriveTrainingDataset(TwinLiteNetDataset):
    """Pair the usual sample with a road weight without changing evaluation batches."""

    def __init__(self, data_dir, *, semantic_weight=DEFAULT_SEMANTIC_WEIGHT, seed=42, **kwargs):
        self.seed = seed
        self.semantic_weight = validate_semantic_weight(semantic_weight)
        super().__init__(data_dir, is_train=True, **kwargs)
        if self.semantic_weight == 0:
            # Filter before subsetting, shuffling and augmentation, including for BatchNorm.
            self.filenames = [f for f in self.filenames if not f.startswith(SEMANTIC_PREFIX)]

    def __getitem__(self, idx):
        # Workers receive the epoch with the index, even with persistent workers
        # and prefetch. Never depend on how many items a given worker consumed.
        epoch, idx = idx if isinstance(idx, tuple) else (0, idx)
        if hasattr(self.transform, "set_random_seed"):
            key = f"{self.seed}/{epoch}/{idx}/{self.filenames[idx]}".encode()
            seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
            # Compose.set_random_seed propagates the same seed to every child.
            # Give independent transforms separate streams to avoid correlated gates.
            for i, transform in enumerate(getattr(self.transform, "transforms", [self.transform])):
                transform.set_random_seed(seed + i)
        weight = self.semantic_weight if self.filenames[idx].startswith(SEMANTIC_PREFIX) else 1.0
        return super().__getitem__(idx), torch.tensor(weight, dtype=torch.float32)


def generate_mock_driving_data(target_dir, count=10, image_size=(1280, 720)):
    """
    Programmatically creates mock synthetic driving scenes with road polygons and lane lines.
    Ensures complete project compilation and sanity checks can run offline without raw datasets.
    """
    print(f"\nGenerating {count} mock structured driving frames inside: {target_dir}")
    
    img_dir = os.path.join(target_dir, "images")
    drivable_dir = os.path.join(target_dir, "masks_drivable")
    lanes_dir = os.path.join(target_dir, "masks_lanes")
    
    # Create target paths if they are missing
    for d in [img_dir, drivable_dir, lanes_dir]:
        os.makedirs(d, exist_ok=True)
        
    width, height = image_size
    
    for i in range(count):
        # 1. Create Mock Camera Frame (Gradient representing road surface & sky)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Sky: Fill top half with light blue gradient
        frame[0:height//2, :] = [210, 180, 140] # BGR sky blueish-grey
        # Ground: Fill bottom half with charcoal gray
        frame[height//2:, :] = [60, 60, 60]
        
        # 2. Build Drivable Area polygon mask (Perspective trapezoid from bottom to center)
        road_mask = np.zeros((height, width), dtype=np.uint8)
        road_pts = np.array([
            [width * 0.1, height],         # Bottom-Left
            [width * 0.45, height * 0.55], # Top-Left Horizon
            [width * 0.55, height * 0.55], # Top-Right Horizon
            [width * 0.9, height]          # Bottom-Right
        ], dtype=np.int32)
        cv2.fillPoly(road_mask, [road_pts], 255)
        
        # Draw the road polygon on the raw frame to simulate visual layout
        cv2.fillPoly(frame, [road_pts], [80, 80, 80])
        
        # 3. Build Lane lines masks (Two diagonal perspective lines)
        lane_mask = np.zeros((height, width), dtype=np.uint8)
        # Left Lane Line
        cv2.line(lane_mask, (int(width * 0.25), height), (int(width * 0.47), int(height * 0.55)), 255, thickness=12)
        # Right Lane Line
        cv2.line(lane_mask, (int(width * 0.75), height), (int(width * 0.53), int(height * 0.55)), 255, thickness=12)
        
        # Overlay lanes visually onto RGB frame in yellow
        cv2.line(frame, (int(width * 0.25), height), (int(width * 0.47), int(height * 0.55)), (0, 255, 255), thickness=10)
        cv2.line(frame, (int(width * 0.75), height), (int(width * 0.53), int(height * 0.55)), (0, 255, 255), thickness=10)
        
        # Add random shapes (Noise to simulate trees/surroundings)
        cv2.circle(frame, (int(width * 0.15), int(height * 0.3)), 40, (30, 120, 30), -1)
        cv2.circle(frame, (int(width * 0.85), int(height * 0.3)), 50, (40, 110, 20), -1)
        
        # Save output images
        filename = f"frame_{i:04d}.png"
        cv2.imwrite(os.path.join(img_dir, filename), frame)
        cv2.imwrite(os.path.join(drivable_dir, filename), road_mask)
        cv2.imwrite(os.path.join(lanes_dir, filename), lane_mask)

if __name__ == "__main__":
    print("=" * 60)
    print("            TWINLITENET DATALOADER INTEGRITY TEST")
    print("=" * 60)
    
    # Generate mock training and validation datasets programmatically
    # generate_mock_driving_data("data/processed/g3/train", count=10)
    # generate_mock_driving_data("data/processed/g3/val", count=4)
    
    # Initialize PyTorch dataset pipelines
    print("\nInitializing PyTorch datasets...")
    train_dataset = TwinLiteNetDataset(data_dir="data/processed/g3/train", image_size=(640, 360), is_train=True)
    val_dataset = TwinLiteNetDataset(data_dir="data/processed/g3/val", image_size=(640, 360), is_train=False)
    
    print(f"Verified Real Training Samples   : {len(train_dataset)}")
    print(f"Verified Real Validation Samples : {len(val_dataset)}")
    
    # Initialize DataLoader
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    
    # Extract batches until active lane markings are found
    print("\nScanning batches to verify active lane annotations...")
    found_lanes = False
    
    for images, drivable_masks, lane_masks, lane_valids in train_loader:
        if 1 in torch.unique(lane_masks).tolist():
            found_lanes = True
            print("\n" + "-" * 40)
            print("Batch Processing Verification: SUCCESS!")
            print("-" * 40)
            print(f"Image Batch Tensor Shape (Batch, Channels, Height, Width): {images.shape}")
            print(f"Drivable Area Mask Batch Shape (Batch, Height, Width)      : {drivable_masks.shape}")
            print(f"Lane Lines Mask Batch Shape (Batch, Height, Width)         : {lane_masks.shape}")
            print(f"Domain Flags Batch Shape (Batch)                           : {lane_valids.shape}")
            print(f"Images Value Range (Min / Max)                             : {images.min():.4f} / {images.max():.4f}")
            print(f"Drivable Mask Classes Present                              : {torch.unique(drivable_masks).tolist()}")
            print(f"Lane Mask Classes Present                                  : {torch.unique(lane_masks).tolist()}")
            print(f"Domain Flags Present in Batch                              : {torch.unique(lane_valids).tolist()}")
            break
            
    if not found_lanes:
        print("\n[Warning]: Sampled batches contained only unstriped roads.")
        
    print("=" * 60)
