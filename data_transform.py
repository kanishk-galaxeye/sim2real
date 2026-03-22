import torch 
from torchvision import transforms
# from torchvision.datasets import ImageFolder
import numpy as np 
from PIL import Image
from torchvision.transforms import functional as F 
from torchvision.datasets import ImageFolder
from PIL import ImageOps
import tifffile
from PIL import Image
import cv2
import ipdb


## Data Transfrom 

'''

This file is to apply functions directly to the DataLaoder mainly for Real images 
Contains function to do precentile Normalization, Offset Crop, Loading Uint16 images



'''

class RayleighMatchTensor(object):

    """
    Pytorch Transform to apply Rayleigh Matching to a 3 channel tensor
    by treating all pixels as a single distribution
    
    """

    def __init__(self, sigma = 0.1):
        self.sigma = sigma

    def __call__(self, tensor):
        if tensor.shape[0] != 3:
            raise ValueError(f"Expected 3 channels, but got {tensor.shape[0]}, channels")
        

        img_np = tensor.numpy().astype(np.float32)
        flat = img_np.ravel()
        sorted_vals = np.sort(flat)
        cdf_vals = np.linspace(0,1, len(sorted_vals), endpoint=False)
        quantiles = np.interp(flat, sorted_vals, cdf_vals)

        out = self.sigma*np.sqrt(-2*np.log(1-quantiles+1e-10))

        out = out.reshape(img_np.shape)
        return torch.from_numpy(out).float()
    

class PercentileNormalize(object):
    """
    Normalizes a tensor based on the min/max values found at specified percentiles.
    This is robust against outliers in the pixel data.
    
    The input tensor should be (C, H, W) and contain float values (e.g., post-ToTensor).
    """
    def __init__(self, p_min: float = 1.0, p_max: float = 99.0):
        """
        Args:
            p_min (float): The lower percentile to use for the minimum value.
            p_max (float): The upper percentile to use for the maximum value.
        """
        if not (0 <= p_min < p_max <= 100):
            raise ValueError("p_min and p_max must be between 0 and 100, and p_min < p_max.")
            
        self.p_min = p_min
        self.p_max = p_max

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # 1. Convert C x H x W tensor to a flattened NumPy array
        # We perform calculations on NumPy because it has efficient percentile calculation.
        flat_np = tensor.numpy().ravel()
        
        # 2. Find the min and max values based on the specified percentiles
        # We calculate over the entire image (all channels/pixels)
        v_min = np.percentile(flat_np, self.p_min)
        v_max = np.percentile(flat_np, self.p_max)
        
        # Ensure v_min is strictly less than v_max to prevent division by zero
        if v_max <= v_min:
            # If the range is zero (e.g., a constant-color image), return zeros or handle as needed
            return torch.zeros_like(tensor)
            
        # 3. Apply normalization: Clip values outside the percentile range and scale to [0, 1]
        
        # Clamp (Clip) the tensor to the percentile boundaries
        tensor_clamped = torch.clamp(tensor, v_min, v_max)
        
        # Scale: (x - min) / (max - min)
        normalized_tensor = (tensor_clamped - v_min) / (v_max - v_min)
        
        return normalized_tensor.float()

    def __repr__(self):
        return (f"{self.__class__.__name__}(p_min={self.p_min}, p_max={self.p_max})")
    


# def gamma(img: Image.Image, param = 0.4, minp= 10, maxp = 99):
#     img = img**(1/param)

#     minp = np.percentile(img, minp)
#     maxp  = np.percentile(img, maxp)
#     img = np.clip(img, minp, maxp)
#     img = (img-img.min())/(img.max() - img.min())
#     return img




def gamma( param=0.4, minp=10, maxp=99):
    # Convert PIL image to numpy array
    def apply_gamma(img):
        arr = img.numpy()

        # normalize to 0..1 if needed
        arr /= arr.max() + 1e-8

        # gamma correction
        arr = arr ** (1 / param)

        # percentile clipping
        lo = np.percentile(arr, minp)
        hi = np.percentile(arr, maxp)
        arr = np.clip(arr, lo, hi)

        # scale 0..1
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

        if arr.ndim == 2:
            arr = np.stack([arr,arr, arr], axis = 0)

        # convert back to PIL image if needed
        img_out = torch.from_numpy(arr)
        return img_out

    return apply_gamma




def offset_crop(img: Image.Image, crop_size = 80, offset_y = 10, offset_x = 0):
    """
    Crops a square region of size 'crop_size' centered around 
    (target_center_x, target_center_y) from a PIL Image.
    
    Args:
        img (PIL.Image): The input image.
        target_center_x (int): The X-coordinate (width index) of the desired center.
        target_center_y (int): The Y-coordinate (height index) of the desired center.
        crop_size (int): The dimension of the square crop (e.g., 20).
        
    Returns:
        PIL.Image: The cropped image.
    """
    def apply_offset(img:Image.Image):
    # Calculate the half-size of the crop
        centerx, centery = img.size[0]//2, img.size[1]//2
        half_size = crop_size//2
        
        # Calculate the top-left corner coordinates (y, x)
        # PIL/F.crop expects (top, left, height, width)
        
        # Left (x) coordinate: center_x - half_width
        left = centerx - half_size 
        
        # Top (y) coordinate: center_y - half_height
        top = centery - half_size -offset_y
        
        # Ensure coordinates are not negative (if image is too small)
        left = max(0, left)
        top = max(0, top)
        
        # Use F.crop(img, top, left, height, width)
        cropped_img = F.crop(img, top=top, left=left, height=crop_size, width=crop_size)
        if cropped_img.size != (128,128):
            cropped_img = cropped_img.resize((128,128))
        
        return cropped_img
    return apply_offset


def conditional_resize_pad(img):
    """
    Applies conditional resizing or zero-padding to make the image 128x128.
    """
    
    img = img.convert('RGB')

    W, H = img.size
    TARGET_SIZE = 128
    # 1. Resizing (If Dimension > 128)
    if W > TARGET_SIZE or H > TARGET_SIZE:
        img = transforms.Resize((TARGET_SIZE, TARGET_SIZE))(img)
        W, H = img.size # Update dimensions

    # 2. Zero Padding (If Dimensions < 128)
    if W < TARGET_SIZE or H < TARGET_SIZE:
        pad_width = TARGET_SIZE - W
        pad_height = TARGET_SIZE - H
        
        # Calculate symmetric padding: (left, top, right, bottom)
        padding = (pad_width // 2, 
                   pad_height // 2, 
                   pad_width - pad_width // 2, 
                   pad_height - pad_height // 2)
        
        # Ensure image is in a mode that supports padding (e.g., convert P to RGB)
        if img.mode == 'P':
            img = img.convert('RGB')
            
        # Apply padding with fill=0 (zero padding, resulting in black)
        img = ImageOps.expand(img, border=padding, fill=0)

    return img



        


class LoadUint16TIff:
 
    def __init__(self, gamma , minp, maxp , img_size = 128, intr = cv2.INTER_LINEAR,clip = True, rand_int = False):
        self.gamma = gamma 
        self.minp = minp
        self.maxp = maxp 
        self.img_size  = img_size
        self.clip = clip
        self.inter = intr
        self.rand_int = rand_int
    def __call__(self, path):
        arr = tifffile.imread(path).astype(np.float32)
        arr = (arr - arr.min())/(arr.max() - arr.min())
        # gamma stretch
        arr = arr**(1/self.gamma)
        # percentilecut
        if self.clip:
            minp = np.percentile(arr, self.minp)
            maxp = np.percentile(arr, self.maxp)
            arr = np.clip(arr, minp, maxp)
        arr = (arr - arr.min())/(arr.max() - arr.min())

        H,W = arr.shape
        TARGET_SIZE = self.img_size
        # 1. Resizing (If Dimension > 128)
        if self.rand_int:
            interp = [cv2.INTER_LINEAR, cv2.INTER_LANCZOS4, cv2.INTER_CUBIC, cv2.INTER_NEAREST]
            idx = int(np.random.choice(len(interp), size=1, replace=False)[0])
            self.inter = interp[idx]
        arr = cv2.resize(arr, (TARGET_SIZE, TARGET_SIZE), interpolation=self.inter)
        # --------Originnal code ---------------------------   
        # if W > TARGET_SIZE or H > TARGET_SIZE:
        #     arr = cv2.resize(arr, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_LINEAR)
        #     H,W = arr.shape # Update dimensions
         
        # # 2. Zero Padding (If Dimensions < 128)
        # if W < TARGET_SIZE or H < TARGET_SIZE:
        #     pad_width = TARGET_SIZE - W
        #     pad_height = TARGET_SIZE - H

            
        #     # Calculate symmetric padding: (left, top, right, bottom)
        #     padding = ((pad_height // 2, 
        #             pad_height - pad_height // 2), 
        #             (pad_width//2,pad_width - pad_width // 2))
            
        #     # Ensure image is in a mode that supports padding (e.g., convert P to RGB)
        #     arr = np.pad(arr, padding, mode='constant',constant_values=0)

        # -----------Original code above --------------------------------
        if arr.ndim == 3:
            print(path, "is a 3 channel image")
            arr = arr[:, :, 0]

        # else: 
        #     arr = arr.transpose(2,0,1)

        return torch.from_numpy(arr).unsqueeze(dim =0)
    



#------- Capella Augmentation --------------------------------


from scipy.stats import truncnorm
def clip(image1, min=0.25, max=99.5):
    min = np.percentile(image1, min)
    max = np.percentile(image1, max)
    image = np.clip(image1, min, max)
    image = (image - image.min())/(image.max() - image.min())
    return image 
def gamma_enh(image, param, clipin = True, min = 0.25, max = 99.5):
    image = image**(1/param)
    
    if clipin:
        image = clip(image, min, max)
    else:
        image = (image - image.min())/(image.max() - image.min())
    return image 
def sample_gaussian_in_range(mu, sigma, low, high, n=1):
    # Convert boundaries to standard normal units
    a = (low - mu) / sigma
    b = (high - mu) / sigma

    return truncnorm.rvs(a, b, loc=mu, scale=sigma, size=n)



def capella_augmentation(image,  gamma_stretch = [0.5, 1.2], additive = [0.7, 2.2]):

    gst = sample_gaussian_in_range(np.array(gamma_stretch).mean(), 1.5, gamma_stretch[0], gamma_stretch[1])
    add = sample_gaussian_in_range(np.array(additive).mean(), 1.5, additive[0], additive[-1])
    return clip(gamma_enh(image, gst)+ np.random.gamma(add, 1/20, image.shape), min =1 ,max = 99.25)


def synspective_augmentation():
    pass 



# class CustomImageFolder(ImageFolder):
#     def __init__(self,root, class_transforms, default_transform=None):
#         super().__init__(root)
#         self.class_transforms = class_transforms
#         self.dfault_transform = default_transform or transforms.ToTensor()


#     def __getitem__(self,index):
#         path, label = self.samples[index]
#         image = Image.open(path).convert('RGB')

#         transform = self.class_transforms.get(label, self.defaul_transform)

from torch.utils.data import Dataset
import ipdb
class CustomDataset(Dataset):
    def __init__(self, root_dir,class_transforms):
        self.data = ImageFolder(root=root_dir)
        self.class_transform = class_transforms

        self.class_to_idx = self.data.class_to_idx
        self.labels_name = list(self.class_to_idx.keys())
        # pdb.set_trace()
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label = self.data.samples[idx]
        image = Image.open(img_path).convert('RGB')
        key = self.labels_name[label]
        if key in self.class_transform:
            transform = self.class_transform[key]
            image = transform(image)
        else:
            print(f"Warning: NO specific transform found for class {key}. Applying default")
            image = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.485,0.456,0.406],std = [0.229, 0.224, 0.225])])
            

        return image, label


class_transform = {
    'TU_95': transforms.Compose([transforms.Lambda(offset_crop),
                                 transforms.ToTensor(),
                                 transforms.Lambda])
}


class customVal(Dataset):
    """
    A custom dataset to accomodate the Loaduint16tif transform
    
    :var mask: Description
    :var chip: Description
    :var SAR: Description
    :vartype SAR: often
    :var naming: Description
    :var basename: Description
    """


    def __init__(self,root_dir, class_transform,change_label =False, label = None, dom_label =1):
        # ipdb.set_trace()
        self.data = ImageFolder(root = root_dir)
        self.class_transform = class_transform
        self.change_label = change_label
        self.label = label
        self.class_to_idx = self.data.class_to_idx
        self.labels_name = list(self.class_to_idx)
        self.dom_label = dom_label
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label = self.data.samples[idx]
        image = img_path
        key = self.labels_name[label]
        if self.change_label:
            label = self.label
        try:
            transform = self.class_transform
            image = transform(image)
        except Exception as e:
            print(f"Warning: Transform failed for {img_path} ({e}). Applying default")
            image = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])(image)
            
        return image, label, self.dom_label
    



import os
import glob
import random
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union

def window_transform(src_transform: Affine, window: Window) -> Affine:
    return src_transform * Affine.translation(window.col_off, window.row_off)

def valid_fraction_from_mask(mask: np.ndarray) -> float:
    """
    mask: uint8 (H,W) where 0=invalid, >0=valid (from rasterio dataset_mask()).
    """
    if mask.size == 0:
        return 0.0
    return float((mask > 0).mean())

def chip_is_valid(chip: np.ndarray, nodata, min_valid_frac: float) -> bool:
    """
    chip: np.ndarray shape (bands, H, W)
    For SAR: often float with NaNs. Also nodata may be None.
    We'll check NaN ratio and nodata ratio if available.
    """
    # NaN check (common in SAR processing pipelines)
    if np.issubdtype(chip.dtype, np.floating):
        nan_frac = float(np.isnan(chip).mean())
        if (1.0 - nan_frac) < min_valid_frac:
            return False

    # explicit nodata check
    if nodata is not None:
        nodata_mask = (chip == nodata)
        # pixel nodata if all bands nodata
        pix_nodata = np.all(nodata_mask, axis=0)
        if (1.0 - float(pix_nodata.mean())) < min_valid_frac:
            return False

    return True

def load_annotation_union(geojson_path: str, raster_crs, buffer_units: float = 0.0):
    """
    Loads GeoJSON, reprojects to raster CRS, unions geometries, optionally buffers.
    buffer_units are in raster CRS units (meters if projected; degrees if EPSG:4326).
    """
    if not os.path.exists(geojson_path):
        # No labels => everything is negative
        return None

    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        return None

    if gdf.crs is None:
        raise ValueError(f"GeoJSON has no CRS: {geojson_path}. Add CRS metadata or set it explicitly.")

    if raster_crs is None:
        raise ValueError("Raster has no CRS; cannot align with GeoJSON.")

    if gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)

    geoms = [g for g in gdf.geometry if g is not None and not g.is_empty]
    if not geoms:
        return None

    u = unary_union(geoms)
    if buffer_units and buffer_units != 0:
        u = u.buffer(buffer_units)
    return u

def sample_negatives_for_scene(
    tif_path: str,
    geojson_path: str,
    out_dir: str,
    negatives_per_scene: int = 50,
    chip_size_px: int = 512,
    buffer_units: float = 0.0,          # margin around annotations (in raster CRS units)
    min_valid_frac: float = 0.90,       # require at least 90% valid pixels
    max_trials: int = 200000,
    seed: int = 1234,
    compress: str = "deflate",
):
    """
    Saves negative chips as GeoTIFF into out_dir.
    File naming: <scene_basename>__neg_0000.tif ...
    Returns manifest rows for this scene.
    """
    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(out_dir, exist_ok=True)
    scene_name = os.path.splitext(os.path.basename(tif_path))[0]

    with rasterio.open(tif_path) as src:
        W, H = src.width, src.height
        transform = src.transform
        raster_crs = src.crs
        nodata = src.nodata
        count = src.count
        dtype = src.dtypes[0]

        # Precompute union of annotations (reprojected)
        anno_union = load_annotation_union(geojson_path, raster_crs, buffer_units=buffer_units)

        max_col = W - chip_size_px
        max_row = H - chip_size_px
        if max_col < 0 or max_row < 0:
            raise ValueError(f"{scene_name}: chip_size_px={chip_size_px} too large for raster {W}x{H}")

        got, trials = 0, 0

        while got < negatives_per_scene and trials < max_trials:
            trials += 1

            col_off = random.randint(0, max_col)
            row_off = random.randint(0, max_row)
            win = Window(col_off=col_off, row_off=row_off, width=chip_size_px, height=chip_size_px)

            win_transform = window_transform(transform, win)

            # Window polygon (in raster CRS)
            left, top = win_transform * (0, 0)
            right, bottom = win_transform * (chip_size_px, chip_size_px)
            minx, maxx = (left, right) if left <= right else (right, left)
            miny, maxy = (bottom, top) if bottom <= top else (top, bottom)
            win_poly = box(minx, miny, maxx, maxy)

            # Reject if intersects annotations
            if anno_union is not None and not anno_union.is_empty:
                if win_poly.intersects(anno_union):
                    continue

            # Check validity via raster mask (best for SAR; uses internal mask/alpha/nodata)
            mask = src.dataset_mask(window=win)  # uint8, 0 invalid
            if valid_fraction_from_mask(mask) < min_valid_frac:
                continue

            # Read chip
            chip = src.read(window=win)  # (bands, h, w)
            if not chip_is_valid(chip, nodata=nodata, min_valid_frac=min_valid_frac):
                continue

            # Save chip
            out_name = f"{scene_name}__neg_{got:04d}.tif"
            out_path = os.path.join(out_dir, out_name)

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                height=chip_size_px,
                width=chip_size_px,
                transform=win_transform,
                count=count,
                dtype=dtype,
                nodata=nodata,
                compress=compress,
                tiled=True,
            )

            with rasterio.open(out_path, "w", **{k: v for k, v in profile.items() if v is not None}) as dst:
                dst.write(chip)

            got += 1

        if got < negatives_per_scene:
            print(f"[WARN] {scene_name}: only made {got}/{negatives_per_scene} negatives after {trials} trials.")
        else:
            print(f"[OK] {scene_name}: made {got}/{negatives_per_scene} negatives (trials={trials}).")

def generate_negatives_many_scenes(
    scenes_dir: str,
    geojson_dir: str,
    out_dir: str,
    negatives_per_scene: int = 50,
    chip_size_px: int = 512,
    buffer_units: float = 0.0,
    min_valid_frac: float = 0.90,
    seed: int = 1234,
):
    """
    Assumes matching by basename:
      scenes_dir/<name>.tif
      geojson_dir/<name>.geojson
    Saves ALL chips into out_dir (single directory).
    """
    os.makedirs(out_dir, exist_ok=True)

    tif_paths = sorted(glob.glob(os.path.join(scenes_dir, "*.tif"))) + \
                sorted(glob.glob(os.path.join(scenes_dir, "*.tiff")))
    if not tif_paths:
        raise FileNotFoundError(f"No .tif/.tiff found in {scenes_dir}")

    for i, tif_path in enumerate(tif_paths):
        name = os.path.splitext(os.path.basename(tif_path))[0]
        geojson_path = os.path.join(geojson_dir, f"{name}.geojson")

        # vary seed per scene so you don't get identical sampling patterns
        scene_seed = seed + i * 1000

        try:
            sample_negatives_for_scene(
                tif_path=tif_path,
                geojson_path=geojson_path,
                out_dir=out_dir,
                negatives_per_scene=negatives_per_scene,
                chip_size_px=chip_size_px,
                buffer_units=buffer_units,
                min_valid_frac=min_valid_frac,
                seed=scene_seed,
            )
        except Exception as e:
            print(f"[SKIP] {name}: {e}")

if __name__ == "__main__":
    generate_negatives_many_scenes(
        scenes_dir="AIRFORCE",          # folder with GeoTIFFs
        geojson_dir="AIRFORCE",        # folder with matching .geojson (same basename)
        out_dir="all_negatives",          # ALL chips saved here
        negatives_per_scene=100,
        chip_size_px=128,
        buffer_units=0.0,                 # set e.g. 20 if CRS is meters and you want “not-near” negatives
        min_valid_frac=0.90,
        seed=4,
    )
#     transform = {
#     'TU_95': transforms.Compose([transforms.Lambda(offset_crop),
#                                  transforms.ToTensor(),
#                                  transforms.Lambda])
# }
#     loader = customVal(root_dir="aug_train/unlabelled", class_transform=transform)