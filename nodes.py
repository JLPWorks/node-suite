from . import utils

import comfy
import folder_paths
from nodes import SaveImage, InpaintModelConditioning, VAEDecode, VAEEncode, KSampler, LoadImage
from comfy_extras.nodes_mask import ImageCompositeMasked
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import base64
import io
import math
import random
import os
import glob

MAX_VAL = 0xffffffffffffffff
MIN_VAL = -0xffffffffffffffff

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'}

class JANS_PassAny:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "any": ("*",),
                "pass": ("BOOLEAN", {"default": False}),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, **kwargs):
        return (kwargs["any"],) if kwargs["pass"] else (None,)

class JANS_MatchBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "tensor_a": ("*",),
                "tensor_b": ("*",),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("*", "*",)
    RETURN_NAMES = ("out1", "out2",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, tensor_a, tensor_b):
        if not torch.is_tensor(tensor_a) or not torch.is_tensor(tensor_b):
            raise ValueError(f"Tensor only!")
        
        out1, out2 = utils.match_batch_size(tensor_a, tensor_b)
        
        return (out1, out2,)

class JANS_MaskedScale:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "scale": ("FLOAT", {"default": 1.00, "min": 0.01, "max": 1000.00}),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
            },
        }
    RETURN_TYPES = ("IMAGE", "MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, mask, scale, scale_method):
        mask = utils.normalize_mask_3d(mask)
        image, mask = utils.match_batch_size(image, mask)
        b, h, w, _ = image.shape
        
        out_images = image.clone()
        out_masks  = mask.clone()

        for i in range(b):
            mask_np = mask[i].cpu().numpy()
            ys, xs = np.where(mask_np > 0)
            
            if len(xs) == 0 or len(ys) == 0:
                continue
            
            x_min, x_max = np.min(xs), np.max(xs)
            y_min, y_max = np.min(ys), np.max(ys)

            center_x = (x_min + x_max) / 2 # (x_max - x_min) / 2 + x_min
            center_y = (y_min + y_max) / 2
            
            half_w = (x_max - x_min + 1) * scale / 2
            half_h = (y_max - y_min + 1) * scale / 2
            
            x0 = int(center_x - half_w)
            y0 = int(center_y - half_h)
            x1 = x0 + int(half_w * 2)
            y1 = y0 + int(half_h * 2)
            
            sample = out_images[i].clone() # HWC
            # Fill masked area
            if scale < 1:
                mask_bin = (mask[i] > 0).float()
                mask_4d = mask_bin.unsqueeze(0).unsqueeze(0) # 11HW
                kernel = torch.ones(1, 1, 3, 3, device=mask.device)
                dilated = (F.conv2d(mask_4d, kernel, padding=1)[0, 0] > 0) # 11HW -> HW
                border = dilated & (~mask_bin.bool()) # HW                
                
                if border.sum() > 0:
                    pixels = sample[border, :] # NC
                    color = pixels.mean(dim=0) # C
                    sample[mask_bin.bool(), :] = color.unsqueeze(0)
                else:
                    pixels = sample[~mask_bin.bool(), :]
                    if pixels.shape[0] > 0:
                        color = pixels.mean(dim=0)
                        sample[mask_bin.bool(), :] = color.unsqueeze(0)                
            
            # Scale up masked area
            src_crop = image[i, y_min:y_max+1, x_min:x_max+1, :] # HWC
            
            if src_crop.shape[0] < 1 or src_crop.shape[1] < 1:
                out_images[i] = sample
                continue
            
            scaled = comfy.utils.common_upscale(
                            src_crop.unsqueeze(0).permute(0, 3, 1, 2),
                            int(half_w * 2), int(half_h * 2), 
                            scale_method, "").permute(0, 2, 3, 1)[0]
            
            msk_crop = mask[i, y_min:y_max+1, x_min:x_max+1] # HW
            
            msk_scaled = comfy.utils.common_upscale(
                            msk_crop.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                            int(half_w * 2), int(half_h * 2), 
                            scale_method, "")[0, 0]
            
            # Composite            
            dst_x0 = max(x0, 0)
            dst_y0 = max(y0, 0)
            dst_x1 = min(x1, w)
            dst_y1 = min(y1, h)
            
            src_x0 = dst_x0 - x0
            src_y0 = dst_y0 - y0
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:                
                out_images[i] = sample
                continue
            
            scaled_clipped = scaled[src_y0:src_y1, src_x0:src_x1, :] # HWC
            msk_clipped = msk_scaled[src_y0:src_y1, src_x0:src_x1].unsqueeze(-1) # HW1
            bg_clipped = sample[dst_y0:dst_y1, dst_x0:dst_x1, :] # HWC
            
            blended = scaled_clipped * msk_clipped + bg_clipped * (1.0 - msk_clipped)
            sample[dst_y0:dst_y1, dst_x0:dst_x1, :] = blended
            
            out_images[i] = sample
            
            if scale > 1:
                out_mask = torch.zeros(h, w, device=mask.device)
                out_mask[dst_y0:dst_y1, dst_x0:dst_x1] = msk_scaled[src_y0:src_y1, src_x0:src_x1]            
                out_masks[i] = out_mask
        
        return (out_images, out_masks,)

class JANS_ImageRotate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "angle": ("FLOAT", {"default": 0.0, "min": -3600.0, "max": 3600.0}),
                "expand": ("BOOLEAN", {"default": False}),
                "resampling": (
                    ["nearest", "bilinear", "bicubic"], 
                    {"default": "nearest"}
                ),
            },
        }
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, angle, expand, resampling):
        if resampling == "nearest":
            filter = Image.NEAREST
        elif resampling == "bilinear":
            filter = Image.BILINEAR
        elif resampling == "bicubic":
            filter = Image.BICUBIC
            
        images = []
        for i in range(image.shape[0]):
            img_np = np.clip((image[i].cpu().numpy() * 255), 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            
            rotated = pil_img.rotate(angle, expand=expand, resample=filter, fillcolor=(0, 0, 0))
            
            images.append(torch.from_numpy(np.array(rotated).astype(np.float32) / 255.0).unsqueeze(0))
        
        out_images = torch.cat(images, dim=0)
        
        return (out_images,)
        
class JANS_MaskRotate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
                "angle": ("FLOAT", {"default": 0.0, "min": -3600.0, "max": 3600.0}),
                "expand": ("BOOLEAN", {"default": False}),
                "resampling": (
                    ["nearest", "bilinear", "bicubic"], 
                    {"default": "nearest"}
                ),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, mask, angle, expand, resampling):
        mask = utils.normalize_mask_3d(mask)
        
        if resampling == "nearest":
            filter = Image.NEAREST
        elif resampling == "bilinear":
            filter = Image.BILINEAR
        elif resampling == "bicubic":
            filter = Image.BICUBIC
        
        masks = []
        for i in range(mask.shape[0]):
            msk_np = (mask[i].cpu().numpy() * 255).astype(np.uint8)
            pil_msk = Image.fromarray(msk_np, mode="L")
            
            rotated = pil_msk.rotate(angle, expand=expand, resample=filter, fillcolor=0)
            
            masks.append(torch.from_numpy(np.array(rotated).astype(np.float32) / 255.0).unsqueeze(0))
        
        out_masks = torch.cat(masks, dim=0)
        
        return (out_masks,)        
        
class JANS_SeparateMasks:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
                "min_area": ("INT", {"default": 24, "min": 0}),
                "max_area": ("INT", {"default": 1024, "min": 0}),
            },
        }    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, mask, min_area, max_area):
        mask = utils.normalize_mask_3d(mask)
        
        min_area **= 2
        max_area **= 2
            
        masks = []
        for i in range(mask.shape[0]):
            mask_np = (mask[i].cpu().numpy() * 255).astype(np.uint8)
            
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                mask_np, connectivity=8
            )
            
            components = []            
            for j in range(1, num_labels):
                area = stats[j, cv2.CC_STAT_AREA]
                
                if min_area <= area <= max_area:
                    component_mask = (labels == j).astype(np.float32)
                    component_tensor = torch.from_numpy(component_mask).to(device=mask.device, dtype=mask.dtype)
                    
                    y = stats[j, cv2.CC_STAT_TOP]
                    components.append({'mask': component_tensor, 'y': y})
            
            components.sort(key=lambda c: c['y'])
            
            separated_masks = [c['mask'] for c in components]
            for m in separated_masks:
                masks.append(mask[i] * m)
        
        if len(masks) == 0:
            empty_mask = torch.zeros_like(mask)
            return (empty_mask,)
        
        out_masks = torch.stack(masks, dim=0)
        out_masks = torch.clamp(out_masks, 0, 1)
        
        return (out_masks,)
        
class JANS_RemoveAlpha:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
            },
        }    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, image):
        if image.shape[3] != 4:
            return (image,)
        
        rgb = image[:, :, :, :3]
        alpha = image[:, :, :, 3:4]
        bg = torch.zeros_like(rgb)
        
        out_image = rgb * alpha + bg * (1.0 - alpha)
        
        return (out_image,)

class JANS_CropZeros:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "tolerance": ("INT", {"default": 0, "max": 100}),
            },
        }    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, image, tolerance):
        image_np = image[0].cpu().numpy()
        ys, xs = np.where(np.all(image_np > (tolerance / 100), axis=2))
        
        if len(ys) == 0 or len(xs) == 0:
            return (image,)
        
        x_min, x_max = np.min(xs), np.max(xs)
        y_min, y_max = np.min(ys), np.max(ys)
            
        output = image[:, y_min:y_max+1, x_min:x_max+1, :]
        
        return (output,)
        
class JANS_Base64ToMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "base64_string": ("STRING", {"multiline": True, "default": ""}), 
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, base64_string):
        empty_mask = torch.zeros((1, 8, 8), dtype=torch.float32)
        if base64_string.strip() == "":
            return (empty_mask,)
        
        try:
            if "base64," in base64_string:
                base64_string = base64_string.split("base64,")[1]
                
            mask_data = base64.b64decode(base64_string.strip())
            mask_np = Image.open(io.BytesIO(mask_data)).convert('L')
            
            mask_array = np.array(mask_np).astype(np.float32) / 255.0
            mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

            return (mask_tensor,)
            
        except Exception:
            return (empty_mask,)
            
class JANS_MaskToBase64:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",), 
            },
        }
    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, mask):
        mask = utils.normalize_mask_3d(mask)
        
        mask_np = (mask[0].cpu().numpy() * 255).astype(np.uint8)
        pil_msk = Image.fromarray(mask_np, mode='L')
        
        buffer = io.BytesIO()
        pil_msk.save(buffer, format="PNG")
        buffer.seek(0)
        
        base64_string = base64.b64encode(buffer.read()).decode('utf-8')
        
        return (base64_string,)
        
class JANS_CropInpaintRegion:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
                "context_factor": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 100.0}),
                "output_size": ("INT", {"default": 512, "min": 256, "max": 2048}),
                "blending_pixels": ("INT", {"default": 32, "min": 0, "max": 2048}),
                "combine_masks_for_bbox": ("BOOLEAN", {"default": False}),
            },
        }
    RETURN_TYPES = ("IMAGE", "MASK", "COORDS",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, image, mask, scale_method, context_factor, output_size, blending_pixels, combine_masks_for_bbox):
        mask = utils.normalize_mask_3d(mask)
        image, mask = utils.match_batch_size(image, mask)
        
        b, h, w, _ = image.shape
                
        mask_combined = torch.clamp(torch.sum(torch.stack([m for m in mask], dim=0), dim=0, keepdim=True), 0, 1)
        mask_combined_np = mask_combined[0].cpu().numpy()
        
        images = []
        masks = []
        coords = []
        for i in range(b):        
            mask_np = mask[i].cpu().numpy()
            
            # Process mask
            if blending_pixels > 0:
                sigma = blending_pixels / 4.0
                kernel_size = math.ceil(sigma * 1.5 + 1)    
                kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size # OpenCV requirement
        
                kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
                dilated = cv2.dilate(mask_np, kernel, iterations=1)
                blurred = cv2.GaussianBlur(dilated, (kernel_size, kernel_size), sigmaX=sigma / 2)                
                mask_np = np.clip(blurred, 0.0, 1.0)
                
                mask_tensor = torch.from_numpy(mask_np).to(device=mask.device, dtype=mask.dtype).unsqueeze(0) # 1HW
            else:
                mask_tensor = mask[i:i+1]
            
            # Cropping
            ys, xs = np.where(mask_np > 0.5) if not combine_masks_for_bbox else np.where(mask_combined_np > 0.5)
            
            if len(ys) == 0 or len(xs) == 0:
                center_x, center_y = w // 2, h // 2
                default_size = min(h, w) // 2

                x_min = center_x - default_size // 2
                y_min = center_y - default_size // 2
                x_max = center_x + default_size // 2
                y_max = center_y + default_size // 2
            else:
                x_min, x_max = np.min(xs), np.max(xs)
                y_min, y_max = np.min(ys), np.max(ys)
            
            w_bbox = x_max - x_min + 1
            h_bbox = y_max - y_min + 1
    
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            
            bbox_size = int(max(w_bbox, h_bbox) * context_factor)
            
            x0 = int(center_x - bbox_size / 2)
            y0 = int(center_y - bbox_size / 2)
    
            if bbox_size <= w:
                x0 = max(0, min(x0, w - bbox_size))
            if bbox_size <= h:
                y0 = max(0, min(y0, h - bbox_size))
            
            x1 = x0 + bbox_size
            y1 = y0 + bbox_size
            
            pad_left = max(0, -x0)
            pad_top = max(0, -y0)
            pad_right = max(0, x1 - w)
            pad_bottom = max(0, y1 - h)
            
            padding = (pad_left, pad_right, pad_top, pad_bottom)
            
            image_padded = F.pad(image[i:i+1].permute(0, 3, 1, 2), padding, mode='replicate') # 1CHW
            mask_padded = F.pad(mask_tensor.unsqueeze(1), padding, mode='replicate') # 11HW
            
            crop_x0 = x0 + pad_left
            crop_y0 = y0 + pad_top
            
            image_cropped = image_padded[:, :, 
                                        crop_y0 : crop_y0 + bbox_size,
                                        crop_x0 : crop_x0 + bbox_size]        
            mask_cropped = mask_padded[:, :, 
                                        crop_y0 : crop_y0 + bbox_size,
                                        crop_x0 : crop_x0 + bbox_size]
            
            image_scaled = comfy.utils.common_upscale(
                                    image_cropped, output_size, output_size, scale_method, "")
            mask_scaled = comfy.utils.common_upscale(
                                    mask_cropped.repeat(1, 3, 1, 1), output_size, output_size, scale_method, "")
        
            image_scaled = image_scaled.permute(0, 2, 3, 1)
            mask_scaled = mask_scaled[:, 0, :, :]
            
            images.append(image_scaled)
            masks.append(mask_scaled)
            coords.append(torch.tensor([x0, y0, x1, y1], dtype=torch.int32, device="cpu").unsqueeze(0)) # 2D tensor
            
        out_image = torch.cat(images, dim=0)
        out_mask = torch.cat(masks, dim=0)
        out_coords = torch.cat(coords, dim=0)
        
        return (out_image, out_mask, out_coords,)
        
class JANS_PasteInpaintRegion:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original_image": ("IMAGE",), 
                "cropped_image": ("IMAGE",), 
                "coords": ("COORDS",), 
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
            },
            "optional": {
                "cropped_mask": ("MASK",),
            },
        }
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, original_image, cropped_image, coords, scale_method, cropped_mask=None):
        _, h, w, _ = original_image.shape
        
        out_image = original_image.clone()

        for i in range(cropped_image.shape[0]):
            src = cropped_image[i:i+1]
            coords_np = coords[i].cpu().numpy()
            x0, y0, x1, y1 = coords_np
            
            width = x1 - x0
            height = y1 - y0
            
            src_scaled = comfy.utils.common_upscale(
                            src.permute(0, 3, 1, 2), width, height, scale_method, "") # 1CHW
                                        
            src_scaled = src_scaled.permute(0, 2, 3, 1) # 1HWC
            
            pad_left = max(0, -x0)
            pad_top = max(0, -y0)
            pad_right = max(0, x1 - w)
            pad_bottom = max(0, y1 - h)
            
            dst_x0 = max(0, x0)
            dst_y0 = max(0, y0)
            dst_x1 = min(w, x1)
            dst_y1 = min(h, y1)
            
            src_x0 = pad_left
            src_y0 = pad_top
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            
            src_crop = src_scaled[:, src_y0:src_y1, src_x0:src_x1, :]
            
            if cropped_mask is not None:
                msk = cropped_mask[i:i+1].unsqueeze(0) # 11HW
                
                msk_scaled = comfy.utils.common_upscale(
                                msk.repeat(1, 3, 1, 1), width, height, scale_method, "")
                
                msk_scaled = msk_scaled[0, 0].unsqueeze(-1) # HW1
                
                msk_crop = msk_scaled[src_y0:src_y1, src_x0:src_x1, :]                
                bg_crop = out_image[0, dst_y0:dst_y1, dst_x0:dst_x1, :]
                                            
                blended = (src_crop * msk_crop) + (bg_crop * (1.0 - msk_crop))
                
                out_image[:, dst_y0:dst_y1, dst_x0:dst_x1, :] = blended.unsqueeze(0)
            else:
                out_image[:, dst_y0:dst_y1, dst_x0:dst_x1, :] = src_crop
            
        return (out_image,)
        
class JANS_CreateInpaintGuide:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {    
                "image/mask": ("*",),
            },
        }        
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        for _, t in input_types.items():
            if t not in {"IMAGE", "MASK", "*"}:
                return False
        return True
        
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, **kwargs):
        samples = kwargs["image/mask"]
        
        is_mask = True if samples.dim() == 3 else False            
        if is_mask:
            samples = samples.unsqueeze(-1)        
        
        b, h, w, c = samples.shape
        out = torch.zeros((b, h * 2, w, c), dtype=samples.dtype, device=samples.device)
        
        if is_mask:
            out[:, h:, :, :] = samples
            out = out.squeeze(-1)
        else:
            out[:, h:, :, :] = samples
            out[:, :h, :, :] = samples
            
        return (out,)
        
class JANS_CropInpaintGuide:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {    
                "image/mask": ("*",),
            },
        }        
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        for _, t in input_types.items():
            if t not in {"IMAGE", "MASK", "*"}:
                return False
        return True
        
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, **kwargs):
        samples = kwargs["image/mask"]
        
        is_mask = True if samples.dim() == 3 else False            
        if is_mask:
            samples = samples.unsqueeze(-1)        
        
        b, h, w, c = samples.shape
        out = samples[:, h//2:, :, :]
        
        if is_mask:            
            out = out.squeeze(-1)
            
        return (out,)
        
class JANS_Detailer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "original_image": ("IMAGE",),
                "cropped_mask": ("MASK",),
                "coords": ("COORDS",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step":0.1, "round": 0.01}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
                "use_inpaint_guide": ("BOOLEAN", {"default": True}),
                "use_mask_for_pasting": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "cropped_image": ("IMAGE",),
            },
        }
    RETURN_TYPES = ("LATENT", "IMAGE", "MODEL", "VAE", "CONDITIONING", "CONDITIONING",)
    RETURN_NAMES = ("LATENT", "IMAGE", "MODEL", "VAE", "POSITIVE", "NEGATIVE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, model, vae, positive, negative, original_image, cropped_mask, coords, seed, steps, cfg, sampler_name, scheduler, denoise, scale_method, use_inpaint_guide, use_mask_for_pasting, cropped_image=None):
        
        out_image = original_image.clone()
        
        for i in range(cropped_mask.shape[0]):
            msk = cropped_mask[i:i+1]
            
            b, h, w = msk.shape
            
            x0, y0, x1, y1 = coords[i].cpu().numpy()

            crop_w = x1 - x0
            crop_h = y1 - y0
                
            pad_left = max(0, -x0)
            pad_top = max(0, -y0)
            pad_right = max(0, x1 - out_image.shape[2])
            pad_bottom = max(0, y1 - out_image.shape[1])                
            
            padding = (pad_left, pad_right, pad_top, pad_bottom)
            
            crop_x0 = x0 + pad_left
            crop_y0 = y0 + pad_top
            
            padded = F.pad(out_image.permute(0, 3, 1, 2), padding, mode='replicate')
            cropped = padded[:, :, crop_y0 : crop_y0 + crop_h, crop_x0 : crop_x0 + crop_w]
            scaled = comfy.utils.common_upscale(cropped, w, h, scale_method, "").permute(0, 2, 3, 1)
            
            img_input = scaled
            msk_input = msk
            
            if use_inpaint_guide:
                img_input = torch.zeros((b, h * 2, w, 3), device=img_input.device)
                msk_input = torch.zeros((b, h * 2, w), device=msk_input.device)
                
                if cropped_image is None:
                    padded_orig = F.pad(original_image.permute(0, 3, 1, 2), padding, mode='replicate')
                    cropped_orig = padded_orig[:, :, crop_y0 : crop_y0 + crop_h, crop_x0 : crop_x0 + crop_w]
                    scaled_orig = comfy.utils.common_upscale(cropped_orig, w, h, scale_method, "").permute(0, 2, 3, 1)
                    img_input[:, :h, :, :] = scaled_orig
                else:
                    img_input[:, :h, :, :] = cropped_image[i:i+1]
                
                img_input[:, h:, :, :] = scaled
                msk_input[:, h:, :] = msk
            
            positive, negative, latent = InpaintModelConditioning().encode(positive, negative, img_input, vae, msk_input)
            samples = KSampler().sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise)[0]
            decoded = VAEDecode().decode(vae, samples)[0]            
            
            img_input = decoded[:, h:, :, :] if use_inpaint_guide else decoded
            msk_input = msk if use_mask_for_pasting else None
            
            out_image = JANS_PasteInpaintRegion().execute(out_image, img_input, coords[i:i+1], scale_method, msk_input)[0]
            
        out_latent = VAEEncode().encode(vae, out_image)[0]
            
        return (out_latent, out_image, model, vae, positive, negative,)
        
class JANS_TextConcat:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text_a": ("STRING", {"forceInput": True}),
                "delimiter": ("STRING", {"default": ", "}),
                "find": ("STRING", {"default": ""}),
                "replace": ("STRING", {"default": ""}),
            },
            "optional": {
                "text_b": ("STRING", {"forceInput": True}),
                "text_c": ("STRING", {"forceInput": True}),
                "text_d": ("STRING", {"forceInput": True}),
                "text_e": ("STRING", {"forceInput": True}),
                "text_f": ("STRING", {"forceInput": True}),
            },
        }
    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""        
    
    def execute(self, text_a, delimiter, find, replace, 
                text_b=None, text_c=None, text_d=None, text_e=None, text_f=None):
                    
        texts = []
        for t in [text_a, text_b, text_c, text_d, text_e, text_f]:
            if t is not None:
                texts.append(t.strip())
        
        combined = delimiter.join(texts)
        result = combined.replace(find, replace) if find else combined
            
        return (result,)
        
class JANS_MaskReplace:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original": ("MASK",),
                "replace": ("MASK",),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
                "decompose_mask": ("BOOLEAN", {"default": False}),
                "min_area": ("INT", {"default": 24, "min": 0}),
                "max_area": ("INT", {"default": 1024, "min": 0}),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""        
    
    def process(self, original, replace, scale_method):
        m1 = utils.normalize_mask_3d(original)
        m2 = utils.normalize_mask_3d(replace)
        
        b, h, w = m1.shape
        
        m2_np = m2[0].cpu().numpy()
        m2_ys, m2_xs = np.where(m2_np > 0)
        
        if len(m2_ys) == 0 or len(m2_xs) == 0:
            return(m1,)
        
        m2_x_min, m2_x_max = np.min(m2_xs), np.max(m2_xs)
        m2_y_min, m2_y_max = np.min(m2_ys), np.max(m2_ys)
        
        m2_crop = m2[0, m2_y_min : m2_y_max + 1, m2_x_min : m2_x_max + 1]

        out_mask = torch.zeros_like(m1)
        for i in range(b):
            m1_np = m1[i].cpu().numpy()            
            m1_ys, m1_xs = np.where(m1_np > 0)
            
            if len(m1_ys) == 0 or len(m1_xs) == 0:
                continue
            
            m1_x_min, m1_x_max = np.min(m1_xs), np.max(m1_xs)
            m1_y_min, m1_y_max = np.min(m1_ys), np.max(m1_ys)
            
            size_w = m1_x_max - m1_x_min + 1
            size_h = m1_y_max - m1_y_min + 1
            
            m2_scaled = comfy.utils.common_upscale(
                        m2_crop.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                        size_w, size_h, 
                        scale_method, "")[0, 0]
            
            out_mask[i, m1_y_min : m1_y_min + size_h, m1_x_min : m1_x_min + size_w] = m2_scaled
            
        return out_mask
        
    def execute(self, original, replace, scale_method, decompose_mask, min_area, max_area):
        if decompose_mask:
            masks = []
            for i in range(original.shape[0]):
                samples = JANS_SeparateMasks().execute(original[i:i+1], min_area, max_area)[0]
                processed = self.process(samples, replace, scale_method)
                mask = torch.clamp(torch.sum(torch.stack([m for m in processed], dim=0), dim=0, keepdim=True), 0, 1)
                masks.append(mask)
            return (torch.cat(masks, dim=0),)
        else:
            return (self.process(original, replace, scale_method),)
            
class JANS_CombineBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "tensor_a": ("*",),
                "sum_and_clamp": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "tensor_b": ("*",),
                "tensor_c": ("*",),
                "tensor_d": ("*",),
                "tensor_e": ("*",),
                "tensor_f": ("*",),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, tensor_a, sum_and_clamp, tensor_b=None, tensor_c=None, tensor_d=None, tensor_e=None, tensor_f=None):
        
        tensors = []
        for t in [tensor_a, tensor_b, tensor_c, tensor_d, tensor_e, tensor_f]:
            if t is None:
                continue
            if not torch.is_tensor(t):
                raise ValueError("Tensor only!")
            else:
                tensors.append(t)
        
        if not all(t.shape[1:] == tensor_a.shape[1:] for t in tensors):
            raise ValueError("Shape mismatch!")
        
        out = torch.cat(tensors, dim=0)
        
        if sum_and_clamp:
            out = torch.clamp(torch.sum(out, dim=0, keepdim=True), 0, 1)
        
        return (out,)
        
class JANS_PreviewImageMask(SaveImage):
    def __init__(self):
        self.output_dir = folder_paths.get_temp_directory()
        self.type = "temp"
        self.prefix_append = "_temp_" + ''.join(random.choice("abcdefghijklmnopqrstupvxyz") for x in range(5))
        self.compress_level = 4
        
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "color": ("STRING",  {"default": "0, 0, 0"}),
            },
            "optional": {
                "mask": ("MASK",),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }        
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, image, color, mask=None, prompt=None, extra_pnginfo=None):
        if mask is None:
            out = self.save_images(image, "ComfyUI", prompt, extra_pnginfo)
            out["result"] = (image,)
            return out
        
        msk = utils.normalize_mask_3d(mask)        
        
        preview = image.clone()
        vals = color.replace(" ", "").split(",")
        bg = torch.zeros_like(image)
        
        if msk.shape[0] > 1:
            msk = torch.clamp(torch.sum(torch.stack([m for m in msk], dim=0), dim=0, keepdim=True), 0, 1)
        
        for i in range(image.shape[3]):
            bg[:, :, :, i] = float(vals[i]) / 255.0
            
        for i in range(image.shape[0]):
            preview[i] = image[i] * (1 - msk[0].unsqueeze(-1)) + bg * msk[0].unsqueeze(-1)
            
        out = self.save_images(preview, "ComfyUI", prompt, extra_pnginfo)
        out["result"] = (preview,)
        
        return out
        
class JANS_ShapeMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "shape": (
                    ["rectangle", "circle"], 
                    {"default": "rectangle"}
                ),
                "mask_size": ("INT", {"default": 512, "min": 1, "max": MAX_VAL}),
                "padding": ("INT", {"default": 128, "min": 1, "max": MAX_VAL}),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, shape, mask_size, padding):        
        size = mask_size + padding * 2
        mask = torch.zeros((size, size), dtype=torch.float32, device="cpu")
        
        if shape == "rectangle":
            mask[padding : padding + mask_size, padding : padding + mask_size] = 1.0
        elif shape == "circle":
            mask_np = mask.cpu().numpy()            
            
            center = (size - 1) / 2
            radius = mask_size / 2
            y, x = np.ogrid[:size, :size]
            
            mask_np = (y - center)**2 + (x - center)**2 <= radius**2
            mask = torch.from_numpy(mask_np).to(dtype=torch.float32, device="cpu")
            
        
        return (mask.unsqueeze(0),)
        
class JANS_TileMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "height": ("INT", {"default": 512, "min": 1, "max":MAX_VAL}),
                "width": ("INT", {"default": 512, "min": 1, "max":MAX_VAL}),
                "rows": ("INT", {"default": 2, "min": 1, "max":MAX_VAL}),
                "cols": ("INT", {"default": 2, "min": 1, "max":MAX_VAL}),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, height, width, rows, cols, scale_method):        
        tile_h = height // rows
        tile_w = width // cols
        batch = rows * cols
        
        mask = torch.zeros((batch, tile_h * rows, tile_w * cols), dtype=torch.float32, device="cpu")
        
        count = 0
        for i in range(rows):
            for j in range(cols):
                mask[count, i * tile_h : (i + 1) * tile_h + 1, j * tile_w : (j + 1) * tile_w + 1] = 1.0
                count += 1

        masks = []
        for i in range(batch):
            scaled = comfy.utils.common_upscale(
                            mask[i].unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                            width, height, 
                            scale_method, "")[0, 0]
            
            masks.append(scaled)

        out = torch.stack(masks, dim=0)

        return (out,)
        
class JANS_CropEditor:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "x": ("INT", {"default": 0, "max": MAX_VAL}),
                "y": ("INT", {"default": 0, "max": MAX_VAL}),
                "width": ("INT", {"default": 0, "max": MAX_VAL}),
                "height": ("INT", {"default": 0, "max": MAX_VAL}),
            },
        }
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, x, y, width, height):
        crop = image[:, y : y + height, x : x + width, :]
        return (crop,)
        
class JANS_MaskEditor:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "string": ("STRING", {"default": ""}),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, string):
        str_list = string.strip().split(";")
        msk_list = []
        for s in str_list:
            if s != "":
                x, y, w, h = [int(val) for val in s.split(",")]
                msk = torch.zeros_like(image)[:, :, :, 0]
                msk[:, y : y + h, x : x + w] = 1.0
                msk_list.append(msk)
        
        out = torch.cat(msk_list, dim=0)
        
        return (out,)
        
class JANS_SliceBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "tensor": ("*",),
                "index": ("INT", {"default": 0, "min": MIN_VAL, "max": MAX_VAL}),
                "mode": ([":i", "i:", "::i", "i::"], {"default": ":i"}),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, tensor, index, mode):
        if not torch.is_tensor(tensor):
            raise ValueError("Tensor only!")
        
        s = "tensor" + f"[{mode}, ... ]".replace("i", f"{index}")
        out = eval(s)
        
        return (out,)
        
class JANS_MaskDrawer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "base64_string": ("STRING", {"multiline": True, "default": ""}),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, base64_string):
        out = JANS_Base64ToMask().execute(base64_string)[0]
        return (out,)
        
class JANS_TwoPassDetailer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "original_image": ("IMAGE",),
                "cropped_image": ("IMAGE",),
                "cropped_mask": ("MASK",),
                "coords": ("COORDS",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "steps_1st_pass": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg_1st_pass": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step":0.1, "round": 0.01}),
                "denoise_1st_pass": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "steps_2nd_pass": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg_2nd_pass": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step":0.1, "round": 0.01}),
                "denoise_2nd_pass": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area"], 
                    {"default": "lanczos"}
                ),
                "crop_inpaint_region_1st_pass": ("BOOLEAN", {"default": True}),
                "use_inpaint_guide_1st_pass": ("BOOLEAN", {"default": True}),
                "crop_inpaint_region_2nd_pass": ("BOOLEAN", {"default": True}),                
                "use_inpaint_guide_2nd_pass": ("BOOLEAN", {"default": True}),
                "output_1st_pass": ("BOOLEAN", {"default": False}),
            },
        }
    RETURN_TYPES = ("LATENT", "IMAGE", "MODEL", "VAE", "CONDITIONING", "CONDITIONING",)
    RETURN_NAMES = ("LATENT", "IMAGE", "MODEL", "VAE", "POSITIVE", "NEGATIVE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, model, vae, positive, negative, original_image, cropped_image, cropped_mask, coords, seed, sampler_name, scheduler, steps_1st_pass, cfg_1st_pass, denoise_1st_pass, steps_2nd_pass, cfg_2nd_pass, denoise_2nd_pass, scale_method, crop_inpaint_region_1st_pass, use_inpaint_guide_1st_pass, crop_inpaint_region_2nd_pass, use_inpaint_guide_2nd_pass, output_1st_pass):
        
        _, h, w, _ = original_image.shape
        
        empty_mask = torch.ones_like(original_image)[:, :, :, 0]
        empty_coords = torch.tensor([0, 0, w, h], dtype=torch.int32, device="cpu").unsqueeze(0)
        
        input_mask = cropped_mask if crop_inpaint_region_1st_pass else empty_mask
        input_coords = coords if crop_inpaint_region_1st_pass else empty_coords
        
        out_latent, first_pass, _, _, _, _ = JANS_Detailer().execute(model, vae, positive, negative, original_image, input_mask, input_coords, seed, steps_1st_pass, cfg_1st_pass, sampler_name, scheduler, denoise_1st_pass, scale_method, use_inpaint_guide_1st_pass, False, cropped_image)
        
        if output_1st_pass:
            return (out_latent, first_pass, model, vae, positive, negative,)
        
        input_mask = cropped_mask if crop_inpaint_region_2nd_pass else empty_mask
        input_coords = coords if crop_inpaint_region_2nd_pass else empty_coords
        
        crop_list = []
        for i in range(len(coords)):            
            x0, y0, x1, y1 = coords[i].cpu().numpy()

            crop_w = x1 - x0
            crop_h = y1 - y0
                
            pad_left = max(0, -x0)
            pad_top = max(0, -y0)
            pad_right = max(0, x1 - w)
            pad_bottom = max(0, y1 - h)                
            
            padding = (pad_left, pad_right, pad_top, pad_bottom)
            
            crop_x0 = x0 + pad_left
            crop_y0 = y0 + pad_top
            
            padded = F.pad(first_pass.permute(0, 3, 1, 2), padding, mode='replicate')
            cropped = padded[:, :, crop_y0 : crop_y0 + crop_h, crop_x0 : crop_x0 + crop_w]
            scaled = comfy.utils.common_upscale(cropped, cropped_image.shape[2],
                                                        cropped_image.shape[1], scale_method, "").permute(0, 2, 3, 1)
            
            composite = ImageCompositeMasked().execute(cropped_image[i:i+1], scaled, 0, 0, False, cropped_mask[i:i+1])[0]
            
            crop_list.append(composite)
            
        combined = torch.cat(crop_list, dim=0)        
        pasted = JANS_PasteInpaintRegion().execute(original_image, combined, coords, scale_method)[0]

        out_latent, out_image, _, _, _, _ = JANS_Detailer().execute(model, vae, positive, negative, pasted, input_mask, input_coords, seed, steps_2nd_pass, cfg_2nd_pass, sampler_name, scheduler, denoise_2nd_pass, scale_method, use_inpaint_guide_2nd_pass, False, cropped_image)
        
        return (out_latent, out_image, model, vae, positive, negative,)

class JANS_CompareAny:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "a": ("*",),
                "b": ("*",),
                "operation": (
                    ["a > b", "a < b", "a >= b", "a <= b", "a == b", "a != b"], 
                    {"default": "a > b"}
                ),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("BOOLEAN",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, a, b, operation):
        return (eval(operation),)

class JANS_MathOps:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "a": ("*",),
                "b": ("*",),
                "operation": (
                    ["a + b", "a - b", "a * b", "a / b", "max(a, b)", "min(a, b)"], 
                    {"default": "a + b"}
                ),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("value",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, a, b, operation):
        return (eval(operation),)
            
class JANS_ScaleWithBypass:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "height": ("INT", {"default": 1, "max": MAX_VAL}),
                "width": ("INT", {"default": 1, "max": MAX_VAL}),
                "scale_method": (
                    ["lanczos", "bislerp", "nearest-exact", "bilinear", "bicubic", "area", "upscale_model"], 
                    {"default": "lanczos"}
                ),
                "bypass": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "upscale_model": ("UPSCALE_MODEL",),
            },
        }
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, height, width, scale_method, bypass, upscale_model=None):
        if bypass:
            return (image,)
        
        if scale_method == "upscale_model":
            if upscale_model is not None:
                out = ImageUpscaleWithModel().execute(upscale_model, image)[0]
                return (out,)
            else:
                return (image,)
        
        out = comfy.utils.common_upscale(
                image.permute(0, 3, 1, 2), width, height, scale_method, "").permute(0, 2, 3, 1)
        
        return (out,)
        
class JANS_LoadImageIndexed:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "folder_path": ("STRING", {"default": ""}),
                "index": ("INT", {"default": 0}),
            },
        }
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, folder_path, index):    
        paths = []
        for ext in IMG_EXTENSIONS:
            pattern = os.path.join(folder_path, f'*{ext}')
            paths.extend(glob.glob(pattern))
    
        paths = sorted(paths)
        
        out_image, out_mask = LoadImage().load_image(paths[index])
        file_name = os.path.basename(paths[index]).split(".")[0]

        return (out_image, out_mask, file_name,)
        
class JANS_ExpandCanvas:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {    
                "image/mask": ("*",),
                "top": ("INT", {"default": 0, "max": MAX_VAL}),
                "bottom": ("INT", {"default": 0, "max": MAX_VAL}),
                "left": ("INT", {"default": 0, "max": MAX_VAL}),
                "right": ("INT", {"default": 0, "max": MAX_VAL}),
                "color": ("STRING",  {"default": "0, 0, 0"}),
            },
        }        
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        for _, t in input_types.items():
            if t not in {"IMAGE", "MASK", "*"}:
                return False
        return True
        
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, **kwargs):
        samples = kwargs["image/mask"]
        top = kwargs["top"]
        bottom = kwargs["bottom"]
        left = kwargs["left"]
        right = kwargs["right"]
        
        is_mask = True if samples.dim() == 3 else False            
        if is_mask:
            samples = samples.unsqueeze(-1)        
        
        b, h, w, c = samples.shape
        out = torch.zeros((b, h + top + bottom, w + left + right, c), dtype=samples.dtype, device=samples.device)        
        
        if is_mask:
            out[:, top : top + h, left : left + w, :] = samples
            out = out.squeeze(-1)
        else:
            color = kwargs["color"]        
            vals = color.replace(" ", "").split(",")
            for i in range(c):
                out[:, :, :, i] = float(vals[i]) / 255.0
                
            out[:, top : top + h, left : left + w, :] = samples
            
        return (out,)
        
class JANS_ParamPresets:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "preset0": ("STRING", {"default": ""}),
                "preset1": ("STRING", {"default": ""}),
                "preset2": ("STRING", {"default": ""}),
                "preset3": ("STRING", {"default": ""}),
                "index": ("INT", {"default": 0, "max": 3}),
                "type": (["int", "float"], {"default": "int"}),
            },
        }
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("params",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, **kwargs):
        str = kwargs[f"preset{kwargs["index"]}"]
        items = str.replace(" ", "").split(",")
        params = eval(f"[ {kwargs["type"]}(item) for item in items ]")
        
        return (params,)

class JANS_IndexAny:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "any": ("*",),
                "index": ("INT", {"default": 0, "max": MAX_VAL}),
            },
        }
    @classmethod
    def VALIDATE_INPUTS(s, input_types):
        return True
        
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("out",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, any, index):
        return (any[index:index+1] if torch.is_tensor(any) else any[index],)        
        
class JANS_MaskedEdge:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "size": ("INT", {"default": 1, "min": 1, "max": MAX_VAL}),
                "position": (["outward", "inward", "center"], {"default": "center"}),
                "color": ("STRING",  {"default": "0, 0, 0"}),
                "hard_corners": ("BOOLEAN", {"default": True}),
            },
        }
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, image, mask, size, position, color, hard_corners):
        mask = utils.normalize_mask_3d(mask)        
        color_vals = color.replace(" ", "").split(",")
        
        out = image.clone()
        fill = torch.zeros_like(out)
        for i in range(len(color_vals)):
            fill[:, :, :, i] = float(color_vals[i]) / 255.0
        
        if position == "outward":
            out_size, in_size = size, 0
        elif position == "inward":
            out_size, in_size = 0, size
        else:
            out_size = math.ceil(size / 2)
            in_size = size - out_size
        
        if hard_corners:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        
        for i in range(mask.shape[0]):
            mask_bin = (mask[i].cpu().numpy() > 0.5).astype(np.uint8)
            
            dilated = cv2.dilate(mask_bin, kernel, iterations=out_size)
            eroded = cv2.erode(mask_bin, kernel, iterations=in_size)
            
            edge = np.clip((dilated - mask_bin) + (mask_bin - eroded), 0.0, 1.0)
            edge_tensor = torch.from_numpy(edge).to(device=image.device, dtype=image.dtype).unsqueeze(-1)
            
            out = (out * (1.0 - edge_tensor) + fill * edge_tensor).clamp(0.0, 1.0)

        return (out,)        
        
class JANS_ConvertRGB:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "color": ("STRING",  {"default": "0, 0, 0"}),
            },
        }
    RETURN_TYPES = ("STRING", "INT",)
    RETURN_NAMES = ("hexadecimal", "decimal")
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, color):
        vals = color.replace(" ", "").split(",")
        hex_val = "".join([f"{int(v):02X}" for v in vals])
        dec_val = int(hex_val, 16)
        
        return (hex_val, dec_val,)
        
class JANS_CleanMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
                "min_area": ("INT", {"default": 24, "min": 0}),
            },
        }    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, mask, min_area):
        mask = utils.normalize_mask_3d(mask)
        samples = mask.clone()
        
        min_area **= 2
            
        for i in range(samples.shape[0]):
            sample_np = (samples[i].cpu().numpy() * 255).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                sample_np, connectivity=8
            )
        
            areas = stats[:, cv2.CC_STAT_AREA]
            valid = areas >= min_area
            valid[0] = False
            keep = valid[labels].astype(np.float32)
        
            keep_tensor = torch.from_numpy(keep).to(device=mask.device, dtype=mask.dtype)
            samples[i] = torch.clamp(samples[i] * keep_tensor, 0, 1)
        
        return (samples,)
        
class JANS_FillHoles:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
                "max_area": ("INT", {"default": 24, "min": 0}),
            },
        }    
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, mask, max_area):
        mask = utils.normalize_mask_3d(mask)
        samples = mask.clone()
        
        max_area **= 2
            
        for i in range(samples.shape[0]):
            sample_np = ((1 - samples[i]).cpu().numpy() * 255).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                sample_np, connectivity=8
            )
            
            areas = stats[:, cv2.CC_STAT_AREA]
            valid = areas <= max_area
            valid[0] = False
            keep = valid[labels].astype(np.float32)
                
            keep_tensor = torch.from_numpy(keep).to(device=mask.device, dtype=mask.dtype)
            samples[i] = torch.clamp(samples[i] + keep_tensor, 0, 1)
        
        return (samples,)
        
class JANS_ImageCompositeAlpha:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "destination": ("IMAGE",),
                "source": ("IMAGE",),
                "mask": ("MASK",),
                "alpha": ("FLOAT", {"default": 1.00, "min": 0.00, "max": 1.00, "step":0.01}),
            },
        }    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""
    
    def execute(self, destination, source, mask, alpha):
        mask = utils.normalize_mask_3d(mask)
        mask_bcast = mask.unsqueeze(-1) * alpha
        
        out = destination * (1 - mask_bcast) + source * mask_bcast
        
        return (out,)
        
class JANS_MaskBlur:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
                "blending_pixels": ("INT", {"default": 32, "min": 0, "max": 2048}),
            },
        }
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, mask, blending_pixels):
        mask = utils.normalize_mask_3d(mask)
        b, h, w = mask.shape        

        out = mask.clone()

        for i in range(b):
            mask_np = mask[i].cpu().numpy()
            
            sigma = blending_pixels / 4.0            
            kernel_size = math.ceil(sigma * 1.5 + 1)    
            kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
        
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            dilated = cv2.dilate(mask_np, kernel, iterations=1)
            blurred = cv2.GaussianBlur(dilated, (kernel_size, kernel_size), sigmaX=sigma / 2)                
            mask_np = np.clip(blurred, 0.0, 1.0)
            
            out[i] = torch.from_numpy(mask_np).to(device=mask.device, dtype=mask.dtype)
        
        return (out,)
        
class JANS_Base64FromClipboard:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "base64_string": ("STRING", {"multiline": True, "default": ""}),
            },
        }
    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    CATEGORY = "JANS"
    DESCRIPTION = ""

    def execute(self, base64_string):
        return (base64_string,)