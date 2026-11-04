# JANS (Just Another Node Suite)
Comfyui nodes created for my personal workflows.

## Nodes
**PassAny**: 
If `pass` is enabled, the input is passed through; otherwise, `None` is returned.

**MatchBatch**: 
Make the batch sizes of the input tensor objects match.

**MaskedScale**: 
Scale the masked areas within the image.

**ImageRotate**: 
Rotate the image using `Pillow`.

**MaskRotate**: 
Same as above but for masks.

**SeparateMasks**: 
Split the input mask using `OpenCV`.

**RemoveAlpha**: 
Remove the alpha channel from the input and apply a black background to avoid artifacts.

**CropZeros**: 
Crop away areas with a value of zero (pure black or transparent). Increase `tolerance` for the areas above zero.

**Base64ToMask**: 
Convert Base64 into a mask.

**MaskToBase64**: 
Convert the mask into Base64.

**CropInpaintRegion**: 
Inspired by [lquesada/ComfyUI-Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch).
This node will crop the inpainting regions based on the bounding box of the input masks (multiplied by `context_factor`) and then scale them to the `output_size`. Increasing `blending_pixels` will blur the masks. If `combine_masks_for_bbox` is on, the node will combine the masks before cropping.

**PasteInpaintRegion**: 
Paste the cropped regions back to the image.

**CreateInpaintRef**: 
Stitch a copy of the image above onto itself as the inpainting reference (to keep consistency). If the input is a mask, the node will expand it instead.

**RemoveInpaintRef**: 
Crop out the inpainting reference from the input.

**Detailer**: 
A pipeline that combines the nodes above (with a KSampler).

**TwoPassDetailer**: 
Ditto. But with a second pass.

**TextConcat**: 
Text concatenation node with text replacement.

**MaskReplace**: 
Replace a mask with another one that matches its bounding box. If `decompose_mask` is on, the node will run `SeparateMasks` before the process.

**CombineBatch**: 
Combine tensor objects into one. The input tensors must have the same shape.

**SliceBatch**: 
Slice the input tensor object.

**PreviewImageMask**: 
Preview node with an optional mask input.

**ShapeMask**: 
Create a shape mask.

**TileMask**: 
Create tile masks.

**CropEditor**: 
A simple editor written in JavaScript for cropping the image connected to the node. The image must be loaded first (e.g. via preview node).

**MaskEditor**: 
Similar to the editor above, but used for creating masks.

**MaskDrawer**: 
Another mask editor but used for drawing masks. The drawn mask will be converted into Base64.

**CompareAny**: 
Compare the two inputs and return a boolean.

**MathOps**: 
Perform math operations with the two inputs.

**ScaleWithBypass**: 
Scaling node with a bypass option.

**LoadImageIndexed**: 
Load images from a folder with indices. 
Due to the recent updates, the folder must be located within `/output`, `/input`, or `/temp`.

**ExpandCanvas**: 
Expand the canvas of an image or mask with input color.

**ParamPresets**: 
A simple node that stores parameter presets (parameters are separated by `,`) and returns a `list`.

**IndexAny**: 
Perform indexing with any indexable object.

**MaskedEdge**: 
Create edge lines around the masked area.

**ConvertRGB**: 
Convert RGB value into hexadecimal or decimal.

**CleanMask**: 
Filter out the masked areas smaller than `min_area^2` pixels using `OpenCV`.

**FillHoles**: 
Fill mask holes smaller than `max_area^2` pixels. Similar to the operation above but the filtered tensor is added to the original.

**ImageCompositeAlpha**: 
Image compositing node with an alpha input.

**MaskBlur**: 
The same effect with `blending_pixels` of `CropInpaintRegion`.

**Base64FromClipboard**: 
Convert the image data from the clipboard into Base64.

## Installation
Clone the project, then

```sh
pip install -r requirements.txt
```
