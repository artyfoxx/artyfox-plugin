# artyfox-plugin
A disjointed set of filters for VapourSynth, I write everything that seems interesting.  
The library is written using AVX2 and FMA3 intrinsics, so processors older than Haswell and Zen 1 are not supported.

## Filters:
* [**BitDepth**](#bitdepth)
* [**Linearize**](#linearize)
* [**Transfer**](#transfer)
* [**Resize**](#resize)
* [**Descale**](#descale)
* [**Convert**](#convert)
* [**Mean**](#mean)
* [**Metric**](#metric)
* [**FixBorder**](#fixborder)
* [**AverageFields**](#averagefields)
* [**UnsharpMask**](#unsharpmask)
* [**MedianBlur**](#medianblur)
* [**RemoveGrain**](#removegrain)
* [**Repair**](#repair)
* [**Convolution**](#convolution)
* [**Expand**](#expand)
* [**Inpand**](#inpand)
* [**Inflate**](#inflate)
* [**Deflate**](#deflate)
* [**Clamp**](#clamp)
* [**MakeDiff**](#makediff)
* [**MergeDiff**](#mergediff)
* [**Binarize**](#binarize)

## BitDepth
`artyfox.BitDepth(clip clip, int bits[, int range="_Range" frame property])`

Converting the bit depth of a clip.
* `clip`: Source clip to be converted to bit depth. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `bits`: The bit depth of the target clip. It can be from `8` to `16` or `32`. When converting from integer to float or vice versa, a color range conversion may also occur, since in the 32-bit float format, the concept of a limited range does not exist. Conversion between integers occurs without regard to range. Downconversion of bit depth from float to integer is done by banker's rounding (half to even), from integer to integer by arithmetic rounding (half up).
* `range`: Specifies the range to use. `vs.RANGE_FULL` - full range, `vs.RANGE_LIMITED` - limited range. By default, it is taken from the `"_Range"` frame property.

## Linearize
`artyfox.Linearize(clip clip[, int gamma="_Transfer" frame property])`

Inverse transfer function (linearization) of the specified color space. For YUV, a simplified procedure is used, based on the assumption that the chroma is much less sensitive to gamma correction than the luma.
It is used for subsequent mathematically correct operations with video in linear color space, such as convolution or resizing.
* `clip`: Source clip to linearize. Must be RGB, YUV or GRAY. 32-bit float sample type only. The range must be converted to full.
* `gamma`: The transfer function that was applied to the video and that needs to be inverted. By default, it is taken from the `"_Transfer"` frame property. Possible values:
  * `vs.TRANSFER_BT709`: `BT.709-6` inverse transfer function.
  * `vs.TRANSFER_BT470_M`: `BT.470-6 System M` inverse transfer function.
  * `vs.TRANSFER_BT470_BG`: `BT.470-6 System B, G` inverse transfer function.
  * `vs.TRANSFER_BT601`: `BT.601-7` and `SMPTE ST 170` inverse transfer function.
  * `vs.TRANSFER_ST240_M`: `SMPTE ST 240M` inverse transfer function.
  * `vs.TRANSFER_IEC_61966_2_4`: `xvYCC` inverse transfer function.
  * `vs.TRANSFER_IEC_61966_2_1`: `sRGB` inverse transfer function.
  * `vs.TRANSFER_BT2020_10`: `BT.2020 10-bit` inverse transfer function.
  * `vs.TRANSFER_BT2020_12`: `BT.2020 12-bit` inverse transfer function.
  * `vs.TRANSFER_ST2084`: `SMPTE ST 2084 (HDR PQ)` inverse transfer function.
  * `vs.TRANSFER_LOG_100`: `Logarithmic (100:1 range)` inverse transfer function.
  * `vs.TRANSFER_LOG_316`: `Logarithmic (100*sqrt(10):1 range)` inverse transfer function.

## Transfer
`artyfox.Transfer(clip clip[, int gamma="_Transfer" frame property])`

Transfer function (gamma correction) to the specified color space. For YUV, a simplified procedure is used, based on the assumption that the chroma is much less sensitive to gamma correction than the luma.
It is used for subsequent mathematically correct operations with video in linear color space, such as convolution or resizing.
* `clip`: Source clip for gamma correction. Must be RGB, YUV or GRAY. 32-bit float sample type only. The range must be converted to full.
* `gamma`: The transfer function to be applied to the video. By default, it is taken from the `"_Transfer"` frame property. Possible values:
  * `vs.TRANSFER_BT709`: `BT.709-6` transfer function.
  * `vs.TRANSFER_BT470_M`: `BT.470-6 System M` transfer function.
  * `vs.TRANSFER_BT470_BG`: `BT.470-6 System B, G` transfer function.
  * `vs.TRANSFER_BT601`: `BT.601-7` and `SMPTE ST 170` transfer function.
  * `vs.TRANSFER_ST240_M`: `SMPTE ST 240M` transfer function.
  * `vs.TRANSFER_IEC_61966_2_4`: `xvYCC` transfer function.
  * `vs.TRANSFER_IEC_61966_2_1`: `sRGB` transfer function.
  * `vs.TRANSFER_BT2020_10`: `BT.2020 10-bit` transfer function.
  * `vs.TRANSFER_BT2020_12`: `BT.2020 12-bit` transfer function.
  * `vs.TRANSFER_ST2084`: `SMPTE ST 2084 (HDR PQ)` transfer function.
  * `vs.TRANSFER_LOG_100`: `Logarithmic (100:1 range)` transfer function.
  * `vs.TRANSFER_LOG_316`: `Logarithmic (100*sqrt(10):1 range)` transfer function.

## Resize
`artyfox.Resize(clip clip, int width, int height[, float src_left=0.0, float src_top=0.0, float src_width=clip.width, float src_height=clip.height, str kernel='bilinear', float b=1/3, float c=1/3, float taps=3.0, str confine='inf', int gamma="_Transfer" frame property])`

Implementation of multiple resize functions using double-precision convolution method in a linear color space. For YUV, a simplified procedure is used, based on the assumption that the chroma is much less sensitive to gamma correction than the luma.
* `clip`: Source clip to resize. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `width`: Target width. Must be integer and match the source clip's subsampling.
* `height`: Target height. Must be integer and match the source clip's subsampling.
* `src_left`: The `x` coordinate of the point where the region to be resized starts. Defaults to `0.0`
* `src_top`: The `y` coordinate of the point where the region to be resized starts. Defaults to `0.0`
* `src_width`: The width of the region to be resized relative to `src_left`. Defaults to the width of the source clip.
* `src_height`: The height of the region to be resized relative to `src_top`. Defaults to the height of the source clip.
* `kernel`: Selecting a kernel for convolution. Possible values:
  * `area`: Area Resize.
  * `bicubic`: Bicubic interpolation.
  * `bilinear`: Bilinear interpolation, used by default.
  * `blackman`: Blackman windowed sinc.
  * `box`: Box interpolation. `taps` must be in the range from 0.5 to 128, the default value is `0.5`.
  * `gauss`: Gaussian kernel. `p` is specified via the `b` parameter. It must be between 1 and 100, the default value is `30.0`. `taps` must be in the range from 1 to 128, the default value is `4.0`.
  * `kaiser`: Kaiser–Bessel windowed sinc. `beta` (`Pi` * `alpha`) is specified via the `b` parameter. It must be between 0 and 32, the default value is `4.0`.
  * `lanczos`: Lanczos windowed sinc.
  * `magic`: Magic Kernel.
  * `magic13`: Magic Kernel Sharp 2013.
  * `magic21`: Magic Kernel Sharp 2021.
  * `nuttall`: Nuttall windowed sinc.
  * `point`: Nearest neighbour interpolation.
  * `sinc`: Bounded sinc function.
  * `spline`: Cubic spline with `taps * 2` sample points.
  * `spline16`: Cubic spline with 4 sample points.
  * `spline36`: Cubic spline with 6 sample points.
  * `spline64`: Cubic spline with 8 sample points.
  * `spline100`: Cubic spline with 10 sample points.
  * `spline144`: Cubic spline with 12 sample points.
* `b`: The `b` parameter in the `bicubic` kernel. Defaults to `1/3`.
* `c`: The `c` parameter in the `bicubic` kernel. Defaults to `1/3`.
* `taps`: Window radius value for `blackman`, `box`, `gauss`, `kaiser`, `lanczos`, `nuttall`, `sinc` and `spline` kernels. It must be between 1 and 128, the default value is `3.0` (except for `gauss` and `box`).
* `confine`: A method for representing pixels that are outside the frame. Possible values:
  * `zero`: Pixels outside the frame are considered zero.
  * `inf`: Pixels outside the frame are replaced with the nearest pixels within the frame, used by default.
  * `mirror`: Pixels outside the frame are considered mirror images of pixels inside the frame.
* `gamma`: The inverse and forward transfer functions. Correction is performed before and after resizing, in order to produce the resize itself in a linear color space. By default, it is taken from the `"_Transfer"` frame property. Possible values:
  * `vs.TRANSFER_BT709`: `BT.709-6` inverse and forward transfer functions.
  * `vs.TRANSFER_BT470_M`: `BT.470-6 System M` inverse and forward transfer functions.
  * `vs.TRANSFER_BT470_BG`: `BT.470-6 System B, G` inverse and forward transfer functions.
  * `vs.TRANSFER_BT601`: `BT.601-7` and `SMPTE ST 170` inverse and forward transfer functions.
  * `vs.TRANSFER_ST240_M`: `SMPTE ST 240M` inverse and forward transfer functions.
  * `vs.TRANSFER_IEC_61966_2_4`: `xvYCC` inverse and forward transfer functions.
  * `vs.TRANSFER_IEC_61966_2_1`: `sRGB` inverse and forward transfer functions.
  * `vs.TRANSFER_BT2020_10`: `BT.2020 10-bit` inverse and forward transfer functions.
  * `vs.TRANSFER_BT2020_12`: `BT.2020 12-bit` inverse and forward transfer functions.
  * `vs.TRANSFER_ST2084`: `SMPTE ST 2084 (HDR PQ)` inverse and forward transfer functions.
  * `vs.TRANSFER_LOG_100`: `Logarithmic (100:1 range)` inverse and forward transfer function.
  * `vs.TRANSFER_LOG_316`: `Logarithmic (100*sqrt(10):1 range)` inverse and forward transfer function.
  * `vs.TRANSFER_LINEAR`: completely disables transfer, resizing occurs directly, in a current color space.

Chroma alignment in YUV with subsampling is performed based on the `"_ChromaLocation"` property. Resize and alignment by fields are not supported.

## Descale
`artyfox.Descale(clip clip, int width, int height[, float src_left=0.0, float src_top=0.0, float src_width=width, float src_height=height, str kernel='bilinear', float b=1/3, float c=1/3, float taps=3.0, str confine='inf', float[] reg=1e-8])`

Descaling via Tikhonov regularization and Cholesky decomposition ($LL^T$) using double-precision deconvolution method.
* `clip`: Source clip to descale. Must be RGB, YUV or GRAY. 32-bit float sample type only.
* `width`: Target width. Must be integer and match the source clip's subsampling.
* `height`: Target height. Must be integer and match the source clip's subsampling.
* `src_left`: The `x` coordinate of the point where the destination region after descaling starts. Defaults to `0.0`
* `src_top`: The `y` coordinate of the point where the destination region after descaling starts. Defaults to `0.0`
* `src_width`: The width of the destination region after descaling relative to `src_left`. Defaults to `width`.
* `src_height`: The height of the destination region after descaling relative to `src_top`. Defaults to `height`.
* `kernel`: Selecting a kernel for deconvolution. Possible values:
  * `area`: Area Resize.
  * `bicubic`: Bicubic interpolation.
  * `bilinear`: Bilinear interpolation, used by default.
  * `blackman`: Blackman windowed sinc.
  * `box`: Box interpolation. `taps` must be in the range from 0.5 to 128, the default value is `0.5`.
  * `gauss`: Gaussian kernel. `p` is specified via the `b` parameter. It must be between 1 and 100, the default value is `30.0`. `taps` must be in the range from 1 to 128, the default value is `4.0`.
  * `kaiser`: Kaiser–Bessel windowed sinc. `beta` (`Pi` * `alpha`) is specified via the `b` parameter. It must be between 0 and 32, the default value is `4.0`.
  * `lanczos`: Lanczos windowed sinc.
  * `magic`: Magic Kernel.
  * `magic13`: Magic Kernel Sharp 2013.
  * `magic21`: Magic Kernel Sharp 2021.
  * `nuttall`: Nuttall windowed sinc.
  * `point`: Nearest neighbour interpolation.
  * `sinc`: Bounded sinc function.
  * `spline`: Cubic spline with `taps * 2` sample points.
  * `spline16`: Cubic spline with 4 sample points.
  * `spline36`: Cubic spline with 6 sample points.
  * `spline64`: Cubic spline with 8 sample points.
  * `spline100`: Cubic spline with 10 sample points.
  * `spline144`: Cubic spline with 12 sample points.
* `b`: The `b` parameter in the `bicubic` kernel. Defaults to `1/3`.
* `c`: The `c` parameter in the `bicubic` kernel. Defaults to `1/3`.
* `taps`: Window radius value for `blackman`, `box`, `gauss`, `kaiser`, `lanczos`, `nuttall`, `sinc` and `spline` kernels. It must be between 1 and 128, the default value is `3.0` (except for `gauss` and `box`).
* `confine`: A method for representing pixels that are outside the frame. Possible values:
  * `zero`: Pixels outside the frame are considered zero.
  * `inf`: Pixels outside the frame are replaced with the nearest pixels within the frame, used by default.
  * `mirror`: Pixels outside the frame are considered mirror images of pixels inside the frame.
* `reg`: Regularization parameters (luma width, luma height, chroma width, chroma height). One parameter is copied to all the others; two are copied to the corresponding chroma axes. Ensures positive definiteness and stability of the solution to the system of equations. Small values ​​can lead to increased noise, quantization artifacts, and ringing. Excessively large values ​​produce a smooth image, suppressing fine details. Default is `1e-8`. Valid range: 2.22e-16 (`sys.float_info.epsilon`) ≤ `reg` < 1.

## Convert
`artyfox.Convert(clip clip, int format[, int matrix="_Matrix" frame property])`

Format conversion. Chroma subsampling is currently supported only for input or output in GRAY. This is a minimal implementation designed specifically for neural networks that only accept RGBS input. All other functionality is implemented for research purposes and does not claim to be useful.
* `clip`: Source clip. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `format`: The format ID of the target clip. You can [take it from here](https://www.vapoursynth.com/doc/pythonreference.html#format).
* `matrix`: The color space matrix of the source clip. By default, it is taken from the `"_Matrix"` frame property. Possible values:
  * `vs.MATRIX_BT709`: `BT.709-6` inverse and forward encoding functions.
  * `vs.MATRIX_FCC`: `FCC` inverse and forward encoding functions.
  * `vs.MATRIX_BT470_BG`: `BT.470-6 System B, G` inverse and forward encoding functions.
  * `vs.MATRIX_ST170_M`: `SMPTE ST 170` inverse and forward encoding functions.
  * `vs.MATRIX_ST240_M`: `SMPTE ST 240` inverse and forward encoding functions.
  * `vs.MATRIX_BT2020_NCL`: `BT.2020 non-constant luminance system` inverse and forward encoding functions.

## Mean
`artyfox.Mean(clip clip[, str mode='am', int plane=0, bool norm=True])`

Calculates the `minimum`, `maximum` and the set mean value for the specified plane of each frame of the clip and stores them in the frame properties. For the 32-bit float sample type, negative pixel values ​​are handled correctly in the `am`, `median`, `limsad`, `simsad`, `tbmsad` and `adtbm` modes; the other modes are not suitable for this usage case due to the mathematics used.
* `clip`: Original clip. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `mode`: Algorithm for finding the mean value of a frame plane. Can take and return the following values:
  * `am`: Arithmetic mean (`arithmetic_mean`). Used by default.
  * `gm`: Geometric mean (`geometric_mean`). Since the logarithm of zero is negative infinity, the lower range for integer is limited to `1`, and for float to `1.1754944e-38`.
  * `agm`: Arithmetic-geometric mean (`arithmetic_geometric_mean`).
  * `hm`: Harmonic mean (`harmonic_mean`). Since division by zero is infinity, the lower range for integer is limited to `1`, and for float to `1.1754944e-38`.
  * `chm`: Contraharmonic mean (`contraharmonic_mean`).
  * `rms`: Root mean square (`root_mean_square`).
  * `rmc`: Root mean cube (`root_mean_cube`).
  * `median`: Median (`median`).
  * `limsad`: Modified sum of absolute differences between the mutual linear (`2 points`) interpolation of the frame fields and the true values ​​of the corresponding pixels; the `minimum` and `maximum` correspond to the minimum and maximum absolute difference between the interpolated and true values ​​of the frame (`linear_interp_msad`).
  * `simsad`: Modified sum of absolute differences between the mutual stable (`6 points`) interpolation of the frame fields and the true values ​​of the corresponding pixels; the `minimum` and `maximum` correspond to the minimum and maximum absolute difference between the interpolated and true values ​​of the frame (`stable_interp_msad`).
  * `tbmsad`: Modified sum of absolute differences between the even and odd lines of the frame; the `minimum` and `maximum` values ​​correspond to the minimum and maximum absolute difference between even and odd lines of the frame (`top_bottom_msad`).
  * `adtbm`: The absolute difference between the arithmetic means of the top and bottom fields of the frame; the `minimum` and `maximum` are the absolute difference between the minimums and maximums of both fields (`abs_diff_top_bottom_means`).
* `plane`: Plane for analysis. Default is `0`.
* `norm`: Normalizes the mean to the 0:1 range (only for integer sample types). Default is `True`.

## Metric
`artyfox.Metric(clip clip0, clip clip1[, str mode='relative', float thr=0.0])`

Compares two video clips and calculates the specified difference metric. The metric is stored as a frame property. The input range is always clamped to 0.0...1.0.
* `clip0`: Original clip. Must be GRAY. 32-bit float sample type only.
* `clip1`: Restored clip. Must be GRAY. 32-bit float sample type only. The width, height and number of frames must match the original clip.
* `mode`: Algorithm for finding the difference between two clips. Can take and return the following values:
  * `relative`: Relative error (`RelativeError`). Used by default.
  * `rmse`: Root mean square error (`RMSE`).
  * `psnr`: Peak signal-to-noise ratio (`PSNR`).
  * `msad`: Modified sum of absolute differences (`MSAD`).
  * `pcc`: Pearson correlation coefficient (`PCC`).
  * `ssim`: Structural similarity index measure (`SSIM`).
* `thr`: The absolute difference threshold above which the difference is considered significant; everything else is set to zero. This allows noise to be filtered out. Doesn't work for `pcc` and `ssim`. The default is `0`.

## FixBorder
`artyfox.FixBorder(clip clip, str[] fix)`

Function for correcting brightness artifacts at frame borders.
* `clip`: The clip that needs correction. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `fix`: A list containing strings with instructions for correction. The string has the following format: "`plane` `axis` `target` `donor` `limit` `shift` `clamp`". The first four values are mandatory.
  * `plane`: The target plane.
  * `axis`: The axis along which the correction is performed. 'x' - columns, 'y' - rows.
  * `target`: The target column/row that needs correction. Counted from the upper left corner of the frame. Can be an integer or several comma-separated numbers. Can be negative, in which case it is counted from the lower right corner.
  * `donor`: The donor column/row on which the correction is based. Counted from the upper left corner of the frame. Can be an integer or several comma-separated numbers. Can be negative, in which case it is counted from the lower right corner.
  * `limit`: Limit on the maximum brightness change. If the value is positive, the brightness cannot rise above or fall, if negative, it cannot fall below the specified value or rise. Specified in 8-bit notation. Default is `0` (no limit). The allowed range of values ​​is from -255 to 255.
  * `shift`: Shifting the zero point of the correction curve relative to the zero of the original range. For YUV, the chroma shift occurs relative to the midpoint of the range (`128 << (bitPerSample - 8)` for integer sample type and `0.0` for float). Specified in 8-bit notation. Default is `0.0`. The allowed range of values ​​is from -19.0 to 279.0 for luma and -146.0 to 146.0 for chroma.
  * `clamp`: Clamps the brightness of the corrected target column/row between the maximum and minimum of the donor column/row. Default is `1` (true).

## AverageFields
`artyfox.AverageFields(clip clip[, float weight=0.5, float[] shift=0.0)`

A function for correcting interlaced fades. It works by averaging the fields of a frame based on their average brightness ratio.
* `clip`: The clip that needs correction. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `weight`: The ratio of the contribution of fields to the resulting clip. 0.0 means the top field remains unchanged, and the bottom field is adjusted based on the top field. 1.0 means the bottom field remains unchanged, and the top field is adjusted based on the bottom field. Anything in between means the fields are mutually adjusted based on the set ratio. Default is `0.5`. The allowed range of values ​​is from 0.0 to 1.0.
* `shift`: Shifting the zero point of the correction curve relative to the zero of the original range. For YUV, the chroma shift occurs relative to the midpoint of the range (`128 << (bitPerSample - 8)` for integer sample type and `0.0` for float). Specified in 8-bit notation. For YUV, a single value specifies only the luma, while two values ​​specify the luma and both chroma components. Default is `0.0`. The allowed range of values ​​is from -19.0 to 279.0 for luma and -146.0 to 146.0 for chroma.

## UnsharpMask
`artyfox.UnsharpMask(clip clip[, int strength=64, int[] radius=3, int threshold=8, str mode='box', bool rounding=False, int[] planes=[0, 1, 2] if clip.format.color_family == vs.RGB else 0])`

A port of `UnsharpMask` from `AviSynth` with a few additions. By default, it completely replicates the original filter's algorithm.
* `clip`: Target clip to receive the unsharp mask. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `strength`: Adjusts the amount of enhancement and attenuation of the unsharp mask effect. Valid range: 1 to 512. Default is `64`.
* `radius`: The blur radius used to create the unsharp mask. It can be a list. This allows to emulate a Gaussian kernel with the desired degree of approximation thanks to the central limit theorem. `radius=[1, 1], mode='box'` is equivalent to `radius=2, mode='stack'`, taking into account the difference in internal rounding. Accordingly, `radius=[2, 1], mode='stack'` is equivalent to a cubic B-spline with `radius=3`. Valid range: 1 to 127. Default is `3`.
* `threshold`: A threshold for the absolute difference between the original and blurred clips, above which the difference is considered significant. Anything less than or equal to this value is passed unchanged. This allows for noise filtering. Specified in 8-bit notation. Valid range: 0 to 255. Default is `8`.
* `mode`: Blur mode:
  * `box`: Box blur, used by default.
  * `stack`: Stack blur (triangular core, linear B-spline). For `radius ≤ 15` a more precise integer implementation with one division is used.
* `rounding`: Rounding mode. `False` - round down (floor), `True` - round half up. Default is `False`.
* `planes`: List of planes for the unsharp mask. Defaults to `[0, 1, 2]` for RGB and `0` for other color families.

## MedianBlur
`artyfox.MedianBlur(clip clip[, int radius=2, int[] planes=[0, 1, 2]])`

Median blur with mathematically correct edge processing.
* `clip`: The clip to which the median blur should be applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `radius`: Blur radius. Radii 1-3 are implemented as separate SIMD functions. The rest are done through universal scalar functions using Huang's algorithm (for 8 bits the histogram is built directly, for 16 bits the Fenwick tree is used, for 32 bits the Treap is used). Valid range: 1 to 127. Default is `2`.
* `planes`: List of planes to be median blurred. By default, all planes are processed.

## RemoveGrain
`artyfox.RemoveGrain(clip clip[, int[] mode=[2, 2, 2]])`

Purely spatial denoising function that includes 30 different modes. Mode 13 through 16 are meant for deinterlacing only, they required interlaced content. In general, the filter is similar to that in the RgTool package, and all changes are aimed at increasing the accuracy and speed of the filter. The border pixels (the first and last row and column) are copied.
* `clip`: The clip to which noise reduction should be applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `mode`: Noise reduction mode. Can be set separately for each plane. If there are more planes than modes specified, the last mode is copied to the remaining planes. Most modes work with 3x3 blocks with the target pixel in the center of the block. Modes 13-16 work with two rows of three pixels, located above and below the target pixel. Supported modes:
  * `-1, 0`: The plane is copied without changes.
  * `1`: Clipped to the range of its 8 neighbours. Same as Undot, but faster (single dots).
  * `2`: Clipped to the range of the second lowest and second highest neighbour (1x2 spots), used by default.
  * `3`: As 2, with the third lowest / highest (3 pixel clusters; some artifact risk).
  * `4`: As 2, with the fourth lowest / highest (up to 2x2 pixel clusters; artifact risk).
  * `5`: Only the 4 line pairs through the center are used. Strong edge protection.
  * `6`: As 5, fair edge protection.
  * `7`: As 5, mild edge protection.
  * `8`: As 5, faint edge protection.
  * `9`: As 5, barely any edge protection. Practically a spatial variant of trbarry's ST Median filter.
  * `10`: Replaced by its nearest neighbour ("very poor denoise sharpener").
  * `11`: 3x3 kernel (1 2 1, 2 4 2, 1 2 1)/16. Better than Blur(1.0).
  * `12`: The same kernel computed with averages, faster; differs from mode 11 by at most 1.
  * `13`: Interpolates the top field (similar to Trbarry's weird bob / Tomsmocomp).
  * `14`: Interpolates the bottom field.
  * `15`: As 13, better quality, slightly slower.
  * `16`: As 14, better quality, slightly slower.
  * `17`: As 4, but with better edge protection (similar to the almost artifact free mode 2). Probably the best mode of all.
  * `18`: As 9, but with better edge protection (what 17 is to 4); far less denoising than 17.
  * `19`: The average of the 8 neighbours (without the center).
  * `20`: The uniform average of the 3x3 pixels. Better than 19 but slower; very similar to Blur(1.58).
  * `21`: Clipped to the range of the averages of the neighbour pairs. Best for cartoons.
  * `22`: As 21, much faster (fastest mode of all).
  * `23`: Fixes small (one pixel wide) haloes.
  * `24`: As 23, considerably more conservative, slightly slower. Preferred.
  * `25`: "Non destructive sharpen".
  * `26`: SmartRGC: based on mode 17, preserves corners but not thin lines.
  * `27`: SmartRGCL: as 26, preserves thin lines as well.
  * `28`: SmartRGCL2: a variant of 27.
  * `29`: SmartRG18: clamp of the central pixel between the minimum of the maximums and the maximum of the minimums of the neighbors.
  * `30`: SoftRG18: clamp of the central pixel between the minimum of the maximums and the maximum of the minimums of pairs of opposite neighbors, to which half of the minimum difference of pairs of neighbors was subtracted and added, respectively.

## Repair
`artyfox.Repair(clip clip0, clip clip1[, int[] mode=[2, 2, 2]])`

Repairs unwanted artifacts from (but not limited to) RemoveGrain. The border pixels are copied from the `clip0`.
* `clip0`: Input clip to be repaired; usually the processed clip. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `clip1`: Input clip; known as the reference clip and it's usually the original unprocessed clip. The width, height, format and number of frames must match the `clip0`.
* `mode`: These modes are similar to the RemoveGrain modes but include the center pixel of the repaired clip for min/max calculation. `c`: the center pixel of the original, `3x3`: the center and its 8 neighbours in the original. Supported modes:
  * `-1, 0`: The plane is copied without changes.
  * `1`: Clipped to the range of the `3x3`. `RemoveGrain(input, mode=n)` = `Repair(input, input, n+1)` for n = 0..3.
  * `2...4`: Clipped to the range of the second (third, fourth) lowest and highest of the `3x3`.
  * `5...9`: As RemoveGrain 5-9 with the center included in each line pair.
  * `10`: Replaced by the pixel of the `3x3` nearest to it.
  * `11`: Same as 1.
  * `12...14`: As RemoveGrain 2, 3, 4 on the 8 neighbours, the range extended to `c`.
  * `15, 16`: As RemoveGrain 5, 6: the line pair is chosen by `c`, the pixel clipped to that line extended to `c`. Mode 16 restores thin lines, with a good chance even their end points.
  * `17, 18`: As RemoveGrain 17, 18, the range extended to `c`.
  * `19`: Clipped to `c` +/- (the smallest difference between c and its neighbours).
  * `20`: As 19, with the second smallest difference.
  * `21`: Clipped to `c` +/- (the smallest distance of `c` to the range of a line pair).
  * `22...24`: As 19, 20, 21 the other way round: the differences are measured from the pixel of the first clip, and `c` is clipped.
  * `25`: Not available. The plane is copied without changes.
  * `26...28`: As RemoveGrain 26, 27, 28, the range extended to `c`.

## Convolution
`artyfox.Convolution(clip clip[, int[] matrix=[1, 1, 1, 1, 1, 1, 1, 1, 1], str mode='square', float divisor=sum(matrix), bool saturate=True, int[] planes=[0, 1, 2]])`

Spatial convolution with additional modes. Unlike standard convolution: there is no bias, the weights in the matrix are only integer, infinity borders are like in `mt_convolution`, the values of the weights and the size of the matrix are limited only by common sense.
* `clip`: The clip to which spatial convolution will be applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `matrix`: The weight matrix for convolution. The number of weights must be odd. For a square matrix, the size of the square's side must also be odd. By default, a 3x3 box blur is used.
* `mode`: Convolution operating mode. Can take the following values:
  * `square`: The matrix is ​​interpreted as square. A 3x3 matrix is processed by a specialized SIMD function, while matrices of larger dimensions are processed by a universal scalar function, used by default.
  * `vertical`: The matrix is ​​interpreted as vertical. Processed by a universal SIMD function.
  * `horizontal`: Матрица интерпретируется как горизонтальная. Processed by a universal SIMD function.
  * `both`: The matrix is ​​interpreted first as vertical, then as horizontal.
  * `sobel`: The `sobel` operator from `mt_edge`. Just a preset for `square`. `matrix`, `divisor`, and `saturate` are ignored.
  * `roberts`: The `roberts` operator from `mt_edge`. Just a preset for `square`. `matrix`, `divisor`, and `saturate` are ignored.
  * `laplace`: The `laplace` operator from `mt_edge`. Just a preset for `square`. `matrix`, `divisor`, and `saturate` are ignored.
  * `cartoon`: The `cartoon` operator from `mt_edge`. Just a preset for `square`. `matrix`, `divisor`, and `saturate` are ignored.
  * `min/max`: The `min/max` operator from `mt_edge`. Processed by a specialized SIMD function. `matrix`, `divisor`, and `saturate` are ignored.
  * `hprewitt`: The `hprewitt` operator from `mt_edge`. Processed by a specialized SIMD function. `matrix`, `divisor`, and `saturate` are ignored.
  * `prewitt`: The `prewitt` operator from `mt_edge`. Processed by a specialized SIMD function. `matrix`, `divisor`, and `saturate` are ignored.
  * `kirsch4`: The four-way `kirsch` operator. Processed by a specialized SIMD function. `matrix`, `divisor`, and `saturate` are ignored.
  * `kirsch8`: The eight-way `kirsch` operator. Processed by a specialized SIMD function. `matrix`, `divisor`, and `saturate` are ignored.
* `divisor`: Divisor for the convolution result. All divisions are performed in `float`, rounding to integers is done using banker's method. By default, it is equal to the sum of the matrix weights or `1.0` if the sum is zero.
* `saturate`: Saturates the division result to within the acceptable format limits. `True` - saturation of the result (used by default), `False` - saturation of the absolute value of the result.
* `planes`: List of planes to be convolved. By default, all planes are processed.

## Expand
`artyfox.Expand(clip clip[, int thr=255, str mode='square', int[] planes=[0, 1, 2]])`

Analogue of `mt_expand` from `MaskTools`. Replaces a pixel with a local maximum of pixels in a neighborhood of unit radius.
* `clip`: The clip to which the filter is applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `thr`: Limits the brightness increase of pixels to the specified threshold. Specified in 8-bit notation. Valid range: 1 to 255. Default is `255`.
* `mode`: Specifies the neighbor selection mode for local maximum search. It can take the following values:
  * `square`: 3x3 square neighbourhood, used by default.
  * `horizontal`: 3x1 horizontal neighbourhood.
  * `vertical`: 1x3 vertical neighbourhood.
  * `both`: A 3-long cross (`horizontal` + `vertical`) neighbourhood.
  * `0 -1 -1 0 0 0 1 0 0 1`: Custom mode, in this case analogous to `both`. Pixels are specified as relative coordinates along the `x` and `y` axes. Pixels outside the frame are replaced with the nearest pixels within the frame.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## Inpand
`artyfox.Inpand(clip clip[, int thr=255, str mode='square', int[] planes=[0, 1, 2]])`

Analogue of `mt_inpand` from `MaskTools`. Replaces a pixel with a local minimum of pixels in a neighborhood of unit radius.
* `clip`: The clip to which the filter is applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `thr`: Limits the brightness decrease of pixels to the specified threshold. Specified in 8-bit notation. Valid range: 1 to 255. Default is `255`.
* `mode`: Specifies the neighbor selection mode for local minimum search. It can take the following values:
  * `square`: 3x3 square neighbourhood, used by default.
  * `horizontal`: 3x1 horizontal neighbourhood.
  * `vertical`: 1x3 vertical neighbourhood.
  * `both`: A 3-long cross (`horizontal` + `vertical`) neighbourhood.
  * `0 -1 -1 0 0 0 1 0 0 1`: Custom mode, in this case analogous to `both`. Pixels are specified as relative coordinates along the `x` and `y` axes. Pixels outside the frame are replaced with the nearest pixels within the frame.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## Inflate
`artyfox.Inflate(clip clip[, int thr=255, int[] planes=[0, 1, 2]])`

Analogue of `mt_inflate` from `MaskTools`. Calculates the local average value, taking into account only neighbors whose value is higher than the pixel value.
* `clip`: The clip to which the filter is applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `thr`: Limits the brightness increase of pixels to the specified threshold. Specified in 8-bit notation. Valid range: 1 to 255. Default is `255`.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## Deflate
`artyfox.Deflate(clip clip[, int thr=255, int[] planes=[0, 1, 2]])`

Analogue of `mt_deflate` from `MaskTools`. Calculates the local average value, taking into account only neighbors whose value is lower than the pixel value.
* `clip`: The clip to which the filter is applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `thr`: Limits the brightness decrease of pixels to the specified threshold. Specified in 8-bit notation. Valid range: 1 to 255. Default is `255`.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## Clamp
`artyfox.Clamp(clip clip, clip bright_limit, clip dark_limit[, int overshoot=0, int undershoot=0, int[] planes=[0, 1, 2]])`

Analogue of `mt_clamp` from `MaskTools`. Forces the value of the `clip` to be between `bright_limit + overshoot` and `dark_limit - undershoot`. Gives unwanted results if `bright_limit + overshoot` < `dark_limit - undershoot`.
* `clip`: The clip to which the clamp is applied. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `bright_limit`: A clip that serves as a source of upper threshold for the clamp. The width, height, format and number of frames must match the original clip.
* `dark_limit`: A clip that serves as a source of lower threshold for the clamp. The width, height, format and number of frames must match the original clip.
* `overshoot`: A value that increases the upper clamp threshold by adding it to `bright_limit`. Specified in 8-bit notation. Valid range: 0 to 255. Default is `0`.
* `undershoot`: A value that decreases the lower clamp threshold by subtracting it from `dark_limit`. Specified in 8-bit notation. Valid range: 0 to 255. Default is `0`.
* `planes`: List of planes to be clamped. By default, all planes are processed.

## MakeDiff
`artyfox.MakeDiff(clip clip0, clip clip1[, int[] planes=[0, 1, 2]])`

Analogue of `mt_makediff` from `MaskTools`. On integer sample types, it behaves exactly like the standard one; on float sample types, it clamps the input and output ranges to the standard limits and aligns the brightness.
* `clip0`: The clip from which `clip1` is subtracted. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `clip1`: The clip to subtract from `clip0`. The width, height, format and number of frames must match the `clip0`.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## MergeDiff
`artyfox.MergeDiff(clip clip0, clip clip1[, int[] planes=[0, 1, 2]])`

Analogue of `mt_adddiff` from `MaskTools`. On integer sample types, it behaves exactly like the standard one; on float sample types, it clamps the input and output ranges to the standard limits and aligns the brightness.
* `clip0`: The clip to which `clip1` is added. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `clip1`: The clip to add to `clip0`. The width, height, format and number of frames must match the `clip0`.
* `planes`: List of planes to be filtered. By default, all planes are processed.

## Binarize
`artyfox.Binarize(clip clip[, int thr=128, str mode='lower', int[] planes=[0, 1, 2]])`

Analogue of `mt_binarize` from `MaskTools`. It transforms soft masks into hard masks. Masks for float sample type are always in the range 0.0...1.0, regardless of plane and color family.
* `clip`: Clip for binarization. Must be RGB, YUV or GRAY. 8-16-bit integer or 32-bit float sample type.
* `thr`: The threshold above which binarization occurs upwards, otherwise downwards. Specified in 8-bit notation. Valid range: 0 to 255. Default is `128`.
* `mode`: The filter's operating mode is determined by the upper and lower binarization thresholds. It works like `std.Expr('x t > a b ?')` , where `t` is the threshold and `a b` is the mode. Possible values: `255 0` (`lower`), `0 255` (`upper`), `0 x`, `x 0`, `0 t`, `t 0`, `t x`, `x t`, `255 x`, `x 255`, `255 t` and `t 255`. Default is `lower`.
* `planes`: List of planes to be binarized. By default, all planes are processed.

## License
This project is licensed under the MIT License - see the LICENSE file for details.
