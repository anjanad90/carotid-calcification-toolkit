# preprocessing

Turns a DICOM into a normalised 8-bit image, and records the geometry it
applied so that the same crops and resize can be replayed on an annotation
mask.

## Why the geometry is recorded

Both border crops derive their boxes from the image's own intensities. Passing
a mask through the same function would recompute the boxes from the *mask's*
pixel values and land somewhere else entirely. So the image pass records what
it did, and the mask pass replays it:

```python
from preprocessing import (
    PreprocessSettings, preprocess_image, apply_geometry_to_mask,
)

settings = PreprocessSettings.from_config(cfg)
image, params = preprocess_image(
    dcm, reference_hist, out_size=(size, size), settings=settings
)
mask = apply_geometry_to_mask(mask_in_original_coords, params)
```

`apply_geometry_to_mask` raises if the mask does not match the original image
shape recorded in `params`. That check is the point of the function: a mask in
the wrong coordinate frame otherwise crops to a plausible-looking wrong region
and trains a model on misaligned labels without ever raising.

For training, `preprocess_pair` does both in one call and is the safer habit.

## The pipeline

```
photometric fix -> normalise to 0-255 -> histogram match
  -> border crop 1 -> [border crop 2, off by default] -> percentile clip
  -> CLAHE -> resize
```

Intensity steps apply to images only. Geometric steps are recorded.

**MONOCHROME1** images are inverted so bone is bright. Note that this relies on
the DICOM tag being correct. Some units write inverted pixel data while
declaring MONOCHROME2, and no tag anywhere reveals it. Nothing here detects
that; handle it with the device exclusion list in the view filter, and look at
your images.

## Every setting is required

`PreprocessSettings` has no defaults, and neither does `out_size`. There is no
set of preprocessing numbers that is right for every archive, and a value
carried over from someone else's images is silent rather than wrong: the
output still looks like a radiograph. Build the settings from your config,
which is where the decision is recorded:

```python
settings = PreprocessSettings.from_config(cfg)     # raises if a field is null
```

The one exception is `second_border_pass`, which defaults to `False` because
off is the safe state rather than a tuned value.

**The second border crop is off by default and should probably stay off.** A
tighter crop is unsafe on this anatomy: carotid calcifications sit at the
collimated field margin, which is exactly what a border trim cuts, so a crop
tight enough to remove the wasted border can remove real lesions with it. It
fails by deleting findings, not by raising. If you enable it, check it against
your own annotations first.

## The reference histogram

Histogram matching maps every image onto one common intensity distribution, so
films from different vendors and exposures arrive at the model comparable.

**No reference histogram ships with this repository.** It is fitted from a
specific set of patient images and belongs to them. Fit your own:

```python
import pydicom
from preprocessing import fit_reference_histogram, save_reference_histogram

images = (pydicom.dcmread(p) for p in some_paths)
hist = fit_reference_histogram(images)
save_reference_histogram(hist, "outputs/reference_histogram.npy")
```

Then set `paths.reference_histogram` in `config.yaml`.

Which images you fit from matters much less than never changing it under a
trained model. Swapping the reference shifts every input distribution and
quietly degrades a model trained against the old one. **If you refit, retrain.**

## Metrics

`dice`, `iou` and `pixel_confusion` compare two masks that are already in the
same frame. Two empty masks score Dice 0, not 1 — scoring an empty prediction
against an empty truth as perfect inflates the mean over any set containing
negatives. Decide how you want true negatives counted rather than inheriting
that from a helper. Rates with a zero denominator come back as `nan` rather
than 0, for the same reason.

## Configuration

Read from the `preprocessing` section of `config.yaml`:

| key | required | meaning |
|---|---|---|
| `clip_percentiles` | yes | percentile clip before CLAHE |
| `clahe_clip_limit` | yes | CLAHE contrast limit |
| `clahe_tile_grid` | yes | CLAHE tile grid |
| `border_removal_threshold_pct` | yes | intensity threshold for the content box, as a percentage of the image maximum |
| `second_border_pass` | no | enable the tighter second crop (see above); off by default |

OpenCV's documentation gives its own defaults for the CLAHE parameters, and
they are a reasonable place to start. They are not written into this
repository, because a starting point presented as a default gets shipped
unexamined.

`PreprocessSettings.from_config(cfg)` builds the settings object.

## Tests

```
pytest tests/test_preprocessing.py
```

Synthetic images only. No data, no network.
