# Carotid calcification toolkit

Finding carotid artery calcification on routine cervical spine AP
radiographs. These films are taken for unrelated reasons, usually neck pain
or trauma, so any cardiovascular risk information in them comes at no extra
imaging or radiation dose.

**This first release covers the image side: selecting usable frontal views
from a mixed archive, and preprocessing them consistently.** The detection
and segmentation stage will be added in a later release.

## What is here

```
                    a mixed archive of radiographs
                                 |
   +-----------------------------v-----------------------------+
   |  view_filter                                               |
   |    stage 1  headers -> frontal views, one image per study  |
   |    stage 2  DINOv2 embedding -> clusters -> human review   |
   +-----------------------------+-----------------------------+
                                 |  images worth processing
   +-----------------------------v-----------------------------+
   |  preprocessing                                             |
   |    photometric fix, histogram match, border crop,          |
   |    CLAHE, resize - with the geometry recorded so the same  |
   |    transform can be replayed onto annotation masks         |
   +-----------------------------+-----------------------------+
                                 |
            normalised images, and masks in the same frame
```

| section | what it does |
|---|---|
| [`view_filter/`](view_filter/README.md) | selects clean frontal views: a header rule, then DINOv2 clustering for human review |
| [`preprocessing/`](preprocessing/README.md) | DICOM to normalised image, recording the geometry so masks stay aligned |
| `toolkit/` | the config loader |
| `tests/` | synthetic-image tests for both sections |

Each section has its own README, reads from the one shared config file, and
runs on its own. Each README also lists that section's failure modes, which
are worth reading before trusting any output.

## Running it

```bash
pip install -r requirements.txt       # install torch for your CUDA first
cp config.example.yaml config.yaml    # then fill in the required fields
pytest                                # synthetic images, no data, no network
```

Python 3.12, with the pinned versions in `requirements.txt`: NumPy, pandas,
SciPy, pydicom, OpenCV, PyTorch, scikit-learn, PyYAML, pytest. Everything
runs on CPU; a GPU makes the embedding pass much faster. The only part that
uses the network is `load_encoder`, which fetches DINOv2 weights from
`torch.hub` on first use. The tests never call it.

`config.yaml` is gitignored. Fields written as `null` in the example are
required, and the loader reports all the missing ones at once.

The order of work:

1. Fit a reference histogram from your own images and save it.
2. Scan the archive's headers and select one frontal image per study.
3. Embed and cluster those, review the contact sheets, and write your
   keep-cluster list into the config.
4. Preprocess the images you kept, replaying the geometry onto any
   annotation masks you have.

## What is not included

**No data and no fitted artefacts.** No images, no annotations, no trained
weights, no centroids, no reference histogram. All of those are derived from
patient data. Everything fitted is produced by code here from your own
images, and `.gitignore` keeps it that way.

**No settings.** Not the clip percentiles, the CLAHE parameters, the border
threshold, the image sizes, the cluster count, the keep-cluster list or the
device exclusion list. Each is a required config field with no default
anywhere in the code. A value tuned on one image population and inherited by
another does not fail loudly: it produces confident output that nobody chose.
The settings the original study used will be reported in the forthcoming
manuscript.

The few values that are filled in are fixed by something other than a
dataset: DINOv2's input size, the number of histogram bins, the random seeds
and the worker counts. Each says so where it appears.

**No detection or segmentation stage**, no annotation tooling, and no
clinical outcome analysis.

## Citation

This pipeline was developed for:

> Dissanayaka A, Dapamede T, Malik J, et al. *Deep Learning Detection of
> Carotid Calcifications on Cervical Spine Radiographs Predicts Major Adverse
> Cardiovascular Events.* RSNA 2026 (abstract).

The abstract does not report the model settings; those will be in the
forthcoming manuscript. Please also cite the dataset or institution whose
images you use.

## Licence

Not yet chosen. See `LICENSE`: until it is replaced, all rights are reserved.
