# Carotid calcification toolkit

Tools for preparing cervical spine X-rays for carotid calcification
detection: picking the usable front-on (AP) view from each study, and
preprocessing images in a consistent, reversible way.

## What's here

| folder | what it does |
|---|---|
| `view_filter/` | Picks one AP image per study from the DICOM headers, then groups images with DINOv2 so you can review and drop bad views. |
| `preprocessing/` | Converts DICOM to a normalised image (photometric fix, histogram matching, border crop, CLAHE, resize) and records each step, so annotation masks can be transformed the same way. |
| `toolkit/` | Loads the shared config file. |
| `tests/` | Tests that run on synthetic images. |

Each folder has its own README with more detail.

## Setup

```bash
pip install -r requirements.txt   # install PyTorch for your CUDA version first
cp config.example.yaml config.yaml
pytest
```

Python 3.12. The tests use synthetic images and need no data or internet.
The view filter downloads DINOv2 weights the first time it runs.

Fill in `config.yaml` before running anything. Fields set to `null` are
required, and the loader lists any that are missing. There are no default
settings, because the right values depend on your images.

### What you need

1. Collect your own cervical spine radiographs as DICOM files, and set
   `paths.dicom_root` in `config.yaml`.
2. Fit a reference histogram on your images with
   `preprocessing.fit_reference_histogram`, and save it with
   `save_reference_histogram` to the path in `paths.reference_histogram`.
   Do this before running the view filter, which uses it.
3. Fit cluster centroids on your images with `view_filter.fit_clusters`,
   and save them with `save_centroids` to the path in
   `paths.cluster_centroids`. The two folder READMEs show both steps in full.

## Typical workflow

1. Fit a reference histogram from your images.
2. Select one AP image per study from the headers.
3. Embed and cluster those images, look at the cluster previews, and list
   the clusters to keep in the config.
4. Preprocess the kept images.

## Citation

Developed for:

Dissanayaka A, Dapamede T, Malik J, et al. Deep Learning Detection of
Carotid Calcifications on Cervical Spine Radiographs Predicts Major Adverse
Cardiovascular Events. RSNA 2026.

## License

MIT. See `LICENSE`.
