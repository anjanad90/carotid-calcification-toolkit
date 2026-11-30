# Carotid calcification toolkit

Detecting and segmenting carotid artery calcification on routine cervical
spine AP radiographs. **This first release covers the image side of that:
view selection and preprocessing.** The detection and segmentation stage
will be added in a later release.

The clinical idea is opportunistic screening: these radiographs are already
being taken for unrelated reasons, usually neck pain or trauma, and some of
them happen to show calcification in the carotid arteries. If that can be
measured reliably and automatically, it is cardiovascular risk information
obtained at no additional cost, imaging or radiation dose.

This repository is the **imaging** half of that: getting usable frontal views
out of a mixed archive and preprocessing them consistently, so that whatever
you train on them sees comparable input. It is a stripped, reusable
extraction from a research codebase, rebuilt so it runs on anyone's data.

This pipeline was developed for [the study cited below](#citation). **Model
settings and results are reported there, and not here.** What this repository
publishes is the pipeline: the code, the order of the steps, and the failure
modes worth knowing about. Every size, threshold and schedule is a required
field you fill in from your own data.

## What is here

```
                    a mixed archive of radiographs
                                 |
   +-----------------------------v-----------------------------+
   |  view_filter                                               |
   |    stage 1  headers -> frontal views, one image per study  |
   |    stage 2  DINOv2 embedding -> clusters -> human review    |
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

The stage that finds and outlines the calcification sits after this, and is
not in this release.

Each section has its own README, reads from the one shared config file, and
runs independently.

| section | what it does |
|---|---|
| [`preprocessing/`](preprocessing/README.md) | DICOM to normalised image, with replayable geometry so masks stay aligned |
| [`view_filter/`](view_filter/README.md) | two-stage selection of clean frontal views from a mixed archive |
| `toolkit/` | the config loader |
| `tests/` | synthetic-image tests for every section |

`preprocessing` is used by `view_filter` and is meant to be used by whatever
comes after it. The two uses differ — the encoder path applies both border
crops and no CLAHE, a path that replays geometry onto a mask wants one crop
and CLAHE — but both call the same functions, so they cannot drift apart.

## What is deliberately not here

**No data, and no fitted artefacts.** No images, no annotations, no trained
weights, no clustering centroids, no reference histogram. Those were all
derived from patient data. Everything fitted is produced by code in this
repository from your own images, and `.gitignore` is written to keep it that
way.

**No annotation tooling.** Annotation platforms are short-lived and
installation-specific, so none is wired in here.

**No clinical outcome analysis.** Whether calcification measured this way
predicts cardiovascular events is a separate question, with separate data and
separate statistics. None of that is here.

**No detection or segmentation stage.** It will be added in a later release.
Nothing in this repository depends on it.

**No settings.** Not the clip percentiles, the CLAHE parameters, the border
threshold, the image sizes, the cluster count, the keep-cluster list or the
device exclusion list. Every one of them is a required config field with no
default anywhere in the code, and the loader refuses to run until each is
set, reporting all the gaps at once.

That is a deliberate inconvenience. A value tuned on one image population and
inherited by another does not fail loudly - it produces confident output at an
operating point nobody chose, on a model that may never have been able to
represent the findings in the first place. The settings used in the original
study are reported in the citation below; read them as one worked example,
not as defaults.

The few values that are filled in are fixed by something other than a
dataset: DINOv2's input size, the number of histogram bins, the random seeds
and the worker counts. Each says so where it appears.

## Getting started

```bash
pip install -r requirements.txt       # install torch for your CUDA first
cp config.example.yaml config.yaml    # then fill in the required fields
pytest                                # synthetic images, no data, no network
```

`config.yaml` is gitignored. Fields written as `null` in the example are
required; the loader reports all of them at once rather than one per run.

The rough order of work:

1. Fit a reference histogram from your own images and save it.
2. Scan the archive's headers and select one frontal image per study.
3. Embed and cluster those, review the contact sheets, and write your
   keep-cluster list into the config.
4. Preprocess the images you kept, replaying the geometry onto any
   annotation masks you have.

## Requirements

Python 3.12, with the pinned versions in `requirements.txt` (NumPy, pandas,
SciPy, pydicom, OpenCV, PyTorch, scikit-learn, PyYAML, pytest).

A GPU makes the embedding pass much faster. Everything runs on CPU.

The only part of the toolkit that uses the network is `load_encoder`, which
downloads DINOv2 weights from `torch.hub` on first use. The test suite never
calls it.

## Things worth reading before trusting your results

Each section README explains its own failure modes. Three are worth naming
here because they produce results that look right:

- **Cluster indices mean nothing across fits.** A keep list is only valid for
  the centroids it was reviewed against, and a cluster can keep its index
  while its contents change. See [`view_filter/README.md`](view_filter/README.md).
- **A mask replayed with the wrong geometry does not raise.** It crops to a
  plausible region and trains on misaligned labels. See
  [`preprocessing/README.md`](preprocessing/README.md).
- **A silent exclusion is still an exclusion.** A vendor whose headers the
  view filter cannot read contributes nothing and disappears without an
  error. Read the funnel counts.

## Citation

This pipeline was developed for:

> Dissanayaka A, Dapamede T, Malik J, et al. *Deep Learning Detection of
> Carotid Calcifications on Cervical Spine Radiographs Predicts Major Adverse
> Cardiovascular Events.* RSNA 2026 (abstract).

**Model settings and results are reported there.** If you want to know what
image size, anchor sizes, crop geometry, schedule or operating point the
original work used, that is the place to look; they are not in this
repository, and the values you want are in any case the ones your own data
supports.

Please also cite the dataset or institution whose images you use.

## Licence

Not yet chosen — see `LICENSE`. Until it is replaced, all rights are reserved.
