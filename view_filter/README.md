# view_filter

Pulls clean frontal (AP) cervical spine radiographs out of a mixed archive, in
two stages: a header rule, then an appearance-based cluster filter.

```
DICOM tree
  |
  |  stage 1  headers.py        read headers, classify view, one image per study
  v
frontal candidates
  |
  |  stage 2  encoding.py       embed with DINOv2, cluster, write contact sheets
  v
clusters  --->  human review  --->  keep list in config.yaml
  |
  |  keep.py                    apply keep list + device exclusions
  v
kept images (+ an auditable exclusion reason for every dropped one)
```

## Why two stages

Stage 1 is cheap: headers only, no pixels, so it runs over a whole archive
quickly. It is also unreliable on its own. `ViewPosition` and
`SeriesDescription` are often blank or wrong, and a film labelled AP is
routinely a lateral or an open-mouth odontoid view.

Stage 2 looks at the images. It does not classify them: it groups them by
appearance and hands you contact sheets. **You** decide which groups are
usable. That decision cannot be automated away, because clusters track vendor,
exposure and collimation as well as view.

## Stage 1: headers

```python
from view_filter import scan_tree, select_ap_images

headers = scan_tree(cfg.path("paths.dicom_root"), layout="nested", workers=8)
frontal = select_ap_images(headers, unit="study")
```

Only non-identifying header fields are read: view, description, body part,
model, dimensions, photometric interpretation and the three UIDs. No names, no
dates, no accession numbers, no institution or station fields.

**Check the `AMBIGUOUS` count and break it down by manufacturer before
trusting the output.** A vendor that writes neither `ViewPosition` nor
`SeriesDescription` contributes nothing and disappears without an error. That
is a silent exclusion of an entire device population, and the only sign of it
is a count.

**One image per study is chosen by `(SeriesNumber, InstanceNumber,
SOPInstanceUID)`, and that ordering is not incidental.** Selecting in
filesystem order, which is what `rglob` hands you and what is easy to write
by accident, picks an arbitrary image, which on cervical spine series lands on
an odontoid or open-mouth view a large fraction of the time. Those show no
carotid region at all. The UID tiebreak makes the choice reproducible instead
of dependent on directory order.

## Stage 2: embedding and clustering

```python
import numpy as np
from preprocessing import PreprocessSettings
from view_filter import encoder_input, load_encoder, embed_array, fit_clusters, \
                        assign_clusters, save_centroids, contact_sheet

settings = PreprocessSettings.from_config(cfg)
k = cfg.require("view_filter.n_clusters")

batch = np.stack([
    encoder_input(
        dcm, reference_hist,
        image_size=cfg.require("view_filter.image_size"),
        settings=settings,
    )
    for dcm in datasets
])
encoder = load_encoder(cfg.get("view_filter.encoder_name"), device="cuda")
embeddings = embed_array(
    batch, encoder,
    batch_size=cfg.require("view_filter.batch_size"),
    device="cuda",
)

centroids = fit_clusters(embeddings, n_clusters=k, seed=42)
save_centroids(centroids, "outputs/centroids.npz", encoder_name="dinov2_vits14")

labels = assign_clusters(embeddings, centroids)
for c in range(k):
    contact_sheet([displays[i] for i in np.where(labels == c)[0][:20]],
                  f"outputs/cluster_{c:02d}.png")
```

`load_encoder` is the only function in this toolkit that uses the network.

`n_clusters` and `image_size` are required and have no defaults. Both change
what the clusters separate, so both invalidate a keep list reviewed against
an earlier fit. Pick `n_clusters` by fitting, looking at the contact sheets,
and refitting if one group holds both usable and unusable views.

**No centroids ship with this repository.** They are fitted from a specific
set of images, and cluster indices are arbitrary labels from one fit: index 4
in your fit has no relationship to index 4 in anyone else's.

That has three consequences, and ignoring any of them produces a filter that
keeps the wrong images without complaining:

- a keep list is only valid for the centroids it was reviewed against;
- re-review after any refit, including a refit with a different seed;
- re-review if the image population changes. A cluster can keep its index and
  change its contents entirely when new data arrives.

Use `assign_clusters` to place new images onto existing centroids. Refitting
renumbers everything and voids the keep list.

Preprocessing here applies **both** border crops and no CLAHE, which is what
the encoder was run with. A path that has to replay the geometry onto an
annotation mask wants the opposite, the first crop only and CLAHE applied, so
the two are deliberately different. Both call the same helpers in
`preprocessing/`, so they cannot drift apart.

## Applying the decision

```python
from view_filter import apply_keep_rule, keep_funnel

decided = apply_keep_rule(
    frame,
    keep_clusters=cfg.require("view_filter.keep_clusters"),
    excluded_device_models=cfg.require("view_filter.excluded_device_models"),
)
print(keep_funnel(decided))
```

Nothing is dropped. Four columns are added, `keep_cluster`,
`is_excluded_device`, `exclude_reason` and `keep`, so the funnel is auditable
and an exclusion can be reversed without recomputing anything. Each row gets
exactly one reason, with the cluster rule taking precedence, so the reasons
sum to the total.

**Run `keep_funnel` and read it.** A rule that drops far more or far less than
you expected is cheap to catch here and expensive to catch after training.

### The device exclusion

`excluded_device_models` is required and has no default; `[]` is a valid
answer, but it has to be written down.

It exists because some units write inverted pixel data, dark bone on a light
background, while declaring otherwise, with no tag anywhere revealing it. A
model trained on normal films does not see those images correctly, and nothing
raises.

Excluding the device is deliberately cruder than detecting inversion from
pixel statistics, and that is the point. A statistical test has to separate a
handful of inverted films from tens of thousands of correct ones; at any
threshold catching most inverted films it also flags a large multiple of
correct ones, because it over-calls on tightly collimated images that have no
dark border to measure. Excluding a device catches every film it produced, at
a cost you can count and report.

Find these devices in your own data. Do not inherit a list.

## Configuration

| key | required | meaning |
|---|---|---|
| `view_filter.keep_clusters` | yes | clusters your review judged usable |
| `view_filter.excluded_device_models` | yes | `[]` is a valid answer, but write it down |
| `view_filter.n_clusters` | yes | k for k-means |
| `view_filter.image_size` | yes | size before the encoder resize |
| `view_filter.batch_size` | yes | as your GPU allows |
| `view_filter.encoder_name` | no | torch.hub model name |
| `view_filter.encoder_input_size` | no | fixed by the encoder: a multiple of the patch size, 14 for ViT-S/14 |
| `view_filter.random_seed`, `workers` | no | |
| `dicom.layout`, `dicom.ap_keywords`, `dicom.non_ap_keywords` | no | stage 1 inputs |

## Tests

```
pytest tests/test_view_filter.py
```

Synthetic images, and a stub encoder in place of DINOv2, so the suite needs no
data and no network.
