# immu_selector

A napari plugin for reviewing immunofluorescence images cell by cell. It quantifies one Marker or a Marker pair per cell, plots the results by experimental Group, links plot points and cells both ways, lets you exclude bad cells, and exports the results when you're done.

Terms in this README (Image, Image ID, Marker, Group, …) are defined in [GLOSSARY.md](GLOSSARY.md).

## Input directory

One flat directory is one Experiment: Groups are compared only within it. Each Image and its segmentations always sit in the same directory.

You can open an Experiment directly, or any directory above it (for example `data/`, with Experiments nested by date). The plugin then lists every subfolder that contains Images, and you pick which Experiment to work on, one at a time.

```
my_experiment/
├── INFa-1_HBsAg_DQ-BSA_DAPI.tif    ← Image (multichannel)
├── INFa-1_ch0_HBsAg.tif            ← HBsAg marker mask
├── INFa-1_ch1_DQ-BSA.tif           ← DQ-BSA marker mask
├── INFa-1_nucleus.tif              ← nucleus labels
├── INFa-1_cell.tif                 ← cell labels
├── NC-1_HBsAg_DQ-BSA_DAPI.tif
├── NC-1_ch0_HBsAg.tif
├── …
└── .immu_selector/
    └── session.json                ← written by the plugin (see below)
```

`.tif` and `.tiff` are both accepted.

### Images

One multichannel TIFF per Image, named:

```
<Group>-<Replicate>_<channel 0>_<channel 1>_…_<channel N>.tif
```

- **Image ID**: everything before the first `_` (`INFa-1`). It must be unique within the directory.
- **Group** and **Replicate**: the Image ID is split at the last `-` followed only by digits. `INFa-1` → Group `INFa`, Replicate `1`; `Bay11-7082+P3C-10` → Group `Bay11-7082+P3C`, Replicate `10`. File names are used as they are, typos included. If the hyphen is missing, all trailing digits are taken as the Replicate (`NC10` → Group `NC`, Replicate `10`) and the plugin shows a notice. An Image ID that doesn't end in a number is reported and skipped.
- **Channel list**: the names after the first `_`, separated by `_`, in the same order as the channels in the file. Channel names must not contain `_`: write `AO-red`, not `AO_red`. If the number of names doesn't match the file's channel count, or a name appears twice, the Image is reported and skipped.
- **Marker names are case-sensitive**: `HBsAg` and `HBsAG` are different Markers.
- The nuclear stain must be named `DAPI`. An Image without it is still loaded, with a warning.
- Images are **2D**: channels × height × width. Z-stacks are rejected.

### Segmentations

All in the same directory, keyed by Image ID:

| File | Content |
|---|---|
| `<Image ID>_ch<N>_<Marker>.tif` | Binary mask of the Marker (non-zero = positive) |
| `<Image ID>_nucleus.tif` | Nucleus label image: each nucleus has its own integer ID, 0 = background |
| `<Image ID>_cell.tif` | Cell label image: each cell has its own integer ID, 0 = background |

`<N>` is the 0-based channel index in the Image's channel list, and `<Marker>` is that channel's name. If the two contradict each other, the mask is ignored with a warning.

A Membrane stain (e.g. β-catenin) is only used to create the `_cell` file, so it has no `_ch<N>_…` file of its own. That's how the plugin tells it apart from a Marker: **a channel is a selectable Marker only if it isn't DAPI and has its own `_ch<N>_<Marker>` mask.**

Segmentations are 2D and must have the same height and width as their Image.

### Pixel size

The lateral pixel size (µm), used for the nucleus distance, is read from each Image's own OME-TIFF metadata. An Image without a pixel size or a `_nucleus` file is still loaded, with a warning and a blank distance.

## What the plugin does

1. **Select**: pick one Marker or a Marker pair (with a swap button for pair order). Every Image containing it is loaded into a stack. Channels are aligned by Marker name, and smaller Images are zero-padded. Images that lack a segmentation they need, or have a file that can't be read, are skipped and listed in a warning; the others still load. Only the measurements stay in memory; the pictures are read from the Image files again as you move through the stack, so keep the directory available. Loading runs in the background and can be cancelled; the previous selection is closed first, to save memory.
2. **Compute** the per-cell metrics:
   - **Per Marker**: mean, median, std, positive area, RawIntDen and nucleus distance.
   - **Per Marker pair**: IoU, Pearson, Spearman and ratio of means.
3. **Plot**: one plot at a time in a dock widget, with previous/next buttons and a dropdown. Color and shape both mark the Group.
4. **Select cells both ways**: click a point to jump to its Cell in the viewer, or click a Cell to highlight all its points.
5. **Exclude** bad Cells (`X` or the Exclude button). An exclusion applies to the Cell in every selection, and you can undo it.
6. **Export** at the end the selection that is loaded, below a folder you choose, in `<Experiment>/<Marker>[_<Marker>]/`: `cells/<Image ID>.csv` (with an `excluded` column; metric columns always name their Marker or Marker pair, e.g. `mean_HBsAg`, `IoU_HBsAg_DQ-BSA`), every plot in `plots/` as PNG, and `cell_correlation.csv` for a Marker pair. Excluded Cells are flagged in the cell CSVs and left out of the plots and the correlation table.

### Session file

Progress (exclusions, last selection) is saved automatically after every change to `.immu_selector/session.json` inside the input directory, and reopening the directory resumes from it: exclusions are back at once, and the last selection is preselected, ready to load. If saving fails, the dock says so. If the cell segmentation was redone since, the plugin lists the exclusions to check. A session file that can't be read is kept under another name, never overwritten. No CSVs or plots are written until you export.

## License

[BSD-3-Clause](LICENSE), © 2026 Lennart Kowitz
