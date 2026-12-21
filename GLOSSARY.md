# immu_selector

A napari plugin for reviewing immunofluorescence images cell by cell: it quantifies markers per cell, plots them by experimental group, and lets the user exclude bad cells before exporting results.

## Language

### Images and cells

**Image**:
One multichannel microscopy acquisition. Its name lists its Group, Replicate and then its channels in order (`INFa-1_HBsAg_DQ-BSA_DAPI`).
_Avoid_: Sample, file, stack

**Image ID**:
The Group and Replicate part of an Image's name (`INFa-1`); it identifies the Image and its Segmentations.

**Segmentation**:
A label or mask file belonging to one channel of one Image.

**Cell**:
One labelled object in an Image's cell segmentation; the unit every metric and plot point refers to.

**Excluded cell**:
A Cell the user has marked to be left out of plots and statistics; it is still exported, flagged as excluded.
_Avoid_: Deleted cell, removed cell

### Markers

**Marker**:
A biological target imaged in one channel (e.g. LC3, HBsAg, CD63), as opposed to the nuclear stain. Names are case-sensitive: `HBsAg` and `HBsAG` are different Markers.
_Avoid_: Channel, stain

**Nuclear stain**:
The DAPI channel of an Image, used to find Nuclei; never a Marker.
_Avoid_: Nucleus channel

**Membrane stain**:
A channel that outlines cells for cell segmentation (e.g. β-catenin); never a Marker.
_Avoid_: Membrane marker

**Nucleus**:
One labelled object in an Image's nuclear-stain Segmentation.

**Marker pair**:
Two Markers whose colocalization in the same Cells is measured.
_Avoid_: Colocalization pair, channel pair

**Current selection**:
The Marker or Marker pair the user is working on; only Images containing it are loaded.

### Grouping

**Experiment**:
All Images in one input directory; Groups are compared only within one Experiment.
_Avoid_: Dataset, batch

**Group**:
The experimental condition of an Image, taken from its name with the trailing replicate number removed (`NC-1` → `NC`).
_Avoid_: Condition, treatment, class

**Replicate**:
The trailing number in an Image's name that distinguishes Images of the same Group.
