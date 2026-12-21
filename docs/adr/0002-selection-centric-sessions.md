# Sessions are built around the Current selection, not a dataset

The reference scripts processed one dataset folder at a time. The plugin instead loads every Image in the Experiment that contains the Current selection (one Marker or one Marker pair) into a single stack, and plots all their Groups together. Selections are limited to one Marker or a pair, so a three-marker Image appears under each of its pairs. Exclusions belong to the Cell, not to the selection, because an exclusion usually means bad segmentation: excluding a Cell under one selection excludes it under every other.
