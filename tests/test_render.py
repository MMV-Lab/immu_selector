import itertools

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from immu_selector.plots import GroupStyle, selection_plots
from immu_selector.render import draw

NAMES = ["Bay11-7082", "Bay11-7082+P3C", "NC", "P3C", "Rapamycin", "Rapamycin+P3C",
         "SB203580", "SB203580+P3C", "SP600125", "SP600125+P3C", "U0126", "U0126+P3C"]


def label_boxes(figure):
    """The corners of every visible Group name, per panel, in pixels."""
    renderer = FigureCanvasAgg(figure).get_renderer()
    figure.draw(renderer)
    for ax in figure.axes:
        yield [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()], renderer


def overlaps(a, b, renderer):
    """Whether two equally rotated names overlap, measured across the text."""
    import numpy as np

    angle = np.deg2rad(a.get_rotation())
    (xa, ya), (xb, yb) = (t.get_transform().transform(t.get_position()) for t in (a, b))
    if angle == 0:
        return a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer))
    height = a.get_fontsize() * a.get_figure().dpi / 72
    return abs((xb - xa) * np.sin(angle) - (yb - ya) * np.cos(angle)) < height


@pytest.mark.parametrize("count", [3, 7, 12])
@pytest.mark.parametrize("size", [(3.5, 6), (6, 6.6), (12, 5)])
def test_group_names_never_overlap_and_stay_inside(count, size):
    groups = sorted(NAMES)[:count]
    rows = [
        {"image_id": f"{g}-1", "group": g, "replicate": 1, "cell_id": i,
         "mean_A": i, "median_A": i, "std_A": i, "median_distance_A": i}
        for g in groups for i in (1, 2, 3)
    ]
    style = GroupStyle.for_groups(groups)
    for plot in selection_plots(("A",), rows, style.groups):
        figure = Figure(figsize=size, dpi=100)
        drawing = draw(figure, plot, style)
        assert drawing.highlight(("NC-1", 1)) == len(plot.categories) * ("NC" in groups)
        shown = 0
        for labels, renderer in label_boxes(figure):
            shown += len(labels)
            for a, b in itertools.pairwise(labels):
                assert not overlaps(a, b, renderer), (a.get_text(), b.get_text())
            for label in labels:
                box = label.get_window_extent(renderer)
                assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= figure.bbox.width + 1
        assert shown >= count
