"""Shared look of all panels: one low-saturation palette, Arial, final-size drawing."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in (Path.home() / ".local/share/fonts").glob("**/Arial*.ttf"):
    font_manager.fontManager.addfont(str(f))
BLUE, BLUE_E = "#C9DAEA", "#5B7FA3"
CORAL, CORAL_E = "#F3D3C4", "#B9755A"
GREEN, GREEN_E = "#CFE3D4", "#5F9072"
PURPLE, PURPLE_E = "#DCD3E8", "#8570A3"
GRAY, GRAY_E = "#E6E8EB", "#8A929C"
INK, GRID, FS = "#000000", "#E3E6EA", 9
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - .5,
    "ytick.labelsize": FS - .5, "legend.fontsize": FS - .5, "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "axes.linewidth": .6,
    "axes.edgecolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handletextpad": .4, "legend.borderaxespad": .2})


def axes(w, h, left, right, bottom, top):
    """Figure of exactly w x h inches with margins given in inches."""
    fig = plt.figure(figsize=(w, h))
    return fig, fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])
