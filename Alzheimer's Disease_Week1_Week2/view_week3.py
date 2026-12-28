"""Browse processed Week 03 MRI volumes or export their central slices."""

import argparse
import csv
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from src.run_files import OUTPUTS
from src.week3_mri_preprocessing import CLIP, IMAGE_ERRORS, spatial_metadata

WEEK3 = OUTPUTS / "week3"
BACKGROUND = "#101822"
ACCENT = "#69dcc9"
TEXT = "#edf3f8"
PLANES = (("Axial", 2, "L", "R"), ("Sagittal", 0, "P", "A"), ("Coronal", 1, "L", "R"))


def scan_paths(folder: Path = WEEK3) -> list[Path]:
    """Use the latest manifest so old runs and smoke tests stay out of the list."""
    manifest = folder / "manifests/orientation_checks.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            paths = [
                Path(row["processed_path"])
                for row in csv.DictReader(stream)
                if row["processed_path"] and row["status"] in ("PROCESSED", "REUSED")
            ]
    else:
        paths = (folder / "processed_mri").rglob("*.nii.gz")
    return sorted((p for p in paths if p.is_file()), key=lambda p: p.name)


def read_scan(path: Path):
    image = nib.load(path)
    info = {}
    affine = spatial_metadata(image.header, info)
    if len(image.shape) != 3 or info["original_orientation"] != "RAS":
        raise ValueError("Select a 3D RAS+ output from Week 03.")
    data = image.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all() or data.min() == data.max():
        raise ValueError("The volume is constant or contains nonfinite voxels.")
    return data, nib.affines.voxel_sizes(affine)


def slice_pixels(data, axis, index):
    # With a lower origin, increasing RAS coordinates point right and up.
    return np.ma.masked_equal(np.take(data, index, axis=axis).T, 0)


class SliceFigure:
    def __init__(self):
        os.environ.setdefault("MPLCONFIGDIR", str(OUTPUTS / ".matplotlib"))
        from matplotlib import colormaps
        from matplotlib.figure import Figure

        self.gray = colormaps["gray"].with_extremes(bad="black")
        self.figure = Figure(figsize=(12, 5.4), facecolor=BACKGROUND)
        self.axes = self.figure.subplots(1, 3)
        self.figure.subplots_adjust(left=0.018, right=0.982, bottom=0.08, top=0.78, wspace=0.045)
        self.filename = self.figure.text(0.02, 0.91, "", fontsize=16, weight="bold", color=TEXT)
        self.geometry = self.figure.text(0.98, 0.91, "", fontsize=10, ha="right", color=ACCENT)
        self.figure.text(0.02, 0.04, "Week 03   /   Normalized MRI", color="#a6b7c8", fontsize=10)

    def load(self, path: Path):
        self.data, spacing = read_scan(path)
        self.filename.set_text(path.name)
        shape = " × ".join(map(str, self.data.shape))
        size = " × ".join(f"{v:.3g}" for v in spacing)
        self.geometry.set_text(f"{shape}   /   {size} mm   /   RAS+")
        low, high = np.percentile(self.data[self.data != 0], CLIP)
        for i, (ax, (_, axis, left, right)) in enumerate(zip(self.axes, PLANES, strict=True)):
            ax.clear()
            ax.set_axis_off()
            dx, dy = np.delete(spacing, axis)
            center = self.data.shape[axis] // 2
            ax.imshow(
                slice_pixels(self.data, axis, center),
                origin="lower",
                cmap=self.gray,
                aspect=dy / dx,
                vmin=low,
                vmax=high,
                interpolation="bilinear",
            )
            for x, label in ((0.045, left), (0.955, right)):
                ax.text(
                    x,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=ACCENT,
                    fontsize=10,
                    weight="bold",
                )
            self.set_slice(i, center)

    def set_slice(self, panel: int, index: int):
        name, axis, _, _ = PLANES[panel]
        ax = self.axes[panel]
        ax.images[0].set_data(slice_pixels(self.data, axis, index))
        ax.set_title(
            f"{name}     {index + 1} / {self.data.shape[axis]}", color=TEXT, fontsize=12, pad=10
        )


def browse(paths: list[Path], start: int):
    import tkinter as tk
    from tkinter import messagebox, ttk

    view = SliceFigure()
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.configure(bg=BACKGROUND)
    root.minsize(760, 440)
    root.geometry(
        f"{min(1200, root.winfo_screenwidth() - 60)}x{min(690, root.winfo_screenheight() - 100)}"
    )

    bar = tk.Frame(root, bg=BACKGROUND)
    bar.pack(fill="x", padx=18, pady=(16, 8))
    picker = ttk.Combobox(bar, state="readonly", values=[p.name for p in paths], width=35)
    counter = tk.Label(bar, bg=BACKGROUND, fg=ACCENT)
    canvas = FigureCanvasTkAgg(view.figure, master=root)
    controls = tk.Frame(root, bg=BACKGROUND)
    controls.pack(side="bottom", fill="x", padx=16, pady=(0, 14))
    canvas.get_tk_widget().pack(fill="both", expand=True)
    sliders = []
    current = start

    def move(panel, value):
        view.set_slice(panel, int(value) - 1)
        canvas.draw_idle()

    def center():
        if not hasattr(view, "data"):
            return
        for slider, (_, axis, _, _) in zip(sliders, PLANES, strict=True):
            count = view.data.shape[axis]
            slider.configure(to=count)
            slider.set(count // 2 + 1)
        canvas.draw_idle()

    def select(index):
        nonlocal current
        index %= len(paths)
        try:
            view.load(paths[index])
        except IMAGE_ERRORS as exc:
            messagebox.showerror("Cannot open MRI", f"{paths[index].name}\n{exc}", parent=root)
            picker.current(current)
            return
        current = index
        picker.current(index)
        root.title(f"Week 03 MRI  |  {paths[index].name}")
        counter.config(text=f"{index + 1} of {len(paths)}")
        center()

    def scroll(event):
        if event.inaxes in view.axes:
            slider = sliders[list(view.axes).index(event.inaxes)]
            slider.set(slider.get() + (1 if event.step > 0 else -1))

    ttk.Button(bar, text="Previous", command=lambda: select(picker.current() - 1)).pack(side="left")
    picker.pack(side="left", padx=10)
    picker.bind("<<ComboboxSelected>>", lambda _: select(picker.current()))
    ttk.Button(bar, text="Next", command=lambda: select(picker.current() + 1)).pack(side="left")
    counter.pack(side="left", padx=12)
    ttk.Button(bar, text="Center slices", command=center).pack(side="right")
    for i in range(len(PLANES)):
        slider = tk.Scale(
            controls,
            from_=1,
            orient="horizontal",
            showvalue=False,
            bg=BACKGROUND,
            troughcolor="#36495e",
            activebackground=ACCENT,
            highlightthickness=0,
            command=lambda value, panel=i: move(panel, value),
        )
        slider.pack(side="left", expand=True, fill="x", padx=8)
        sliders.append(slider)
    canvas.mpl_connect("scroll_event", scroll)
    root.bind("<Prior>", lambda _: select(picker.current() - 1))
    root.bind("<Next>", lambda _: select(picker.current() + 1))
    select(start)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, nargs="?", help="A .nii.gz path or filename")
    parser.add_argument(
        "--preview", action="store_true", help="Save a PNG instead of opening a window"
    )
    args = parser.parse_args()
    paths = scan_paths()
    start = 0
    if args.scan:
        if args.scan.is_file():
            path = args.scan.resolve()
            if path not in paths:
                paths.insert(0, path)
            start = paths.index(path)
        elif args.scan.parent == Path(".") and args.scan.name in [p.name for p in paths]:
            start = next(i for i, path in enumerate(paths) if path.name == args.scan.name)
        else:
            parser.error(f"File not found: {args.scan}")
    if not paths:
        parser.error(f"No processed scans found in {WEEK3}.")
    if args.preview:
        view = SliceFigure()
        view.load(paths[start])
        dest = WEEK3 / "visualizations" / f"{paths[start].name.split('.nii')[0]}_slices.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        view.figure.savefig(dest, dpi=150)
        print(dest)
    else:
        browse(paths, start)


if __name__ == "__main__":
    main()
