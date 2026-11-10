"""Plot one colored point per affine-ray parameter-grid run.

Run this file from the directory containing ``affine_grid_output``:

    python plot_affine_grid_points.py

The marker position is (log10ga, log10ma). Its color is
log10(max(photon_out[-1], 1.0)). Values below 1 are therefore plotted as 1.
This script uses scatter only; it does not interpolate
or draw colored cells/areas between grid points.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_FOLDER = Path("affine_grid_output_5e28_PBH")
OUTPUT_IMAGE = OUTPUT_FOLDER / "final_photon_out_scatter.png"
POINT_SIZE = 45


def scalar_from_npz(data: np.lib.npyio.NpzFile, key: str) -> float:
    """Read one scalar value from an NPZ entry."""
    values = np.asarray(data[key], dtype=np.float64).reshape(-1)
    if values.size != 1:
        raise ValueError(f"{key!r} is not a scalar")
    return float(values[0])


def final_photon_out_from_npz(data: np.lib.npyio.NpzFile) -> float:
    """Read the last outgoing-photon value, accepting common key names."""
    for key in ("photon_out", "fg_out", "f_out"):
        if key in data.files:
            history = np.asarray(data[key], dtype=np.float64).reshape(-1)
            if history.size == 0:
                raise ValueError(f"{key!r} is empty")
            return float(history[-1])
    raise KeyError("No photon_out, fg_out, or f_out array was found")


def read_output_points(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return log10ga, log10ma, and log10 of the final outgoing photons."""
    log10ga_values = []
    log10ma_values = []
    color_values = []

    result_files = sorted(folder.glob("*.npz"))
    if not result_files:
        raise SystemExit(f"No .npz files found in {folder.resolve()}")

    for result_file in result_files:
        try:
            with np.load(result_file, allow_pickle=False) as data:
                log10ga = scalar_from_npz(data, "log10ga")
                log10ma = scalar_from_npz(data, "log10ma")
                final_photon_out = final_photon_out_from_npz(data)

            if not np.isfinite(log10ga) or not np.isfinite(log10ma):
                raise ValueError("non-finite grid coordinate")
            if not np.isfinite(final_photon_out):
                raise ValueError("photon_out[-1] must be finite")

            # Requested lower floor: all final outgoing-photon values below 1
            # are replaced by 1 before taking the base-10 logarithm.
            final_photon_out = max(final_photon_out, 1.0)

            log10ga_values.append(log10ga)
            log10ma_values.append(log10ma)
            color_values.append(np.log10(final_photon_out))

        except Exception as error:
            warnings.warn(f"Skipping {result_file.name}: {error}")

    if not color_values:
        raise SystemExit("No valid output points were found.")

    return (
        np.asarray(log10ga_values),
        np.asarray(log10ma_values),
        np.asarray(color_values),
    )


def main() -> None:
    if not OUTPUT_FOLDER.is_dir():
        raise SystemExit(
            f"Folder not found: {OUTPUT_FOLDER.resolve()}\n"
            "Put this script next to the affine_grid_output folder."
        )

    log10ga, log10ma, log10_final_photon_out = read_output_points(OUTPUT_FOLDER)

    fig, ax = plt.subplots(figsize=(8, 6.5))

    # Exactly one colored dot for every output file. No filled grid cells.
    points = ax.scatter(
        log10ma,
        log10ga,
        c=log10_final_photon_out,
        s=POINT_SIZE,
        marker="o",
        cmap="viridis",
        edgecolors="none",
    )

    ax.set_ylabel(r"$\log_{10}(g_a)$")
    ax.set_xlabel(r"$\log_{10}(m_a)$")
    ax.set_title(r"Final outgoing photons at $x_{\rm probe}=200$")

    colorbar = fig.colorbar(points, ax=ax, pad=0.02)
    colorbar.set_label(r"$\log_{10}(\max[\mathrm{photon\_out}[-1],1])$")

    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")

    print(f"Plotted {log10ga.size} individual points.")
    print(f"Saved: {OUTPUT_IMAGE.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()
