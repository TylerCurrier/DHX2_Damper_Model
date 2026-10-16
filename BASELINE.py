
# DHX2_DAMPER_MODEL - BASELINE.py
# Tyler Currier
# September 15, 2026
# 49ers Racing IC - Vehicle Dynamics x

import numpy as np
import pandas as pd
from pathlib import Path
import re


# === File Locator ===

REPO_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = REPO_FOLDER / "DATA_BASELINE"

# Change these to match the actual column names in your CSVs
FORCE_COLUMN = "Force"
VELOCITY_COLUMN = "Velocity"


# === Regression Array ===

# Dimensions:
# coefficients[shock, valve, speed, direction, coefficient]
#
# shock:       0-7 -> F1-F8
# valve:       0-4
# speed:       0-2 -> 2, 4, 6 IPS
# direction:   0 = compression, 1 = rebound
# coefficient: 0 = a, 1 = b, 2 = c

coefficients = np.full((8, 5, 3, 2, 3), np.nan)

speed_index = {
    2: 0,
    4: 1,
    6: 2
}


# === File Processing ===

for file in DATA_FOLDER.glob("F*-*-*.csv"):

    match = re.fullmatch(r"F(\d+)-(\d+)-(\d+)\.csv", file.name)

    if not match:
        print(f"Skipping invalid filename: {file.name}")
        continue

    shock = int(match.group(1))
    valve = int(match.group(2))
    speed = int(match.group(3))

    # Validate filename parameters
    if not (1 <= shock <= 8):
        print(f"Skipping invalid shock number: {file.name}")
        continue

    if not (0 <= valve <= 4):
        print(f"Skipping invalid valve position: {file.name}")
        continue

    if speed not in speed_index:
        print(f"Skipping invalid speed: {file.name}")
        continue

    shock_index = shock - 1
    speed_idx = speed_index[speed]

    # Load CSV
    data = pd.read_csv(file)

    force = pd.to_numeric(data[FORCE_COLUMN], errors="coerce")
    velocity = pd.to_numeric(data[VELOCITY_COLUMN], errors="coerce")

    # Remove invalid rows
    valid = (
            np.isfinite(force.to_numpy())
            & np.isfinite(velocity.to_numpy())
    )

    force = force[valid]
    velocity = velocity[valid]

    # Separate compression and rebound by velocity sign
    direction_masks = {
        0: velocity > 0,  # Compression
        1: velocity < 0   # Rebound
    }

    for direction_idx, mask in direction_masks.items():

        direction_force = force[mask]
        direction_velocity = velocity[mask]

        # A quadratic fit needs at least 3 distinct velocity values
        if len(direction_velocity) < 3 or direction_velocity.nunique() < 3:
            direction_name = (
                "Compression" if direction_idx == 0 else "Rebound"
            )
            print(
                f"Insufficient data for {direction_name}: "
                f"{file.name}"
            )
            continue

        # Fit Force = a*Velocity^2 + b*Velocity + c
        a, b, c = np.polyfit(direction_velocity, direction_force, 2)

        # Store coefficients
        coefficients[
            shock_index,
            valve,
            speed_idx,
            direction_idx
        ] = [a, b, c]

        direction_name = (
            "Compression" if direction_idx == 0 else "Rebound"
        )

        print(
            f"{file.name} | {direction_name} -> "
            f"a={a:.6g}, b={b:.6g}, c={c:.6g}"
        )


print("\nRegression processing complete.")

valid_fits = np.count_nonzero(
    np.isfinite(coefficients[..., 0])
)
print(f"Valid regressions: {valid_fits}/240")






# ============================================================
# INTERACTIVE DAMPER MATCHING VIEWER
# ============================================================

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# === Configuration ===

SHOCKS = range(1, 9)
VALVES = range(5)
SPEEDS = [2, 4, 6]

SPEED_INDEX = {2: 0, 4: 1, 6: 2}
DIRECTION_INDEX = {
    "Compression": 0,
    "Rebound": 1
}

# Number of evaluation points used to compare the curves
NUM_POINTS = 200


# === Main Window ===

root = tk.Tk()
root.title("DHX2 Damper Matching Viewer")
root.geometry("1200x850")

controls = ttk.Frame(root, padding=10)
controls.pack(fill="x")

# Valve dropdown
ttk.Label(controls, text="Valve Position:").pack(side="left", padx=5)

valve_var = tk.StringVar(value="0")
valve_menu = ttk.Combobox(
    controls,
    textvariable=valve_var,
    values=[str(v) for v in VALVES],
    state="readonly",
    width=8
)
valve_menu.pack(side="left", padx=5)

# Direction dropdown
ttk.Label(controls, text="Direction:").pack(side="left", padx=5)

direction_var = tk.StringVar(value="Compression")
direction_menu = ttk.Combobox(
    controls,
    textvariable=direction_var,
    values=list(DIRECTION_INDEX.keys()),
    state="readonly",
    width=15
)
direction_menu.pack(side="left", padx=5)

# Speed dropdown
ttk.Label(controls, text="Speed (IPS):").pack(side="left", padx=5)

speed_var = tk.StringVar(value="2")
speed_menu = ttk.Combobox(
    controls,
    textvariable=speed_var,
    values=[str(s) for s in SPEEDS],
    state="readonly",
    width=8
)
speed_menu.pack(side="left", padx=5)


# === Plot ===

figure = Figure(figsize=(10, 5), dpi=100)
ax = figure.add_subplot(111)

canvas = FigureCanvasTkAgg(figure, master=root)
canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)


# === Matching Results Table ===

results_frame = ttk.LabelFrame(
    root,
    text="Damper Matching Results",
    padding=10
)
results_frame.pack(fill="x", padx=10, pady=10)

median_label = ttk.Label(
    results_frame,
    text="Median representative: calculating..."
)
median_label.pack(anchor="w", pady=(0, 8))

columns = (
    "shock",
    "signed",
    "mae",
    "max_dev",
    "percent"
)

table = ttk.Treeview(
    results_frame,
    columns=columns,
    show="headings",
    height=8
)

table.heading("shock", text="Damper")
table.heading("signed", text="Mean Signed Deviation")
table.heading("mae", text="Mean Absolute Deviation")
table.heading("max_dev", text="Maximum Absolute Deviation")
table.heading("percent", text="Mean Absolute Deviation (%)")

table.column("shock", width=100, anchor="center")
table.column("signed", width=190, anchor="center")
table.column("mae", width=190, anchor="center")
table.column("max_dev", width=200, anchor="center")
table.column("percent", width=200, anchor="center")

table.pack(fill="x")


# === Update Viewer ===

def update_viewer(*args):

    valve = int(valve_var.get())
    speed = int(speed_var.get())
    direction_name = direction_var.get()

    speed_idx = SPEED_INDEX[speed]
    direction_idx = DIRECTION_INDEX[direction_name]

    ax.clear()

    for item in table.get_children():
        table.delete(item)

    # --------------------------------------------------------
    # Collect regressions and velocity ranges for all shocks
    # --------------------------------------------------------

    curves = {}
    velocity_ranges = {}

    for shock in SHOCKS:

        shock_idx = shock - 1

        a, b, c = coefficients[
            shock_idx,
            valve,
            speed_idx,
            direction_idx
        ]

        # Skip missing regressions
        if not np.all(np.isfinite([a, b, c])):
            continue

        filename = f"F{shock}-{valve}-{speed}.csv"
        filepath = DATA_FOLDER / filename

        if not filepath.exists():
            continue

        data = pd.read_csv(filepath)

        force = pd.to_numeric(
            data[FORCE_COLUMN], errors="coerce"
        )
        velocity = pd.to_numeric(
            data[VELOCITY_COLUMN], errors="coerce"
        )

        valid = force.notna() & velocity.notna()
        force = force[valid]
        velocity = velocity[valid]

        if direction_idx == 0:
            mask = velocity > 0
        else:
            mask = velocity < 0

        direction_velocity = velocity[mask]

        if direction_velocity.empty:
            continue

        # Store the measured velocity range for this direction
        velocity_ranges[shock] = (
            direction_velocity.min(),
            direction_velocity.max()
        )

        curves[shock] = (a, b, c)

    if len(curves) != 8:
        median_label.config(
            text=(
                f"WARNING: Only {len(curves)}/8 dampers available. "
                "Check missing files or invalid regressions."
            )
        )
        ax.set_title("Incomplete damper comparison")

        # Don't show misleading results from an incomplete group
        canvas.draw()
        return

    # --------------------------------------------------------
    # Find a common velocity range across all valid dampers
    # --------------------------------------------------------

    common_min = max(
        velocity_ranges[s][0] for s in curves
    )
    common_max = min(
        velocity_ranges[s][1] for s in curves
    )

    if common_min >= common_max:
        median_label.config(
            text="No overlapping velocity range across the dampers."
        )
        ax.set_title("Cannot compare: no common velocity range")
        canvas.draw()
        return

    velocities = np.linspace(
        common_min, common_max, NUM_POINTS
    )

    # --------------------------------------------------------
    # Evaluate all regressions at identical velocities
    # --------------------------------------------------------

    force_curves = {}

    for shock, (a, b, c) in curves.items():
        force_curves[shock] = (
            a * velocities**2
            + b * velocities
            + c
        )

    # Median reference curve, calculated point-by-point
    force_matrix = np.vstack(
        [force_curves[s] for s in curves]
    )

    median_curve = np.median(force_matrix, axis=0)

    # Select the physical damper closest to the median curve
    mae_values = {
        shock: np.mean(
            np.abs(force_curves[shock] - median_curve)
        )
        for shock in curves
    }

    median_shock = min(mae_values, key=mae_values.get)

    # Use the mean absolute reference force as the percentage
    # denominator, avoiding division by a signed/near-zero mean.
    reference_force = np.mean(np.abs(median_curve))

    # --------------------------------------------------------
    # Plot the eight damper curves
    # --------------------------------------------------------

    for shock, force_values in force_curves.items():
        ax.plot(
            velocities,
            force_values,
            label=f"F{shock}",
            linewidth=1.8
        )

    ax.plot(
        velocities,
        median_curve,
        "k--",
        linewidth=2.5,
        label="Group median curve"
    )

    ax.set_title(
        f"Valve {valve} | {direction_name} | {speed} IPS"
    )
    ax.set_xlabel("Velocity (IPS)")
    ax.set_ylabel("Force")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    figure.tight_layout()
    canvas.draw()

    median_label.config(
        text=(
            f"Representative median damper: F{median_shock} "
            f"(lowest mean absolute deviation from the "
            f"group median curve; {len(curves)} dampers compared)"
        )
    )

    # --------------------------------------------------------
    # Populate deviation table
    # --------------------------------------------------------

    deviations = {}

    for shock, force_values in force_curves.items():

        signed_deviation = np.mean(
            force_values - median_curve
        )

        absolute_deviation = np.mean(
            np.abs(force_values - median_curve)
        )

        maximum_deviation = np.max(
            np.abs(force_values - median_curve)
        )

        if reference_force > 1e-12:
            percentage_deviation = (
                absolute_deviation / reference_force * 100
            )
        else:
            percentage_deviation = np.nan

        deviations[shock] = (
            signed_deviation,
            absolute_deviation,
            maximum_deviation,
            percentage_deviation
        )

    # Sort by mean absolute deviation: best match first
    for shock, values in sorted(
        deviations.items(),
        key=lambda item: item[1][1]
    ):

        signed, mae, maximum, percentage = values

        percent_text = (
            f"{percentage:.3f}%"
            if np.isfinite(percentage)
            else "N/A"
        )

        table.insert(
            "",
            "end",
            values=(
                f"F{shock}",
                f"{signed:+.4f}",
                f"{mae:.4f}",
                f"{maximum:.4f}",
                percent_text
            )
        )


# === Connect Dropdowns ===

valve_menu.bind("<<ComboboxSelected>>", update_viewer)
direction_menu.bind("<<ComboboxSelected>>", update_viewer)
speed_menu.bind("<<ComboboxSelected>>", update_viewer)

# Initial display
update_viewer()

# Start the GUI
root.mainloop()
