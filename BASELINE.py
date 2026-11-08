
# DHX2_DAMPER_MODEL - BASELINE.py
# Tyler Currier
# September 15, 2026
# 49ers Racing IC - Vehicle Dynamics x


# DHX2_DAMPER_MODEL - BASELINE.py
# Tyler Currier
# November 5, 2026
# 49ers Racing IC - Vehicle Dynamics

import numpy as np
import pandas as pd
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

selected_folder = filedialog.askdirectory(
    title="SELECT TEST FOLDER",
    initialdir=str(Path(__file__).resolve().parent / "DATA_BASELINE")
)

root.destroy()

if not selected_folder:
    raise SystemExit("No folder selected. Processing cancelled.")

DATA_FOLDER = Path(selected_folder)

FORCE_COLUMN = "Force[lbs]"
VELOCITY_COLUMN = "Velocity[in/s]"

# Test speeds (IPS)
TEST_SPEEDS = [2, 4, 6, 8, 10]

# Damper range
DAMPER_COUNT = 8

# Valve adjustment ranges
LS_CLICKS = 16
HS_CLICKS = 8

# Expected number of valve configurations
VALVE_COUNT = 25

# Direction indexing
DIRECTIONS = {
    0: "Compression",
    1: "Rebound"
}

# Speed indexing
SPEED_INDEX = {
    speed: index
    for index, speed in enumerate(TEST_SPEEDS)
}


# ============================================================
# VALVE CONFIGURATION MAPPING
# ============================================================

# Each valve configuration is represented by:
# [Low-Speed Clicks, High-Speed Clicks]
#
# Index 0: Fully open LS and HS
# Indices 1-16: LS sweep, HS fully open
# Indices 17-24: HS sweep, LS fully open

valve_settings = np.zeros((VALVE_COUNT, 2), dtype=int)

# Low-speed sweep
for click in range(LS_CLICKS + 1):
    valve_settings[click] = [click, 0]

# High-speed sweep
for click in range(1, HS_CLICKS + 1):
    valve_settings[LS_CLICKS + click] = [0, click]


# ============================================================
# REGRESSION ARRAY
# ============================================================

# Dimensions:
#
# coefficients[
#     damper,
#     speed,
#     valve_configuration,
#     direction,
#     coefficient
# ]
#
# Damper:       0-7  -> F1-F8
# Speed:        0-4  -> TEST_SPEEDS 2,4,6,8,10 ips
# Valve:        0-24 -> valve configuration (stated in DATA_BASELINE note doc
# Direction:    0    -> Compression
#               1    -> Rebound
# Coefficient:  0    -> a
#               1    -> b
#               2    -> c

coefficients = np.full(
    (DAMPER_COUNT, len(TEST_SPEEDS), VALVE_COUNT, 2, 3),
    np.nan
)


# ============================================================
# FILE PROCESSING
# ============================================================

# Expected filename format:
# F1-2-0-0.csv
#
# Damper - Speed - LS Clicks - HS Clicks

filename_pattern = re.compile(
    r"F(\d+)-(\d+)-(\d+)-(\d+)\.csv"
)

processed_files = 0
failed_files = 0
invalid_files = 0

for file in DATA_FOLDER.glob("F*.csv"):

    match = filename_pattern.fullmatch(file.name)

    if not match:
        print(f"Skipping invalid filename: {file.name}")
        invalid_files += 1
        continue

    damper = int(match.group(1))
    speed = int(match.group(2))
    hs_clicks = int(match.group(3))
    ls_clicks = int(match.group(4))

    # --------------------------------------------------------
    # Validate filename parameters
    # --------------------------------------------------------

    if not (1 <= damper <= DAMPER_COUNT):
        print(f"Invalid damper: {file.name}")
        invalid_files += 1
        continue

    if speed not in SPEED_INDEX:
        print(f"Invalid speed: {file.name}")
        invalid_files += 1
        continue

    # Validate valve configuration
    # Validate valve configuration
    if not (
            (0 <= ls_clicks <= LS_CLICKS and hs_clicks == 0)
            or
            (ls_clicks == 0 and 0 <= hs_clicks <= HS_CLICKS)
    ):
        print(f"Invalid valve configuration: {file.name}")
        invalid_files += 1
        continue

    # --------------------------------------------------------
    # Determine array indices
    # --------------------------------------------------------

    damper_idx = damper - 1
    speed_idx = SPEED_INDEX[speed]

    if ls_clicks > 0:
        valve_idx = ls_clicks

    elif hs_clicks > 0:
        valve_idx = LS_CLICKS + hs_clicks

    else:
        valve_idx = 0

    # --------------------------------------------------------
    # Load CSV
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Load CSV
    # --------------------------------------------------------

    try:

        # Find the actual measurement header
        header_row = None

        with open(file, "r", encoding="utf-8-sig") as csv_file:

            for row_index, line in enumerate(csv_file):

                if "Force[lbs]" in line and "Velocity[in/s]" in line:
                    header_row = row_index
                    break

        if header_row is None:
            raise ValueError("Measurement header not found")

        # Load CSV starting at measurement header
        data = pd.read_csv(file, skiprows=header_row)

        # Clean column names
        data.columns = data.columns.str.strip()

        force = pd.to_numeric(
            data[FORCE_COLUMN],
            errors="coerce"
        )

        velocity = pd.to_numeric(
            data[VELOCITY_COLUMN],
            errors="coerce"
        )

    except Exception as error:

        print(f"Error reading {file.name}: {error}")
        failed_files += 1
        continue

    # Remove invalid rows
    valid = (
        np.isfinite(force.to_numpy())
        & np.isfinite(velocity.to_numpy())
    )

    force = force[valid]
    velocity = velocity[valid]

    # --------------------------------------------------------
    # Separate compression and rebound
    # --------------------------------------------------------

    direction_masks = {
        0: velocity > 0,
        1: velocity < 0
    }

    file_success = True

    for direction_idx, mask in direction_masks.items():

        direction_force = force[mask]
        direction_velocity = velocity[mask]

        # Require at least 3 unique velocity values
        if (
            len(direction_velocity) < 3
            or direction_velocity.nunique() < 3
        ):
            print(
                f"Insufficient data: {file.name} | "
                f"{DIRECTIONS[direction_idx]}"
            )

            file_success = False
            continue

        # ----------------------------------------------------
        # Quadratic regression
        # Force = a*Velocity^2 + b*Velocity + c
        # ----------------------------------------------------

        try:
            a, b, c = np.polyfit(
                direction_velocity,
                direction_force,
                2
            )

        except Exception as error:
            print(f"Regression failed: {file.name}: {error}")
            file_success = False
            continue

        # Store coefficients
        coefficients[
            damper_idx,
            speed_idx,
            valve_idx,
            direction_idx
        ] = [a, b, c]

        print(
            f"{file.name} | "
            f"{DIRECTIONS[direction_idx]} | "
            f"a={a:.6g}, b={b:.6g}, c={c:.6g}"
        )

    if file_success:
        processed_files += 1
    else:
        failed_files += 1


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 55)
print("REGRESSION PROCESSING COMPLETE")
print("=" * 55)

valid_fits = np.count_nonzero(
    np.isfinite(coefficients[..., 0])
)

expected_fits = (
    DAMPER_COUNT
    * len(TEST_SPEEDS)
    * VALVE_COUNT
    * 2
)

expected_files = expected_fits // 2

print(f"Expected CSV files: {expected_files}")
print(f"Successfully processed CSVs: {processed_files}")
print(f"Failed CSVs: {failed_files}")
print(f"Invalid filenames/configurations: {invalid_files}")
print(f"Valid regressions: {valid_fits}/{expected_fits}")

missing_fits = expected_fits - valid_fits

print(f"Missing regressions: {missing_fits}")


# ============================================================
# SAVE MODEL
# ============================================================

# Open Save As dialog
root = tk.Tk()
root.withdraw()

root.attributes("-topmost", True)

save_path = filedialog.asksaveasfilename(
    title="Save DHX2 Damper Model",
    initialdir=str(DATA_FOLDER),
    initialfile="DHX2_BASELINE.npz",
    defaultextension=".npz",
    filetypes=[
        ("NumPy Compressed Archive", "*.npz")
    ]
)

root.destroy()

if save_path:

    np.savez_compressed(
        save_path,

        # Regression data
        coefficients=coefficients,

        # Test metadata
        test_speeds=np.array(TEST_SPEEDS),
        valve_settings=valve_settings,
        damper_names=np.array(
            [f"F{i}" for i in range(1, DAMPER_COUNT + 1)]
        ),

        directions=np.array(
            ["Compression", "Rebound"]
        ),

        coefficient_names=np.array(
            ["a", "b", "c"]
        )
    )

    print("\nModel successfully saved!")
    print(f"Location: {save_path}")

else:
    print("\nModel export cancelled.")
