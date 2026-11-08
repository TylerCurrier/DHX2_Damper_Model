
# DHX2_DAMPER_MODEL - BASELINE.py
# Tyler Currier
# November 8, 2026
# 49ers Racing IC - Vehicle Dynamics
#
# DHX2 Raw Damper Data Processor
#
# Features:
#   - Load original damper dyno CSV files
#   - Identify damper, speed, and valve configuration
#   - Preserve original force and velocity measurements
#   - Preserve compression and rebound together
#   - Remove invalid measurement rows
#   - Store measurements in concatenated NumPy arrays
#   - Store file indexing and test metadata
#   - Export compressed NumPy archive (.npz)
#   - Generate diagnostic processing report


# ============================================================
# IMPORTS
# ============================================================

import re
import csv
import numpy as np
import pandas as pd
import tkinter as tk

from pathlib import Path
from tkinter import filedialog
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

TEST_SPEEDS = [2, 4, 6, 8, 10]

DAMPER_COUNT = 8

LS_CLICKS = 16
HS_CLICKS = 8

FORCE_COLUMN = "Force[lbs]"
VELOCITY_COLUMN = "Velocity[in/s]"

OUTPUT_FILENAME = "DHX2_BASELINE_RAW.npz"

FILENAME_PATTERN = re.compile(
    r"F(\d+)-(\d+)-(\d+)-(\d+)\.csv",
    re.IGNORECASE
)

SPEED_INDEX = {
    speed: index
    for index, speed in enumerate(TEST_SPEEDS)
}


# ============================================================
# SELECT INPUT FOLDER
# ============================================================

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

selected_folder = filedialog.askdirectory(
    title="SELECT TEST FOLDER",
    initialdir=str(
        Path(__file__).resolve().parent / "DATA_BASELINE"
    )
)

root.destroy()

if not selected_folder:
    raise SystemExit("No folder selected. Processing cancelled.")

DATA_FOLDER = Path(selected_folder)


# ============================================================
# VALVE CONFIGURATION MAPPING
# ============================================================

# Filename format:
#
# F1-2-9-0.csv
#  | | | |
#  | | | +--- HS clicks
#  | | +----- LS clicks
#  | +------- Test speed
#  +--------- Damper number
#
# Valid configurations:
#
# LS sweep: LS 0-16, HS 0
# HS sweep: HS 1-8, LS 0
#
# Total: 25 configurations.

valve_settings = []

# LS sweep

for ls in range(LS_CLICKS + 1):
    valve_settings.append([ls, 0])

# HS sweep

for hs in range(1, HS_CLICKS + 1):
    valve_settings.append([0, hs])

valve_settings = np.array(
    valve_settings,
    dtype=int
)

VALVE_COUNT = len(valve_settings)

valve_lookup = {
    (int(ls), int(hs)): index
    for index, (ls, hs) in enumerate(valve_settings)
}


# ============================================================
# CSV HEADER DETECTION
# ============================================================

def find_measurement_header(filepath):

    with open(
        filepath,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as csv_file:

        for row_index, line in enumerate(csv_file):

            columns = [
                item.strip().strip('"')
                for item in next(csv.reader([line]))
            ]

            if (
                FORCE_COLUMN in columns
                and VELOCITY_COLUMN in columns
            ):
                return row_index

    return None


# ============================================================
# CSV PROCESSING
# ============================================================

def process_csv(filepath):

    header_row = find_measurement_header(filepath)

    if header_row is None:

        raise ValueError(
            "Measurement header not found."
        )

    data = pd.read_csv(
        filepath,
        skiprows=header_row
    )

    data.columns = data.columns.str.strip()

    if FORCE_COLUMN not in data.columns:

        raise ValueError(
            f"Missing force column. Found: {list(data.columns)}"
        )

    if VELOCITY_COLUMN not in data.columns:

        raise ValueError(
            f"Missing velocity column. Found: {list(data.columns)}"
        )

    force = pd.to_numeric(
        data[FORCE_COLUMN],
        errors="coerce"
    ).to_numpy(dtype=float)

    velocity = pd.to_numeric(
        data[VELOCITY_COLUMN],
        errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(force)
        &
        np.isfinite(velocity)
    )

    force = force[valid]
    velocity = velocity[valid]

    if len(force) == 0:

        raise ValueError(
            "No valid measurements found."
        )

    return velocity, force


# ============================================================
# FILE DISCOVERY
# ============================================================

csv_files = sorted(
    file
    for file in DATA_FOLDER.rglob("*")
    if (
        file.is_file()
        and file.suffix.lower() == ".csv"
        and file.name.upper().startswith("F")
    )
)

print("\nCSV FILES DISCOVERED:", len(csv_files))


# ============================================================
# RAW DATA STORAGE
# ============================================================

velocity_data = []
force_data = []

file_damper = []
file_speed = []
file_valve = []

file_start = []
file_end = []

file_names = []


# ============================================================
# PROCESSING COUNTERS
# ============================================================

processed_files = 0
failed_files = 0
invalid_files = 0

total_measurements = 0

report_lines = []

observed_dampers = set()
observed_speeds = set()
observed_valves = set()


# ============================================================
# PROCESS CSV FILES
# ============================================================

for file in csv_files:

    relative_name = str(
        file.relative_to(DATA_FOLDER)
    )

    match = FILENAME_PATTERN.fullmatch(file.name)

    # --------------------------------------------------------
    # Validate filename
    # --------------------------------------------------------

    if match is None:

        invalid_files += 1

        report_lines.append(
            f"INVALID FILENAME | {relative_name}"
        )

        continue

    # --------------------------------------------------------
    # Extract filename parameters
    # --------------------------------------------------------

    damper = int(match.group(1))
    speed = int(match.group(2))

    hs_clicks = int(match.group(3))
    ls_clicks = int(match.group(4))

    observed_dampers.add(damper)
    observed_speeds.add(speed)

    observed_valves.add(
        (ls_clicks, hs_clicks)
    )

    # --------------------------------------------------------
    # Validate damper
    # --------------------------------------------------------

    if not (1 <= damper <= DAMPER_COUNT):

        invalid_files += 1

        report_lines.append(
            f"INVALID DAMPER | {relative_name}"
        )

        continue

    # --------------------------------------------------------
    # Validate speed
    # --------------------------------------------------------

    if speed not in SPEED_INDEX:

        invalid_files += 1

        report_lines.append(
            f"INVALID SPEED | {relative_name}"
        )

        continue

    # --------------------------------------------------------
    # Validate valve configuration
    # --------------------------------------------------------

    valve_configuration = (
        ls_clicks,
        hs_clicks
    )

    if valve_configuration not in valve_lookup:

        invalid_files += 1

        report_lines.append(
            f"INVALID VALVE | {relative_name} "
            f"| LS={ls_clicks} | HS={hs_clicks}"
        )

        continue

    valve_idx = valve_lookup[
        valve_configuration
    ]

    # --------------------------------------------------------
    # Read CSV
    # --------------------------------------------------------

    try:

        velocity, force = process_csv(file)

    except Exception as error:

        failed_files += 1

        report_lines.append(
            f"READ ERROR | {relative_name} | {error}"
        )

        continue

    # --------------------------------------------------------
    # Store measurements
    # --------------------------------------------------------

    start_index = total_measurements

    end_index = (
        start_index + len(velocity)
    )

    velocity_data.append(velocity)
    force_data.append(force)

    total_measurements = end_index

    # --------------------------------------------------------
    # Store metadata
    # --------------------------------------------------------

    file_damper.append(damper - 1)
    file_speed.append(speed)
    file_valve.append(valve_idx)

    file_start.append(start_index)
    file_end.append(end_index)

    file_names.append(relative_name)

    processed_files += 1

    report_lines.append(
        f"PROCESSED | {relative_name} "
        f"| {len(velocity)} measurements"
    )

    print(
        f"{relative_name} | "
        f"Damper F{damper} | "
        f"Speed {speed} IPS | "
        f"LS {ls_clicks} / HS {hs_clicks} | "
        f"Measurements: {len(velocity)}"
    )


# ============================================================
# COMBINE RAW DATA
# ============================================================

if velocity_data:

    raw_velocity = np.concatenate(
        velocity_data
    )

    raw_force = np.concatenate(
        force_data
    )

else:

    raw_velocity = np.array([], dtype=float)
    raw_force = np.array([], dtype=float)


# ============================================================
# CONVERT METADATA TO NUMPY ARRAYS
# ============================================================

file_damper = np.array(
    file_damper,
    dtype=int
)

file_speed = np.array(
    file_speed,
    dtype=int
)

file_valve = np.array(
    file_valve,
    dtype=int
)

file_start = np.array(
    file_start,
    dtype=int
)

file_end = np.array(
    file_end,
    dtype=int
)

file_names = np.array(
    file_names,
    dtype=str
)


# ============================================================
# DETERMINE EXPECTED DAMPERS
# ============================================================

# Use the dampers actually discovered in the selected folder.
# This allows a folder containing F1-F4 to have an expected
# count of 500 rather than 1000.

expected_dampers = sorted(
    observed_dampers
)

expected_configurations = {
    (damper - 1, speed, valve)
    for damper in expected_dampers
    for speed in TEST_SPEEDS
    for valve in range(VALVE_COUNT)
}

processed_configurations = set(
    zip(
        file_damper.tolist(),
        file_speed.tolist(),
        file_valve.tolist()
    )
)

missing_configurations = (
    expected_configurations - processed_configurations
)

expected_files = (
    len(expected_dampers)
    * len(TEST_SPEEDS)
    * VALVE_COUNT
)


# ============================================================
# PROCESSING SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RAW DATA PROCESSING SUMMARY")
print("=" * 65)

print("CSV files discovered:", len(csv_files))
print("Expected files:", expected_files)
print("Successfully processed:", processed_files)
print("Failed CSV files:", failed_files)
print("Invalid filenames/configurations:", invalid_files)

print("Dampers found:", sorted(observed_dampers))
print("Speeds found:", sorted(observed_speeds))

print("Total measurements:", len(raw_velocity))

print(
    "Missing configurations:",
    len(missing_configurations)
)


# ============================================================
# MISSING CONFIGURATION DETAILS
# ============================================================

if missing_configurations:

    print("\nMISSING CONFIGURATIONS:")

    for damper_idx, speed, valve_idx in sorted(
        missing_configurations
    ):

        ls, hs = valve_settings[valve_idx]

        print(
            f"F{damper_idx + 1} | "
            f"{speed} IPS | "
            f"LS {ls} / HS {hs}"
        )


# ============================================================
# VALIDATION
# ============================================================

if len(raw_velocity) != len(raw_force):

    raise ValueError(
        "Force and velocity arrays have different lengths."
    )

if len(file_start) != len(file_end):

    raise ValueError(
        "File boundary arrays have different lengths."
    )

if processed_files > 0:

    if file_start[0] != 0:

        raise ValueError(
            "Invalid first measurement index."
        )

    if file_end[-1] != len(raw_velocity):

        raise ValueError(
            "Final measurement index does not match data length."
        )

    if not np.all(file_end > file_start):

        raise ValueError(
            "Invalid measurement boundaries."
        )


# ============================================================
# SAVE DIAGNOSTIC REPORT
# ============================================================

report_path = (
    DATA_FOLDER / "DHX2_PROCESSING_REPORT.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as report:

    report.write("DHX2 RAW DATA PROCESSING REPORT\n")
    report.write("=" * 65 + "\n\n")

    report.write(
        f"CSV files discovered: {len(csv_files)}\n"
    )

    report.write(
        f"Expected files: {expected_files}\n"
    )

    report.write(
        f"Processed files: {processed_files}\n"
    )

    report.write(
        f"Failed files: {failed_files}\n"
    )

    report.write(
        f"Invalid files: {invalid_files}\n"
    )

    report.write(
        f"Missing configurations: {len(missing_configurations)}\n\n"
    )

    report.write(
        "DAMPERS FOUND:\n"
    )

    report.write(
        f"{sorted(observed_dampers)}\n\n"
    )

    report.write(
        "SPEEDS FOUND:\n"
    )

    report.write(
        f"{sorted(observed_speeds)}\n\n"
    )

    report.write(
        "VALVE SETTINGS FOUND:\n"
    )

    for ls, hs in sorted(observed_valves):

        report.write(
            f"LS {ls} | HS {hs}\n"
        )

    report.write(
        "\nFILE PROCESSING DETAILS:\n"
    )

    report.write(
        "\n".join(report_lines)
    )


# ============================================================
# SAVE NUMPY ARCHIVE
# ============================================================

if processed_files == 0:

    raise SystemExit(
        "No valid CSV files processed. Export cancelled."
    )

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

save_path = filedialog.asksaveasfilename(

    title="Save DHX2 Raw Damper Model",

    initialdir=str(DATA_FOLDER),

    initialfile=OUTPUT_FILENAME,

    defaultextension=".npz",

    filetypes=[
        ("NumPy Compressed Archive", "*.npz")
    ]
)

root.destroy()


if save_path:

    np.savez_compressed(

        save_path,

        # Raw measurements
        raw_velocity=raw_velocity,
        raw_force=raw_force,

        # File metadata
        file_damper=file_damper,
        file_speed=file_speed,
        file_valve=file_valve,

        file_start=file_start,
        file_end=file_end,

        file_names=file_names,

        # Test metadata
        test_speeds=np.array(
            TEST_SPEEDS,
            dtype=int
        ),

        valve_settings=valve_settings,

        damper_names=np.array(
            [f"F{i}" for i in range(1, DAMPER_COUNT + 1)]
        ),

        # Measurement metadata
        force_units=np.array("lbs"),

        velocity_units=np.array("in/s"),

        velocity_convention=np.array(
            "Original signed CSV measurements; compression and rebound retained together"
        )
    )

    print("\n" + "=" * 65)
    print("MODEL SUCCESSFULLY SAVED")
    print("=" * 65)

    print("Location:", save_path)
    print("CSV files stored:", processed_files)
    print("Measurements stored:", len(raw_velocity))
    print("Diagnostic report:", report_path)

else:

    print("\nModel export cancelled.")


print("\nPROCESSING COMPLETE")
