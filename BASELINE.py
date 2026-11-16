# ============================================================
# DHX2_DAMPER_MODEL - BASELINE PVP.py
# Tyler Currier
# November 15, 2026
# 49ers Racing IC - Vehicle Dynamics
#
# DHX2 PVP (Peak Velocity Point) Data Processor
# ============================================================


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


# ============================================================
# CONFIGURATION
# ============================================================

TEST_SPEEDS = [2, 4, 6, 8, 10]

DAMPER_COUNT = 8

LS_CLICKS = 16
HS_CLICKS = 8

FORCE_COLUMN = "Force[lbs]"
VELOCITY_COLUMN = "Velocity[in/s]"

OUTPUT_FILENAME = "DHX2_BASELINE_PVP.npz"

# Velocity convention:
# Positive = Compression
# Negative = Rebound

COMPRESSION_SIGN = 1
REBOUND_SIGN = -1

# Force-zero reference method:
# Find representative force at -2 IPS (rebound) and +2 IPS
# (compression), then use the intercept of the line joining
# those points at velocity = 0 as the force offset.
OFFSET_REFERENCE_SPEED = 2.0
OFFSET_VELOCITY_TOLERANCE = 0.15  # IPS around +/- 2 IPS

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
#  | | | +--- LS clicks
#  | | +----- HS clicks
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
# FORCE OFFSET CALCULATION
# ============================================================

def calculate_force_offset(velocity, force):

    # Use a narrow velocity band around each reference speed.
    # The sign separates compression (+) from rebound (-).
    comp_mask = (
        (velocity > 0)
        & (np.abs(velocity - OFFSET_REFERENCE_SPEED)
           <= OFFSET_VELOCITY_TOLERANCE)
    )

    reb_mask = (
        (velocity < 0)
        & (np.abs(velocity + OFFSET_REFERENCE_SPEED)
           <= OFFSET_VELOCITY_TOLERANCE)
    )

    if not np.any(comp_mask):
        raise ValueError(
            f"No compression samples within +/-"
            f"{OFFSET_VELOCITY_TOLERANCE} IPS of +"
            f"{OFFSET_REFERENCE_SPEED} IPS."
        )

    if not np.any(reb_mask):
        raise ValueError(
            f"No rebound samples within +/-"
            f"{OFFSET_VELOCITY_TOLERANCE} IPS of -"
            f"{OFFSET_REFERENCE_SPEED} IPS."
        )

    # Median reduces sensitivity to individual noisy samples.
    force_at_plus_2 = float(np.median(force[comp_mask]))
    force_at_minus_2 = float(np.median(force[reb_mask]))

    # Intercept at velocity = 0 of the line through (-2, F-2)
    # and (+2, F+2). Since the reference velocities are symmetric,
    # the intercept is their force midpoint.
    force_offset = (force_at_minus_2 + force_at_plus_2) / 2.0

    return force_offset, force_at_minus_2, force_at_plus_2


# ============================================================
# PVP EXTRACTION
# ============================================================

def extract_pvp(velocity, force):

    # --------------------------------------------------------
    # Identify compression peak velocity
    # --------------------------------------------------------

    if COMPRESSION_SIGN == 1:

        compression_idx = np.argmax(velocity)

    else:

        compression_idx = np.argmin(velocity)

    # --------------------------------------------------------
    # Identify rebound peak velocity
    # --------------------------------------------------------

    if REBOUND_SIGN == -1:

        rebound_idx = np.argmin(velocity)

    else:

        rebound_idx = np.argmax(velocity)

    compression_velocity = velocity[compression_idx]
    compression_force = force[compression_idx]

    rebound_velocity = velocity[rebound_idx]
    rebound_force = force[rebound_idx]

    # --------------------------------------------------------
    # Validate directional data
    # --------------------------------------------------------

    if COMPRESSION_SIGN * compression_velocity <= 0:

        raise ValueError(
            "No valid compression velocity found."
        )

    if REBOUND_SIGN * rebound_velocity <= 0:

        raise ValueError(
            "No valid rebound velocity found."
        )

    return (
        compression_velocity,
        compression_force,
        rebound_velocity,
        rebound_force
    )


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
# INITIALIZE PVP ARRAYS
# ============================================================

# Array dimensions:
#
# [Damper, Valve Configuration, Test Speed]
#
# 8 dampers
# 25 valve configurations
# 5 test speeds

ARRAY_SHAPE = (
    DAMPER_COUNT,
    VALVE_COUNT,
    len(TEST_SPEEDS)
)

# Force at maximum compression velocity

compression_pvp = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

# Force at maximum rebound velocity

rebound_pvp = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

# Actual velocities at extracted PVP points

compression_velocity = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

rebound_velocity = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

# Force-axis offset calculated independently for each raw CSV.
force_offset = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

# Reference forces used to calculate each offset.
force_at_minus_2 = np.full(ARRAY_SHAPE, np.nan, dtype=float)
force_at_plus_2 = np.full(ARRAY_SHAPE, np.nan, dtype=float)

# Track whether a test was successfully processed

file_present = np.zeros(
    ARRAY_SHAPE,
    dtype=bool
)

# Store the original CSV filename for each configuration

pvp_file_names = np.full(
    ARRAY_SHAPE,
    "",
    dtype="<U512"
)


# ============================================================
# PROCESSING METADATA
# ============================================================

file_damper = []
file_speed = []
file_valve = []
file_names = []

processed_files = 0
failed_files = 0
invalid_files = 0

total_measurements = 0

report_lines = []

observed_dampers = set()
observed_speeds = set()
observed_valves = set()

processed_configurations = set()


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

    # --------------------------------------------------------
    # Validate damper
    # --------------------------------------------------------

    if not (1 <= damper <= DAMPER_COUNT):

        invalid_files += 1

        report_lines.append(
            f"INVALID DAMPER | {relative_name}"
        )

        continue

    observed_dampers.add(damper)

    # --------------------------------------------------------
    # Validate speed
    # --------------------------------------------------------

    if speed not in SPEED_INDEX:

        invalid_files += 1

        report_lines.append(
            f"INVALID SPEED | {relative_name}"
        )

        continue

    observed_speeds.add(speed)

    # --------------------------------------------------------
    # Validate valve configuration
    # --------------------------------------------------------

    valve_configuration = (
        ls_clicks,
        hs_clicks
    )

    observed_valves.add(valve_configuration)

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
    # Determine array indices
    # --------------------------------------------------------

    damper_idx = damper - 1
    speed_idx = SPEED_INDEX[speed]

    configuration_key = (
        damper_idx,
        valve_idx,
        speed_idx
    )

    # --------------------------------------------------------
    # Check for duplicate configuration
    # --------------------------------------------------------

    if configuration_key in processed_configurations:

        invalid_files += 1

        report_lines.append(
            f"DUPLICATE CONFIGURATION | {relative_name}"
        )

        continue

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
    # Calculate and apply force-axis offset
    # --------------------------------------------------------

    try:

        (
            run_force_offset,
            run_force_at_minus_2,
            run_force_at_plus_2
        ) = calculate_force_offset(velocity, force)

        corrected_force = force - run_force_offset

    except Exception as error:

        failed_files += 1

        report_lines.append(
            f"OFFSET ERROR | {relative_name} | {error}"
        )

        continue

    # --------------------------------------------------------
    # Extract PVP data from corrected force trace
    # --------------------------------------------------------

    try:

        (
            comp_velocity,
            comp_force,
            reb_velocity,
            reb_force
        ) = extract_pvp(
            velocity,
            corrected_force
        )

    except Exception as error:

        failed_files += 1

        report_lines.append(
            f"PVP ERROR | {relative_name} | {error}"
        )

        continue

    # --------------------------------------------------------
    # Store PVP measurements
    # --------------------------------------------------------

    compression_pvp[
        damper_idx,
        valve_idx,
        speed_idx
    ] = comp_force

    rebound_pvp[
        damper_idx,
        valve_idx,
        speed_idx
    ] = reb_force

    compression_velocity[
        damper_idx,
        valve_idx,
        speed_idx
    ] = comp_velocity

    rebound_velocity[
        damper_idx,
        valve_idx,
        speed_idx
    ] = reb_velocity

    file_present[
        damper_idx,
        valve_idx,
        speed_idx
    ] = True

    force_offset[damper_idx, valve_idx, speed_idx] = run_force_offset
    force_at_minus_2[damper_idx, valve_idx, speed_idx] = run_force_at_minus_2
    force_at_plus_2[damper_idx, valve_idx, speed_idx] = run_force_at_plus_2

    pvp_file_names[
        damper_idx,
        valve_idx,
        speed_idx
    ] = relative_name

    # --------------------------------------------------------
    # Store metadata
    # --------------------------------------------------------

    file_damper.append(damper_idx)
    file_speed.append(speed)
    file_valve.append(valve_idx)
    file_names.append(relative_name)

    processed_configurations.add(
        configuration_key
    )

    processed_files += 1

    total_measurements += len(velocity)

    # --------------------------------------------------------
    # Processing output
    # --------------------------------------------------------

    report_lines.append(
        f"PROCESSED | {relative_name} "
        f"| Compression: {comp_force:.2f} lbs "
        f"@ {comp_velocity:.3f} IPS "
        f"| Rebound: {reb_force:.2f} lbs "
        f"@ {reb_velocity:.3f} IPS "
        f"| Force offset: {run_force_offset:.2f} lbs "
        f"(F-2={run_force_at_minus_2:.2f}, "
        f"F+2={run_force_at_plus_2:.2f})"
    )

    print(
        f"{relative_name} | "
        f"Damper F{damper} | "
        f"Speed {speed} IPS | "
        f"LS {ls_clicks} / HS {hs_clicks} | "
        f"Compression: {comp_force:.2f} lbs | "
        f"Rebound: {reb_force:.2f} lbs | "
        f"Offset: {run_force_offset:.2f} lbs"
    )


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

file_names = np.array(
    file_names,
    dtype=str
)


# ============================================================
# DETERMINE EXPECTED CONFIGURATIONS
# ============================================================

# Use the dampers actually discovered in the selected folder.

expected_dampers = sorted(
    observed_dampers
)

expected_configurations = {
    (damper - 1, speed_idx, valve_idx)
    for damper in expected_dampers
    for speed_idx in range(len(TEST_SPEEDS))
    for valve_idx in range(VALVE_COUNT)
}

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
print("PVP DATA PROCESSING SUMMARY")
print("=" * 65)

print("CSV files discovered:", len(csv_files))
print("Expected files:", expected_files)
print("Successfully processed:", processed_files)
print("Failed CSV files:", failed_files)
print("Invalid files/configurations:", invalid_files)

print("Dampers found:", sorted(observed_dampers))
print("Speeds found:", sorted(observed_speeds))

print("Valve configurations found:", len(observed_valves))

print("Total raw measurements analyzed:", total_measurements)

print("Missing configurations:", len(missing_configurations))


# ============================================================
# MISSING CONFIGURATION DETAILS
# ============================================================

if missing_configurations:

    print("\nMISSING CONFIGURATIONS:")

    for damper_idx, speed_idx, valve_idx in sorted(
        missing_configurations
    ):

        ls, hs = valve_settings[valve_idx]
        speed = TEST_SPEEDS[speed_idx]

        print(
            f"F{damper_idx + 1} | "
            f"{speed} IPS | "
            f"LS {ls} / HS {hs}"
        )


# ============================================================
# VALIDATION
# ============================================================

if compression_pvp.shape != ARRAY_SHAPE:

    raise ValueError(
        "Invalid compression PVP array dimensions."
    )

if rebound_pvp.shape != ARRAY_SHAPE:

    raise ValueError(
        "Invalid rebound PVP array dimensions."
    )

if not np.array_equal(
    np.isnan(compression_pvp),
    np.isnan(rebound_pvp)
):

    raise ValueError(
        "Compression and rebound PVP data do not match."
    )

if not np.array_equal(
    file_present,
    np.isfinite(compression_pvp)
):

    raise ValueError(
        "PVP data and file presence metadata do not match."
    )


# ============================================================
# SAVE DIAGNOSTIC REPORT
# ============================================================

report_path = (
    DATA_FOLDER / "DHX2_PVP_PROCESSING_REPORT.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as report:

    report.write("DHX2 PVP DATA PROCESSING REPORT\n")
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
        f"Dampers found: {sorted(observed_dampers)}\n"
    )

    report.write(
        f"Speeds found: {sorted(observed_speeds)}\n\n"
    )

    report.write("VALVE SETTINGS FOUND:\n")

    for ls, hs in sorted(observed_valves):

        report.write(
            f"LS {ls} | HS {hs}\n"
        )

    report.write("\nMISSING CONFIGURATIONS:\n")

    for damper_idx, speed_idx, valve_idx in sorted(
        missing_configurations
    ):

        ls, hs = valve_settings[valve_idx]

        report.write(
            f"F{damper_idx + 1} | "
            f"{TEST_SPEEDS[speed_idx]} IPS | "
            f"LS {ls} / HS {hs}\n"
        )

    report.write("\nFILE PROCESSING DETAILS:\n")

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

    title="Save DHX2 PVP Damper Model",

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

        # ----------------------------------------------------
        # PVP FORCE DATA
        # ----------------------------------------------------

        compression_pvp=compression_pvp,
        rebound_pvp=rebound_pvp,

        # ----------------------------------------------------
        # FORCE OFFSET DIAGNOSTICS
        # ----------------------------------------------------

        force_offset=force_offset,
        force_at_minus_2=force_at_minus_2,
        force_at_plus_2=force_at_plus_2,

        # ----------------------------------------------------
        # ACTUAL PVP VELOCITIES
        # ----------------------------------------------------

        compression_velocity=compression_velocity,
        rebound_velocity=rebound_velocity,

        # ----------------------------------------------------
        # TEST PRESENCE
        # ----------------------------------------------------

        file_present=file_present,
        pvp_file_names=pvp_file_names,

        # ----------------------------------------------------
        # FILE METADATA
        # ----------------------------------------------------

        file_damper=file_damper,
        file_speed=file_speed,
        file_valve=file_valve,
        file_names=file_names,

        # ----------------------------------------------------
        # TEST METADATA
        # ----------------------------------------------------

        test_speeds=np.array(
            TEST_SPEEDS,
            dtype=int
        ),

        valve_settings=valve_settings,

        damper_names=np.array(
            [f"F{i}" for i in range(1, DAMPER_COUNT + 1)]
        ),

        # ----------------------------------------------------
        # MEASUREMENT METADATA
        # ----------------------------------------------------

        force_units=np.array("lbs"),

        velocity_units=np.array("in/s"),

        compression_direction=np.array(
            "Positive velocity"
        ),

        rebound_direction=np.array(
            "Negative velocity"
        ),

        data_type=np.array(
            "Peak Velocity Point (PVP)"
        ),

        force_offset_method=np.array(
            "Line intercept at 0 IPS using median force near +/-2 IPS"
        ),

        offset_reference_speed=np.array(OFFSET_REFERENCE_SPEED),
        offset_velocity_tolerance=np.array(OFFSET_VELOCITY_TOLERANCE),

        array_dimensions=np.array(
            ["Damper", "Valve Configuration", "Test Speed"]
        )
    )

    print("\n" + "=" * 65)
    print("PVP MODEL SUCCESSFULLY SAVED")
    print("=" * 65)

    print("Location:", save_path)
    print("CSV files processed:", processed_files)
    print("PVP points stored:", processed_files * 2)
    print("Compression PVP shape:", compression_pvp.shape)
    print("Rebound PVP shape:", rebound_pvp.shape)
    print("Diagnostic report:", report_path)

else:

    print("\nModel export cancelled.")


print("\nPROCESSING COMPLETE")