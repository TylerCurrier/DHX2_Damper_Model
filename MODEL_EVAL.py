
# ============================================================
# MODEL_EVAL.py
# Tyler Currier
# November 27, 2026
# 49ers Racing IC - Vehicle Dynamics
#
# DAMPer MODEL EVALUATION
# Peak Velocity Point (PVP) Data Processor
#
# Supports:
# Fox DHX2
# Ohlins
#
# Automatically identifies manufacturer and valve ranges.
# Compression and rebound are processed independently.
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

TEST_SPEEDS = [1, 2, 4, 6, 8, 10]

# Fox valve ranges

FOX_LS_CLICKS = 16
FOX_HS_CLICKS = 8

# Ohlins valve ranges

OHLINS_LS_CLICKS = 24
OHLINS_HS_CLICKS = 4

# CSV measurement columns

FORCE_COLUMN = "Force[lbs]"
VELOCITY_COLUMN = "Velocity[in/s]"

# Output filename

OUTPUT_FILENAME = "MODEL_EVAL_PVP.npz"

# Velocity convention:
# Positive = Compression
# Negative = Rebound

COMPRESSION_SIGN = 1
REBOUND_SIGN = -1

# Force offset reference method

OFFSET_REFERENCE_SPEED = 2.0
OFFSET_VELOCITY_TOLERANCE = 0.15

# Filename format:
#
# F3-4-8 6ips.csv
# O1-2-18 4ips.csv
#
# Group 1 = Manufacturer
# Group 2 = Shock number
# Group 3 = HS clicks
# Group 4 = LS clicks
# Group 5 = Test speed

FILENAME_PATTERN = re.compile(
    r"([FO])(\d+)-(\d+)-(\d+)\s+(\d+)ips\.csv",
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
    title="SELECT MODEL EVALUATION TEST FOLDER",
    initialdir=str(
        Path(__file__).resolve().parent / "DATA_MODEL_EVAL"
    )
)

root.destroy()

if not selected_folder:

    raise SystemExit(
        "No folder selected. Processing cancelled."
    )

DATA_FOLDER = Path(selected_folder)


# ============================================================
# FILE DISCOVERY
# ============================================================

csv_files = sorted(
    file
    for file in DATA_FOLDER.rglob("*")
    if (
        file.is_file()
        and file.suffix.lower() == ".csv"
    )
)

print("\nCSV FILES DISCOVERED:", len(csv_files))


# ============================================================
# IDENTIFY SHOCK MANUFACTURER
# ============================================================

# Identify manufacturer and shock number from filenames.
#
# All files in the selected folder must belong to the
# same manufacturer and shock number.

identified_shocks = set()

for file in csv_files:

    match = FILENAME_PATTERN.fullmatch(file.name)

    if match is None:
        continue

    model = match.group(1).upper()
    damper = int(match.group(2))

    identified_shocks.add(
        (model, damper)
    )


if len(identified_shocks) == 0:

    raise SystemExit(
        "No valid shock filenames found. "
        "Check the filename convention."
    )


if len(identified_shocks) > 1:

    raise SystemExit(
        "MULTIPLE SHOCK IDENTITIES DETECTED.\n"
        "Each selected folder must contain data "
        "from only one shock model and shock number.\n"
        f"Identities found: {sorted(identified_shocks)}"
    )


shock_model, shock_number = identified_shocks.pop()


# ============================================================
# MANUFACTURER-SPECIFIC VALVE CONFIGURATION
# ============================================================

if shock_model == "F":

    MANUFACTURER = "Fox"

    LS_CLICKS = FOX_LS_CLICKS
    HS_CLICKS = FOX_HS_CLICKS

elif shock_model == "O":

    MANUFACTURER = "Ohlins"

    LS_CLICKS = OHLINS_LS_CLICKS
    HS_CLICKS = OHLINS_HS_CLICKS

else:

    raise SystemExit(
        f"Unsupported shock manufacturer: {shock_model}"
    )


# Generate every possible HS/LS combination.
#
# Fox:
# HS 0-8
# LS 0-16
# 153 configurations
#
# Ohlins:
# HS 0-4
# LS 0-24
# 125 configurations

valve_settings = np.array(
    [
        [ls, hs]
        for hs in range(HS_CLICKS + 1)
        for ls in range(LS_CLICKS + 1)
    ],
    dtype=int
)

VALVE_COUNT = len(valve_settings)

valve_lookup = {
    (int(hs), int(ls)): index
    for index, (ls, hs) in enumerate(valve_settings)
}

EXPECTED_FILES = (
    VALVE_COUNT * len(TEST_SPEEDS)
)


# ============================================================
# MANUFACTURER CONFIGURATION SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("SHOCK IDENTIFICATION")
print("=" * 65)

print("Manufacturer:", MANUFACTURER)
print("Shock number:", shock_number)

print("HS click range:", f"0-{HS_CLICKS}")
print("LS click range:", f"0-{LS_CLICKS}")

print("Valve configurations:", VALVE_COUNT)
print("Test speeds:", TEST_SPEEDS)

print("Expected CSV files:", EXPECTED_FILES)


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

def calculate_force_offset(
    velocity,
    force,
    test_speed
):

    # Use +/-1 IPS for 1 IPS tests.
    # Use +/-2 IPS for all other tests.

    reference_speed = min(
        OFFSET_REFERENCE_SPEED,
        float(test_speed)
    )

    comp_mask = (
        (velocity > 0)
        &
        (
            np.abs(velocity - reference_speed)
            <= OFFSET_VELOCITY_TOLERANCE
        )
    )

    reb_mask = (
        (velocity < 0)
        &
        (
            np.abs(velocity + reference_speed)
            <= OFFSET_VELOCITY_TOLERANCE
        )
    )

    if not np.any(comp_mask):

        raise ValueError(
            f"No compression samples within "
            f"+/-{OFFSET_VELOCITY_TOLERANCE} IPS of "
            f"+{reference_speed} IPS."
        )

    if not np.any(reb_mask):

        raise ValueError(
            f"No rebound samples within "
            f"+/-{OFFSET_VELOCITY_TOLERANCE} IPS of "
            f"-{reference_speed} IPS."
        )

    force_at_positive_reference = float(
        np.median(force[comp_mask])
    )

    force_at_negative_reference = float(
        np.median(force[reb_mask])
    )

    force_offset = (
        force_at_negative_reference
        +
        force_at_positive_reference
    ) / 2.0

    return (
        force_offset,
        force_at_negative_reference,
        force_at_positive_reference,
        reference_speed
    )


# ============================================================
# PVP EXTRACTION
# ============================================================

def extract_pvp(velocity, force):

    # Compression peak velocity

    if COMPRESSION_SIGN == 1:

        compression_idx = np.argmax(velocity)

    else:

        compression_idx = np.argmin(velocity)

    # Rebound peak velocity

    if REBOUND_SIGN == -1:

        rebound_idx = np.argmin(velocity)

    else:

        rebound_idx = np.argmax(velocity)

    compression_velocity = velocity[compression_idx]
    compression_force = force[compression_idx]

    rebound_velocity = velocity[rebound_idx]
    rebound_force = force[rebound_idx]

    # Validate compression

    if COMPRESSION_SIGN * compression_velocity <= 0:

        raise ValueError(
            "No valid compression velocity found."
        )

    # Validate rebound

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
# INITIALIZE PVP ARRAYS
# ============================================================

# Array dimensions:
#
# [Valve Configuration, Test Speed]

ARRAY_SHAPE = (
    VALVE_COUNT,
    len(TEST_SPEEDS)
)

compression_pvp = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

rebound_pvp = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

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

force_offset = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

force_at_negative_reference = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

force_at_positive_reference = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

offset_reference_speed = np.full(
    ARRAY_SHAPE,
    np.nan,
    dtype=float
)

file_present = np.zeros(
    ARRAY_SHAPE,
    dtype=bool
)

pvp_file_names = np.full(
    ARRAY_SHAPE,
    "",
    dtype="<U512"
)


# ============================================================
# PROCESSING METADATA
# ============================================================

file_speed = []
file_valve = []
file_names = []

processed_files = 0
failed_files = 0
invalid_files = 0

total_measurements = 0

report_lines = []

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

    model = match.group(1).upper()

    damper = int(match.group(2))

    hs_clicks = int(match.group(3))

    ls_clicks = int(match.group(4))

    speed = int(match.group(5))

    # --------------------------------------------------------
    # Validate shock identity
    # --------------------------------------------------------

    if (
        model != shock_model
        or damper != shock_number
    ):

        invalid_files += 1

        report_lines.append(
            f"INVALID SHOCK IDENTITY | {relative_name}"
        )

        continue

    # --------------------------------------------------------
    # Validate HS clicks
    # --------------------------------------------------------

    if not (0 <= hs_clicks <= HS_CLICKS):

        invalid_files += 1

        report_lines.append(
            f"INVALID HS CLICKS | {relative_name} "
            f"| HS={hs_clicks}"
        )

        continue

    # --------------------------------------------------------
    # Validate LS clicks
    # --------------------------------------------------------

    if not (0 <= ls_clicks <= LS_CLICKS):

        invalid_files += 1

        report_lines.append(
            f"INVALID LS CLICKS | {relative_name} "
            f"| LS={ls_clicks}"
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

    observed_speeds.add(speed)

    # --------------------------------------------------------
    # Determine valve configuration
    # --------------------------------------------------------

    valve_configuration = (
        hs_clicks,
        ls_clicks
    )

    observed_valves.add(
        valve_configuration
    )

    valve_idx = valve_lookup[
        valve_configuration
    ]

    speed_idx = SPEED_INDEX[speed]

    configuration_key = (
        valve_idx,
        speed_idx
    )

    # --------------------------------------------------------
    # Check for duplicates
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
    # Calculate force offset
    # --------------------------------------------------------

    try:

        (
            run_force_offset,
            run_force_at_negative_reference,
            run_force_at_positive_reference,
            run_reference_speed
        ) = calculate_force_offset(
            velocity,
            force,
            speed
        )

        corrected_force = (
            force - run_force_offset
        )

    except Exception as error:

        failed_files += 1

        report_lines.append(
            f"OFFSET ERROR | {relative_name} | {error}"
        )

        continue

    # --------------------------------------------------------
    # Extract PVP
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
        valve_idx,
        speed_idx
    ] = comp_force

    rebound_pvp[
        valve_idx,
        speed_idx
    ] = reb_force

    compression_velocity[
        valve_idx,
        speed_idx
    ] = comp_velocity

    rebound_velocity[
        valve_idx,
        speed_idx
    ] = reb_velocity

    # --------------------------------------------------------
    # Store force offset diagnostics
    # --------------------------------------------------------

    force_offset[
        valve_idx,
        speed_idx
    ] = run_force_offset

    force_at_negative_reference[
        valve_idx,
        speed_idx
    ] = run_force_at_negative_reference

    force_at_positive_reference[
        valve_idx,
        speed_idx
    ] = run_force_at_positive_reference

    offset_reference_speed[
        valve_idx,
        speed_idx
    ] = run_reference_speed

    # --------------------------------------------------------
    # Store file information
    # --------------------------------------------------------

    file_present[
        valve_idx,
        speed_idx
    ] = True

    pvp_file_names[
        valve_idx,
        speed_idx
    ] = relative_name

    # --------------------------------------------------------
    # Store metadata
    # --------------------------------------------------------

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
        f"| Offset: {run_force_offset:.2f} lbs "
        f"| Reference: +/-{run_reference_speed:.1f} IPS"
    )

    print(
        f"{relative_name} | "
        f"{MANUFACTURER} {damper} | "
        f"HS {hs_clicks} / LS {ls_clicks} | "
        f"Speed {speed} IPS | "
        f"Compression: {comp_force:.2f} lbs | "
        f"Rebound: {reb_force:.2f} lbs | "
        f"Offset: {run_force_offset:.2f} lbs"
    )


# ============================================================
# CONVERT METADATA TO NUMPY ARRAYS
# ============================================================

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
# DETERMINE MISSING CONFIGURATIONS
# ============================================================

expected_configurations = {
    (valve_idx, speed_idx)
    for valve_idx in range(VALVE_COUNT)
    for speed_idx in range(len(TEST_SPEEDS))
}

missing_configurations = (
    expected_configurations - processed_configurations
)


# ============================================================
# PROCESSING SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("MODEL EVALUATION PVP PROCESSING SUMMARY")
print("=" * 65)

print("Manufacturer:", MANUFACTURER)
print("Shock number:", shock_number)

print("CSV files discovered:", len(csv_files))
print("Expected files:", EXPECTED_FILES)

print("Successfully processed:", processed_files)
print("Failed CSV files:", failed_files)
print("Invalid files/configurations:", invalid_files)

print("Speeds found:", sorted(observed_speeds))

print("Valve configurations found:", len(observed_valves))

print("Total raw measurements analyzed:", total_measurements)

print("Missing configurations:", len(missing_configurations))


# ============================================================
# MISSING CONFIGURATION DETAILS
# ============================================================

if missing_configurations:

    print("\nMISSING CONFIGURATIONS:")

    for valve_idx, speed_idx in sorted(
        missing_configurations
    ):

        ls, hs = valve_settings[valve_idx]

        speed = TEST_SPEEDS[speed_idx]

        print(
            f"HS {hs} / LS {ls} | "
            f"{speed} IPS"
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

if not np.array_equal(
    file_present,
    np.isfinite(rebound_pvp)
):

    raise ValueError(
        "Rebound PVP data and file presence metadata do not match."
    )


# ============================================================
# SAVE DIAGNOSTIC REPORT
# ============================================================

report_path = (
    DATA_FOLDER / "MODEL_EVAL_PROCESSING_REPORT.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "MODEL EVALUATION PVP PROCESSING REPORT\n"
    )

    report.write("=" * 65 + "\n\n")

    report.write(
        f"Manufacturer: {MANUFACTURER}\n"
    )

    report.write(
        f"Shock number: {shock_number}\n"
    )

    report.write(
        f"HS click range: 0-{HS_CLICKS}\n"
    )

    report.write(
        f"LS click range: 0-{LS_CLICKS}\n"
    )

    report.write(
        f"CSV files discovered: {len(csv_files)}\n"
    )

    report.write(
        f"Expected files: {EXPECTED_FILES}\n"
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
        f"Speeds found: {sorted(observed_speeds)}\n"
    )

    report.write(
        f"Valve configurations found: {len(observed_valves)}\n\n"
    )

    report.write("VALVE SETTINGS FOUND:\n")

    for hs, ls in sorted(observed_valves):

        report.write(
            f"HS {hs} | LS {ls}\n"
        )

    report.write("\nMISSING CONFIGURATIONS:\n")

    for valve_idx, speed_idx in sorted(
        missing_configurations
    ):

        ls, hs = valve_settings[valve_idx]

        report.write(
            f"HS {hs} / LS {ls} | "
            f"{TEST_SPEEDS[speed_idx]} IPS\n"
        )

    report.write("\nFILE PROCESSING DETAILS:\n\n")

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

    title="Save MODEL EVALUATION PVP Data",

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
        # ACTUAL PVP VELOCITIES
        # ----------------------------------------------------

        compression_velocity=compression_velocity,

        rebound_velocity=rebound_velocity,

        # ----------------------------------------------------
        # FORCE OFFSET DIAGNOSTICS
        # ----------------------------------------------------

        force_offset=force_offset,

        force_at_negative_reference=force_at_negative_reference,

        force_at_positive_reference=force_at_positive_reference,

        offset_reference_speed=offset_reference_speed,

        # ----------------------------------------------------
        # TEST PRESENCE
        # ----------------------------------------------------

        file_present=file_present,

        pvp_file_names=pvp_file_names,

        # ----------------------------------------------------
        # FILE METADATA
        # ----------------------------------------------------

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

        shock_model=np.array(
            shock_model
        ),

        manufacturer=np.array(
            MANUFACTURER
        ),

        shock_number=np.array(
            shock_number
        ),

        hs_clicks=np.array(
            HS_CLICKS
        ),

        ls_clicks=np.array(
            LS_CLICKS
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
            "Line intercept at zero velocity using median "
            "force at symmetric positive and negative reference speeds"
        ),

        default_offset_reference_speed=np.array(
            OFFSET_REFERENCE_SPEED
        ),

        offset_velocity_tolerance=np.array(
            OFFSET_VELOCITY_TOLERANCE
        ),

        # ----------------------------------------------------
        # ARRAY DIMENSION METADATA
        # ----------------------------------------------------

        array_dimensions=np.array(
            [
                "Valve Configuration",
                "Test Speed"
            ]
        ),

        valve_setting_columns=np.array(
            [
                "Low Speed Clicks",
                "High Speed Clicks"
            ]
        )
    )

    print("\n" + "=" * 65)
    print("MODEL EVALUATION PVP SUCCESSFULLY SAVED")
    print("=" * 65)

    print("Location:", save_path)

    print("Manufacturer:", MANUFACTURER)

    print("Shock number:", shock_number)

    print("CSV files processed:", processed_files)

    print("Expected CSV files:", EXPECTED_FILES)

    print("PVP points stored:", processed_files * 2)

    print(
        "Compression PVP shape:",
        compression_pvp.shape
    )

    print(
        "Rebound PVP shape:",
        rebound_pvp.shape
    )

    print("Valve configurations:", VALVE_COUNT)

    print("Test speeds:", TEST_SPEEDS)

    print("Diagnostic report:", report_path)

else:

    print("\nModel export cancelled.")


print("\nPROCESSING COMPLETE")
