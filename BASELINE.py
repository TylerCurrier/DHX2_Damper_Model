"""
procedure

each shock gets tested at full open, full closed, halfway and quarters. We will do 2, 4, 6 ips

psuedo psuedo

parse each file into its own respective curve, make a regression out of the curve

take a given setting and speed, and compare the differences in aLl 8 shocks at that setting,

make a table, for this setting (list speeds and under speeds show each shock and their deviation from the median,

at the end show a master table with the important stats and do some graphs

the test to run will be easy to make for this and likely wont require much thought.

We do need to create a standardized naming convention for these files ( look back at what harrison has and go from there.

"""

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
# coefficients[shock number, valve setting, ips speed, coefficient]
# shock:
#   0-7  -> F1-F8
# valve:
#   0-4
# speed:
#   0-2  -> 2, 4, 6 IPS
# coefficient:
#   0 -> a
#   1 -> b
#   2 -> c


# 4 Dimensional Array
coefficients = np.zeros((8, 5, 3, 3))


# Map the actual IPS values to array indices
speed_index = {
    2: 0,
    4: 1,
    6: 2
}


# === File Processing ===

for file in DATA_FOLDER.glob("F*-*-*.csv"):

    match = re.match(r"F(\d+)-(\d+)-(\d+)\.csv", file.name)

    if not match:
        print(f"Skipping: {file.name}")
        continue

    shock = int(match.group(1))
    valve = int(match.group(2))
    speed = int(match.group(3))


    # Convert shock number to zero-based index
    shock_index = shock - 1

    # Valve is already 0-4
    valve_index = valve

    # Convert 2/4/6 IPS to 0/1/2
    speed_idx = speed_index[speed]


    # --------------------------------------------------------
    # Load CSV
    # --------------------------------------------------------

    data = pd.read_csv(file)


    # --------------------------------------------------------
    # Select the data for the regression
    # --------------------------------------------------------

    force = data[FORCE_COLUMN]
    velocity = data[VELOCITY_COLUMN]


    # --------------------------------------------------------
    # Quadratic regression
    #
    # Force = a*Velocity² + b*Velocity + c
    # --------------------------------------------------------

    a, b, c = np.polyfit(velocity, force, 2)


    # --------------------------------------------------------
    # Store coefficients
    # --------------------------------------------------------

    coefficients[
        shock_index,
        valve_index,
        speed_idx
    ] = [a, b, c]


    print(
        f"{file.name} -> "
        f"a={a:.6g}, "
        f"b={b:.6g}, "
        f"c={c:.6g}"
    )


# ============================================================
# EXAMPLE RETRIEVAL
# ============================================================

# F3
# Valve setting 2
# 4 IPS

a, b, c = coefficients[2, 2, 1]

print("\nSelected regression:")
print(f"F3, Valve 2, 4 IPS")
print(f"Force = {a}V² + {b}V + {c}")