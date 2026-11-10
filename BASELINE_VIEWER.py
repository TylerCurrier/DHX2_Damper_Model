
# DHX2_DAMPER_VIEWER.py
# Tyler Currier
# November 8, 2026
# 49ers Racing IC - Vehicle Dynamics
#
# DHX2 Raw Damper Data Comparison Viewer
#
# Features:
#   - Load compressed NumPy raw damper data (.npz)
#   - Select test speed
#   - Select low/high speed valve configuration
#   - Display raw force-velocity measurements for all eight dampers
#   - Preserve signed velocity data
#   - Display compression and rebound together
#   - Calculate average normalized deviation from median reference
#   - Calculate maximum normalized deviation from median reference
#   - Identify the damper closest to the median reference
#   - Display raw-data statistics for each damper
#
# Data format:
#   raw_velocity : Combined signed velocity measurements
#   raw_force    : Combined force measurements
#   file_damper  : Damper index for each source file (0-7)
#   file_speed   : Test speed for each source file
#   file_valve   : Valve configuration index for each source file
#   file_start   : Starting index of each source file (inclusive)
#   file_end     : Ending index of each source file (exclusive)


#needs to be looked at: how we compare the data, whats the math behind it?
#we also need some kind of code to determine ovarall comparisons


# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import tkinter as tk

from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# CONFIGURATION
# ============================================================

DAMPER_COUNT = 8

DAMPER_COLORS = [
    "#2878C8",  # F1
    "#E28B32",  # F2
    "#319B65",  # F3
    "#C64C4C",  # F4
    "#8D65B5",  # F5
    "#9B795C",  # F6
    "#D36E9C",  # F7
    "#777777"   # F8
]

# Number of velocity bins used for comparison statistics.
COMPARISON_BINS = 160

# Number of points displayed in each scatter plot is not limited.
# Increase this value only if plotting performance becomes an issue.

# Normalized deviation is calculated relative to the maximum absolute
# median-reference force, rather than dividing by local median force.
# This avoids extreme percentages near zero force.


# ============================================================
# APPLICATION CLASS
# ============================================================

class DHX2Viewer:

    def __init__(self, root):

        self.root = root

        self.root.title("DHX2 Raw Damper Data Viewer")
        self.root.geometry("1550x950")
        self.root.minsize(1150, 750)

        # ----------------------------------------------------
        # LOADED MODEL DATA
        # ----------------------------------------------------

        self.raw_velocity = None
        self.raw_force = None

        self.file_damper = None
        self.file_speed = None
        self.file_valve = None
        self.file_start = None
        self.file_end = None
        self.file_names = None

        self.test_speeds = None
        self.valve_settings = None
        self.damper_names = None

        self.force_units = "Force"
        self.velocity_units = "Velocity"

        self.selected_file = None

        # ----------------------------------------------------
        # CURRENT SELECTION DATA
        # ----------------------------------------------------

        self.selected_data = {}
        self.comparison_data = None

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

        self.create_interface()


    # ========================================================
    # INTERFACE CREATION
    # ========================================================

    def create_interface(self):

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        # ----------------------------------------------------
        # TOP FILE SELECTION BAR
        # ----------------------------------------------------

        self.file_frame = ttk.Frame(
            self.root,
            padding=8
        )

        self.file_frame.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        self.file_frame.columnconfigure(1, weight=1)

        self.file_button = ttk.Button(
            self.file_frame,
            text="Open Raw Data",
            command=self.open_model
        )

        self.file_button.grid(
            row=0,
            column=0,
            padx=(0, 10)
        )

        self.filename_var = tk.StringVar(
            value="No data file selected"
        )

        self.filename_display = ttk.Entry(
            self.file_frame,
            textvariable=self.filename_var,
            state="readonly"
        )

        self.filename_display.grid(
            row=0,
            column=1,
            sticky="ew"
        )

        # ----------------------------------------------------
        # DROPDOWN CONTROLS
        # ----------------------------------------------------

        self.control_frame = ttk.LabelFrame(
            self.root,
            text="Test Selection",
            padding=10
        )

        self.control_frame.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=8,
            pady=5
        )

        self.control_frame.columnconfigure(
            (0, 1),
            weight=1
        )

        # Test speed dropdown

        ttk.Label(
            self.control_frame,
            text="Test Speed (IPS)"
        ).grid(
            row=0,
            column=0,
            sticky="w"
        )

        self.speed_var = tk.StringVar()

        self.speed_dropdown = ttk.Combobox(
            self.control_frame,
            textvariable=self.speed_var,
            state="readonly"
        )

        self.speed_dropdown.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=(0, 10)
        )

        self.speed_dropdown.bind(
            "<<ComboboxSelected>>",
            self.update_view
        )

        # Valve configuration dropdown

        ttk.Label(
            self.control_frame,
            text="Valve Configuration"
        ).grid(
            row=0,
            column=1,
            sticky="w"
        )

        self.valve_var = tk.StringVar()

        self.valve_dropdown = ttk.Combobox(
            self.control_frame,
            textvariable=self.valve_var,
            state="readonly"
        )

        self.valve_dropdown.grid(
            row=1,
            column=1,
            sticky="ew"
        )

        self.valve_dropdown.bind(
            "<<ComboboxSelected>>",
            self.update_view
        )

        # ----------------------------------------------------
        # MAIN DISPLAY AREA
        # ----------------------------------------------------

        self.display_frame = ttk.Frame(
            self.root,
            padding=8
        )

        self.display_frame.grid(
            row=2,
            column=0,
            sticky="nsew"
        )

        self.display_frame.columnconfigure(0, weight=0)
        self.display_frame.columnconfigure(1, weight=5)
        self.display_frame.columnconfigure(2, weight=0)

        self.display_frame.rowconfigure(
            0,
            weight=1
        )

        # ----------------------------------------------------
        # LEFT: DAMPER LEGEND
        # ----------------------------------------------------

        self.legend_frame = ttk.LabelFrame(
            self.display_frame,
            text="Damper Legend",
            padding=10
        )

        self.legend_frame.grid(
            row=0,
            column=0,
            sticky="ns",
            padx=(0, 8)
        )

        self.legend_labels = []

        for i in range(DAMPER_COUNT):

            color_frame = tk.Frame(
                self.legend_frame,
                background=DAMPER_COLORS[i],
                width=25,
                height=4
            )

            color_frame.pack(
                pady=(8, 2),
                fill="x"
            )

            label = ttk.Label(
                self.legend_frame,
                text=f"F{i + 1}"
            )

            label.pack(
                anchor="w"
            )

            self.legend_labels.append(label)

        # ----------------------------------------------------
        # CENTER: MATPLOTLIB GRAPH
        # ----------------------------------------------------

        self.graph_frame = ttk.LabelFrame(
            self.display_frame,
            text="Raw Force vs. Velocity",
            padding=5
        )

        self.graph_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=5
        )

        self.figure, self.ax = plt.subplots(
            figsize=(9, 6),
            dpi=100
        )

        self.figure.subplots_adjust(
            left=0.12,
            right=0.97,
            top=0.93,
            bottom=0.12
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=self.graph_frame
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        self.ax.set_title(
            "Select a Raw Damper Data File"
        )

        self.ax.set_xlabel(
            "Velocity (IPS)"
        )

        self.ax.set_ylabel(
            "Force"
        )

        self.ax.grid(
            True,
            alpha=0.3
        )

        self.canvas.draw()

        # ----------------------------------------------------
        # RIGHT: RAW DATA STATISTICS
        # ----------------------------------------------------

        self.statistics_frame = ttk.LabelFrame(
            self.display_frame,
            text="Raw Data Statistics",
            padding=5
        )

        self.statistics_frame.grid(
            row=0,
            column=2,
            sticky="ns",
            padx=(8, 0)
        )

        self.statistics_table = ttk.Treeview(
            self.statistics_frame,
            columns=(
                "points",
                "vmin",
                "vmax",
                "fmin",
                "fmax"
            ),
            show="tree headings",
            height=12
        )

        self.statistics_table.heading(
            "#0",
            text="Damper"
        )

        self.statistics_table.heading(
            "points",
            text="Points"
        )

        self.statistics_table.heading(
            "vmin",
            text="Min V"
        )

        self.statistics_table.heading(
            "vmax",
            text="Max V"
        )

        self.statistics_table.heading(
            "fmin",
            text="Min F"
        )

        self.statistics_table.heading(
            "fmax",
            text="Max F"
        )

        self.statistics_table.column(
            "#0",
            width=55,
            stretch=False
        )

        self.statistics_table.column(
            "points",
            width=65,
            anchor="center"
        )

        for column in ("vmin", "vmax", "fmin", "fmax"):

            self.statistics_table.column(
                column,
                width=75,
                anchor="center"
            )

        self.statistics_table.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        # ----------------------------------------------------
        # BOTTOM: COMPARISON REPORT
        # ----------------------------------------------------

        self.report_frame = ttk.LabelFrame(
            self.root,
            text="Damper Comparison Report",
            padding=10
        )

        self.report_frame.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=8,
            pady=(5, 10)
        )

        self.report_frame.columnconfigure(
            0,
            weight=1
        )

        # Median representative damper

        self.median_var = tk.StringVar(
            value="Median representative damper: --"
        )

        self.median_label = ttk.Label(
            self.report_frame,
            textvariable=self.median_var,
            font=("Arial", 11, "bold")
        )

        self.median_label.grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 8)
        )

        # Deviation table

        self.report_table = ttk.Treeview(
            self.report_frame,
            columns=(
                "average",
                "maximum",
                "points"
            ),
            show="tree headings",
            height=8
        )

        self.report_table.heading(
            "#0",
            text="Damper"
        )

        self.report_table.heading(
            "average",
            text="Average Normalized Deviation (%)"
        )

        self.report_table.heading(
            "maximum",
            text="Maximum Normalized Deviation (%)"
        )

        self.report_table.heading(
            "points",
            text="Comparison Bins"
        )

        self.report_table.column(
            "#0",
            width=100
        )

        self.report_table.column(
            "average",
            width=260,
            anchor="center"
        )

        self.report_table.column(
            "maximum",
            width=260,
            anchor="center"
        )

        self.report_table.column(
            "points",
            width=130,
            anchor="center"
        )

        self.report_table.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        # ----------------------------------------------------
        # STATUS BAR
        # ----------------------------------------------------

        self.status_var = tk.StringVar(
            value="Waiting for raw data selection."
        )

        ttk.Label(
            self.root,
            textvariable=self.status_var,
            anchor="w",
            padding=(8, 3)
        ).grid(
            row=4,
            column=0,
            sticky="ew"
        )


    # ========================================================
    # MODEL FILE SELECTION
    # ========================================================

    def open_model(self):

        selected_file = filedialog.askopenfilename(

            title="Select DHX2 Raw Data Model",

            initialdir=str(
                Path(__file__).resolve().parent
            ),

            filetypes=[
                ("NumPy Compressed Archive", "*.npz"),
                ("All Files", "*.*")
            ]
        )

        if not selected_file:
            return

        try:

            # Load and copy arrays before closing the archive.
            with np.load(
                selected_file,
                allow_pickle=False
            ) as model:

                required_fields = [
                    "raw_velocity",
                    "raw_force",
                    "file_damper",
                    "file_speed",
                    "file_valve",
                    "file_start",
                    "file_end",
                    "file_names",
                    "test_speeds",
                    "valve_settings",
                    "damper_names"
                ]

                missing_fields = [
                    field
                    for field in required_fields
                    if field not in model.files
                ]

                if missing_fields:

                    raise ValueError(
                        "The selected file is missing required fields:\n"
                        + "\n".join(missing_fields)
                    )

                raw_velocity = model["raw_velocity"].copy()
                raw_force = model["raw_force"].copy()

                file_damper = model["file_damper"].copy()
                file_speed = model["file_speed"].copy()
                file_valve = model["file_valve"].copy()

                file_start = model["file_start"].copy()
                file_end = model["file_end"].copy()

                file_names = model["file_names"].copy()

                test_speeds = model["test_speeds"].copy()
                valve_settings = model["valve_settings"].copy()
                damper_names = model["damper_names"].copy()

                if "force_units" in model.files:
                    force_units = str(model["force_units"].item())
                else:
                    force_units = "Force"

                if "velocity_units" in model.files:
                    velocity_units = str(model["velocity_units"].item())
                else:
                    velocity_units = "Velocity"

            # ------------------------------------------------
            # VALIDATE DATA ARRAYS
            # ------------------------------------------------

            if raw_velocity.ndim != 1 or raw_force.ndim != 1:

                raise ValueError(
                    "Raw velocity and force arrays must be one-dimensional."
                )

            if len(raw_velocity) != len(raw_force):

                raise ValueError(
                    "Raw velocity and force arrays have different lengths."
                )

            if len(raw_velocity) == 0:

                raise ValueError(
                    "The raw data arrays are empty."
                )

            if not np.all(np.isfinite(raw_velocity)):

                raise ValueError(
                    "Raw velocity contains non-finite values."
                )

            if not np.all(np.isfinite(raw_force)):

                raise ValueError(
                    "Raw force contains non-finite values."
                )

            # ------------------------------------------------
            # VALIDATE FILE METADATA
            # ------------------------------------------------

            metadata_lengths = [
                len(file_damper),
                len(file_speed),
                len(file_valve),
                len(file_start),
                len(file_end),
                len(file_names)
            ]

            if len(set(metadata_lengths)) != 1:

                raise ValueError(
                    "File metadata arrays have inconsistent lengths."
                )

            if len(file_damper) == 0:

                raise ValueError(
                    "No source-file metadata was found."
                )

            if not np.all(
                (file_damper >= 0)
                & (file_damper < DAMPER_COUNT)
            ):

                raise ValueError(
                    "Invalid damper indices found in file metadata."
                )

            if not np.all(
                (file_valve >= 0)
                & (file_valve < len(valve_settings))
            ):

                raise ValueError(
                    "Invalid valve indices found in file metadata."
                )

            if not np.all(np.isfinite(file_speed)):

                raise ValueError(
                    "Invalid file speed metadata."
                )

            if not np.all(
                (file_start >= 0)
                & (file_end <= len(raw_velocity))
                & (file_end > file_start)
            ):

                raise ValueError(
                    "Invalid file data boundaries."
                )

            if len(damper_names) != DAMPER_COUNT:

                raise ValueError(
                    f"Expected {DAMPER_COUNT} damper names, "
                    f"but found {len(damper_names)}."
                )

            if valve_settings.ndim != 2 or valve_settings.shape[1] != 2:

                raise ValueError(
                    "Valve settings must have two columns: LS and HS."
                )

            if not np.all(np.isfinite(test_speeds)):

                raise ValueError(
                    "Invalid test speed metadata."
                )

            if not np.all(np.isfinite(valve_settings)):

                raise ValueError(
                    "Invalid valve setting metadata."
                )

            if len(np.unique(valve_settings, axis=0)) != len(valve_settings):

                raise ValueError(
                    "Duplicate valve configurations found."
                )

            # ------------------------------------------------
            # STORE DATA
            # ------------------------------------------------

            self.raw_velocity = raw_velocity
            self.raw_force = raw_force

            self.file_damper = file_damper.astype(int)
            self.file_speed = file_speed
            self.file_valve = file_valve.astype(int)

            self.file_start = file_start.astype(int)
            self.file_end = file_end.astype(int)

            self.file_names = file_names

            self.test_speeds = test_speeds
            self.valve_settings = valve_settings
            self.damper_names = damper_names

            self.force_units = force_units
            self.velocity_units = velocity_units

            self.selected_file = Path(selected_file)

            self.filename_var.set(
                self.selected_file.name
            )

            # Populate dropdowns
            self.populate_dropdowns()

            # Display first configuration
            self.update_view()

            self.status_var.set(
                f"Raw data loaded successfully | "
                f"{len(raw_velocity):,} total measurements | "
                f"{len(file_names)} source files"
            )

        except Exception as error:

            messagebox.showerror(
                "Data Loading Error",
                str(error)
            )


    # ========================================================
    # DROPDOWN POPULATION
    # ========================================================

    def populate_dropdowns(self):

        speed_values = [
            str(speed)
            for speed in self.test_speeds
        ]

        self.speed_dropdown["values"] = speed_values

        self.speed_var.set(
            speed_values[0]
        )

        valve_values = []

        for ls, hs in self.valve_settings:

            valve_values.append(
                f"LS {ls} / HS {hs}"
            )

        self.valve_dropdown["values"] = valve_values

        self.valve_var.set(
            valve_values[0]
        )


    # ========================================================
    # GET SELECTED CONFIGURATION
    # ========================================================

    def get_selection(self):

        speed = float(
            self.speed_var.get()
        )

        valve_text = self.valve_var.get()

        speed_matches = np.flatnonzero(
            np.isclose(
                self.test_speeds.astype(float),
                speed
            )
        )

        if len(speed_matches) == 0:

            raise ValueError(
                f"Selected speed not found: {speed}"
            )

        speed_idx = int(speed_matches[0])

        valve_values = [
            f"LS {ls} / HS {hs}"
            for ls, hs in self.valve_settings
        ]

        if valve_text not in valve_values:

            raise ValueError(
                f"Selected valve configuration not found: {valve_text}"
            )

        valve_idx = valve_values.index(valve_text)

        return speed_idx, valve_idx, speed


    # ========================================================
    # EXTRACT RAW DATA FOR SELECTED CONFIGURATION
    # ========================================================

    def extract_selected_data(
        self,
        speed,
        valve_idx
    ):

        selected_data = {}

        for damper_idx in range(DAMPER_COUNT):

            matching_files = np.flatnonzero(

                (self.file_damper == damper_idx)
                & np.isclose(self.file_speed, speed)
                & (self.file_valve == valve_idx)

            )

            if len(matching_files) == 0:

                selected_data[damper_idx] = None

                continue

            if len(matching_files) > 1:

                raise ValueError(
                    f"Multiple files found for "
                    f"{self.damper_names[damper_idx]}, "
                    f"{speed} IPS, "
                    f"{self.valve_var.get()}."
                )

            file_idx = int(matching_files[0])

            start = self.file_start[file_idx]
            end = self.file_end[file_idx]

            velocity = self.raw_velocity[start:end]
            force = self.raw_force[start:end]

            # Defensive filtering. The processor should already
            # have removed non-finite measurements.
            valid = (
                np.isfinite(velocity)
                & np.isfinite(force)
            )

            velocity = velocity[valid]
            force = force[valid]

            if len(velocity) == 0:

                selected_data[damper_idx] = None

                continue

            selected_data[damper_idx] = {
                "velocity": velocity,
                "force": force,
                "filename": str(self.file_names[file_idx]),
                "points": len(velocity)
            }

        return selected_data


    # ========================================================
    # UPDATE VIEW
    # ========================================================

    def update_view(self, event=None):

        if self.raw_velocity is None:
            return

        try:

            speed_idx, valve_idx, speed = self.get_selection()

            # Extract selected raw measurements
            self.selected_data = self.extract_selected_data(
                speed,
                valve_idx
            )

            # Update raw graph
            self.update_graph(
                self.selected_data,
                speed
            )

            # Update raw-data statistics
            self.update_statistics_table(
                self.selected_data
            )

            # Update comparison report
            self.update_report(
                self.selected_data
            )

            total_points = sum(
                data["points"]
                for data in self.selected_data.values()
                if data is not None
            )

            valid_dampers = sum(
                data is not None
                for data in self.selected_data.values()
            )

            self.status_var.set(
                f"Displaying {speed} IPS | "
                f"{self.valve_var.get()} | "
                f"{valid_dampers}/{DAMPER_COUNT} dampers | "
                f"{total_points:,} measurements"
            )

        except Exception as error:

            messagebox.showerror(
                "Display Error",
                str(error)
            )


    # ========================================================
    # GRAPH GENERATION
    # ========================================================

    def update_graph(
        self,
        selected_data,
        speed
    ):

        self.ax.clear()

        # Plot all raw measurements.
        # Signed velocity is preserved, so both compression
        # and rebound appear on the same graph.

        for i in range(DAMPER_COUNT):

            data = selected_data.get(i)

            if data is None:
                continue

            velocity = data["velocity"]
            force = data["force"]

            self.ax.scatter(
                velocity,
                force,
                color=DAMPER_COLORS[i],
                s=3,
                alpha=0.35,
                linewidths=0,
                label=str(self.damper_names[i]),
                rasterized=True
            )

        # Graph formatting

        self.ax.set_title(
            f"{self.valve_var.get()} | {speed} IPS | Raw Measurements"
        )

        self.ax.set_xlabel(
            f"Velocity ({self.velocity_units})"
        )

        self.ax.set_ylabel(
            f"Force ({self.force_units})"
        )

        self.ax.grid(
            True,
            alpha=0.3
        )

        self.ax.axhline(
            0,
            color="black",
            linewidth=0.7,
            alpha=0.6
        )

        self.ax.axvline(
            0,
            color="black",
            linewidth=0.7,
            alpha=0.6
        )

        self.ax.margins(
            x=0.03,
            y=0.08
        )

        handles, labels = self.ax.get_legend_handles_labels()

        if handles:

            self.ax.legend(
                loc="best",
                fontsize=8,
                markerscale=3
            )

        self.canvas.draw()


    # ========================================================
    # RAW DATA STATISTICS TABLE
    # ========================================================

    def update_statistics_table(
        self,
        selected_data
    ):

        for item in self.statistics_table.get_children():

            self.statistics_table.delete(item)

        for i in range(DAMPER_COUNT):

            data = selected_data.get(i)

            if data is None:

                self.statistics_table.insert(
                    "",
                    "end",
                    text=str(self.damper_names[i]),
                    values=("Missing", "--", "--", "--", "--")
                )

                continue

            velocity = data["velocity"]
            force = data["force"]

            values = (
                f"{len(velocity):,}",
                f"{np.min(velocity):.2f}",
                f"{np.max(velocity):.2f}",
                f"{np.min(force):.1f}",
                f"{np.max(force):.1f}"
            )

            self.statistics_table.insert(
                "",
                "end",
                text=str(self.damper_names[i]),
                values=values
            )


    # ========================================================
    # BUILD BINNED CURVES FOR COMPARISON
    # ========================================================

    def calculate_binned_comparison(self, selected_data):

        # Only compare dampers with available measurements.
        valid_data = {
            i: data
            for i, data in selected_data.items()
            if data is not None and len(data["velocity"]) >= 2
        }

        if len(valid_data) < 2:
            return None

        # Determine the velocity range shared by all valid dampers.
        lower_limits = [
            np.min(data["velocity"])
            for data in valid_data.values()
        ]

        upper_limits = [
            np.max(data["velocity"])
            for data in valid_data.values()
        ]

        common_min = max(lower_limits)
        common_max = min(upper_limits)

        if common_max <= common_min:
            return None

        # Create common velocity bins.
        edges = np.linspace(
            common_min,
            common_max,
            COMPARISON_BINS + 1
        )

        velocity_grid = (
            edges[:-1] + edges[1:]
        ) / 2

        binned_curves = {}

        # Calculate the median measured force in each velocity bin
        # for each damper. This reduces the influence of individual
        # noisy measurements while retaining the signed velocity.

        for damper_idx, data in valid_data.items():

            velocity = data["velocity"]
            force = data["force"]

            bin_indices = np.digitize(
                velocity,
                edges
            ) - 1

            bin_force = np.full(
                COMPARISON_BINS,
                np.nan
            )

            for bin_idx in range(COMPARISON_BINS):

                mask = bin_indices == bin_idx

                if np.any(mask):

                    bin_force[bin_idx] = np.median(
                        force[mask]
                    )

            binned_curves[damper_idx] = bin_force

        # Keep only bins populated for every valid damper.
        all_curves = np.vstack(
            list(binned_curves.values())
        )

        common_bins = np.all(
            np.isfinite(all_curves),
            axis=0
        )

        if np.count_nonzero(common_bins) < 2:
            return None

        comparison_velocity = velocity_grid[common_bins]

        comparison_curves = {
            damper_idx: curve[common_bins]
            for damper_idx, curve in binned_curves.items()
        }

        # Calculate pointwise median reference.
        curve_matrix = np.vstack(
            list(comparison_curves.values())
        )

        median_curve = np.median(
            curve_matrix,
            axis=0
        )

        # Use one consistent force scale for all bins.
        reference_force = np.max(
            np.abs(median_curve)
        )

        if reference_force < 1e-12:
            return None

        # Calculate normalized deviations.
        results = {}

        for damper_idx, curve in comparison_curves.items():

            absolute_deviation = np.abs(
                curve - median_curve
            )

            normalized_deviation = (
                absolute_deviation / reference_force
            ) * 100

            results[damper_idx] = {
                "average": np.mean(normalized_deviation),
                "maximum": np.max(normalized_deviation)
            }

        # Identify damper closest to the median reference.
        median_damper_idx = min(
            results,
            key=lambda i: results[i]["average"]
        )

        return {
            "results": results,
            "median_curve": median_curve,
            "velocity_grid": comparison_velocity,
            "median_damper_idx": median_damper_idx,
            "reference_force": reference_force,
            "valid_dampers": list(comparison_curves.keys())
        }


    # ========================================================
    # COMPARISON REPORT
    # ========================================================

    def update_report(
        self,
        selected_data
    ):

        for item in self.report_table.get_children():

            self.report_table.delete(item)

        comparison = self.calculate_binned_comparison(
            selected_data
        )

        self.comparison_data = comparison

        if comparison is None:

            self.median_var.set(
                "Median representative damper: "
                "Unable to calculate comparison"
            )

            return

        results = comparison["results"]

        median_idx = comparison["median_damper_idx"]

        median_name = self.damper_names[median_idx]

        valid_count = len(results)

        bin_count = len(comparison["velocity_grid"])

        self.median_var.set(
            f"Median representative damper: {median_name} "
            f"| {valid_count} valid dampers "
            f"| {bin_count} common velocity bins"
        )

        for i in range(DAMPER_COUNT):

            if i not in results:

                self.report_table.insert(
                    "",
                    "end",
                    text=str(self.damper_names[i]),
                    values=("Missing", "Missing", "--")
                )

                continue

            average = results[i]["average"]
            maximum = results[i]["maximum"]

            damper_name = str(
                self.damper_names[i]
            )

            if i == median_idx:

                damper_name += " (Closest)"

            self.report_table.insert(
                "",
                "end",
                text=damper_name,
                values=(
                    f"{average:.3f}%",
                    f"{maximum:.3f}%",
                    bin_count
                )
            )

        if valid_count < DAMPER_COUNT:

            self.status_var.set(
                f"Warning: Only {valid_count} of "
                f"{DAMPER_COUNT} dampers have data for this configuration."
            )


    # ========================================================
    # CLOSE APPLICATION
    # ========================================================

    def close_application(self):

        plt.close(
            self.figure
        )

        self.root.destroy()


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = DHX2Viewer(root)

    root.mainloop()


#f