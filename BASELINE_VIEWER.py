# ============================================================
# DHX2_DAMPER_VIEWER_PVP.py
# Tyler Currier
# 49ers Racing IC - Vehicle Dynamics
#
# DHX2 Peak Velocity Point (PVP) Damper Comparison Viewer
#
# Compatible with DHX2_BASELINE_PVP.npz created by the
# DHX2 PVP data processor.
#
# Expected PVP archive arrays:
#   compression_pvp       [Damper, Valve, Speed]
#   rebound_pvp           [Damper, Valve, Speed]
#   compression_velocity  [Damper, Valve, Speed]
#   rebound_velocity      [Damper, Valve, Speed]
#   test_speeds            [Speed]
#   valve_settings         [Valve, LS/HS]
#   damper_names           [Damper]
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

# Force deviation is normalized by the largest absolute value
# in the pointwise median reference across the ten PVP points.


# ============================================================
# APPLICATION CLASS
# ============================================================

class DHX2Viewer:

    def __init__(self, root):

        self.root = root

        self.root.title("DHX2 PVP Damper Data Viewer")
        self.root.geometry("1650x1000")
        self.root.minsize(1250, 800)

        # ----------------------------------------------------
        # LOADED MODEL DATA
        # ----------------------------------------------------

        self.compression_pvp = None
        self.rebound_pvp = None

        self.compression_velocity = None
        self.rebound_velocity = None

        self.file_present = None
        self.pvp_file_names = None

        self.test_speeds = None
        self.valve_settings = None
        self.damper_names = None

        self.force_units = "lbs"
        self.velocity_units = "in/s"

        self.selected_file = None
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
            text="Open PVP Data",
            command=self.open_model
        )
        self.file_button.grid(
            row=0,
            column=0,
            padx=(0, 10)
        )

        self.filename_var = tk.StringVar(
            value="No PVP data file selected"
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
        # VALVE CONFIGURATION CONTROL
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
        self.control_frame.columnconfigure(0, weight=1)

        ttk.Label(
            self.control_frame,
            text="Valve Configuration"
        ).grid(
            row=0,
            column=0,
            sticky="w"
        )

        self.valve_var = tk.StringVar()

        self.valve_dropdown = ttk.Combobox(
            self.control_frame,
            textvariable=self.valve_var,
            state="readonly",
            width=30
        )
        self.valve_dropdown.grid(
            row=1,
            column=0,
            sticky="w"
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
        self.display_frame.rowconfigure(0, weight=1)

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
            label.pack(anchor="w")

            self.legend_labels.append(label)

        ttk.Label(
            self.legend_frame,
            text="● Compression\n● Rebound",
            justify="left"
        ).pack(
            anchor="w",
            pady=(18, 0)
        )

        # ----------------------------------------------------
        # CENTER: PVP GRAPH
        # ----------------------------------------------------

        self.graph_frame = ttk.LabelFrame(
            self.display_frame,
            text="Peak Velocity Point Force vs. Velocity",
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
            top=0.92,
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

        self.ax.set_title("Select a PVP Data File")
        self.ax.set_xlabel("Velocity (in/s)")
        self.ax.set_ylabel("Force (lbs)")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()

        # ----------------------------------------------------
        # RIGHT: PVP STATISTICS
        # ----------------------------------------------------

        self.statistics_frame = ttk.LabelFrame(
            self.display_frame,
            text="PVP Force Data",
            padding=5
        )
        self.statistics_frame.grid(
            row=0,
            column=2,
            sticky="ns",
            padx=(8, 0)
        )

        columns = (
            "c2", "c4", "c6", "c8", "c10",
            "r2", "r4", "r6", "r8", "r10"
        )

        self.statistics_table = ttk.Treeview(
            self.statistics_frame,
            columns=columns,
            show="tree headings",
            height=12
        )

        self.statistics_table.heading("#0", text="Damper")

        headings = {
            "c2": "C2",
            "c4": "C4",
            "c6": "C6",
            "c8": "C8",
            "c10": "C10",
            "r2": "R2",
            "r4": "R4",
            "r6": "R6",
            "r8": "R8",
            "r10": "R10"
        }

        for column, heading in headings.items():
            self.statistics_table.heading(
                column,
                text=heading
            )
            self.statistics_table.column(
                column,
                width=54,
                minwidth=48,
                anchor="center",
                stretch=False
            )

        self.statistics_table.column(
            "#0",
            width=55,
            minwidth=50,
            stretch=False
        )

        self.statistics_table.grid(
            row=0,
            column=0,
            sticky="ns"
        )

        ttk.Label(
            self.statistics_frame,
            text="C = Compression\nR = Rebound\nValues in lbs",
            justify="left"
        ).grid(
            row=1,
            column=0,
            sticky="w",
            pady=(8, 0)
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
        self.report_frame.columnconfigure(0, weight=1)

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

        self.report_table = ttk.Treeview(
            self.report_frame,
            columns=("average", "maximum", "points"),
            show="tree headings",
            height=8
        )

        self.report_table.heading("#0", text="Damper")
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
            text="PVP Points Compared"
        )

        self.report_table.column(
            "#0",
            width=100,
            stretch=False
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
            width=150,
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
            value="Waiting for PVP data selection."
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
            title="Select DHX2 PVP Data Model",
            initialdir=str(Path(__file__).resolve().parent),
            filetypes=[
                ("NumPy Compressed Archive", "*.npz"),
                ("All Files", "*.*")
            ]
        )

        if not selected_file:
            return

        try:

            with np.load(
                selected_file,
                allow_pickle=False
            ) as model:

                required_fields = [
                    "compression_pvp",
                    "rebound_pvp",
                    "compression_velocity",
                    "rebound_velocity",
                    "test_speeds",
                    "valve_settings",
                    "damper_names"
                ]

                missing_fields = [
                    field for field in required_fields
                    if field not in model.files
                ]

                if missing_fields:
                    raise ValueError(
                        "The selected file is missing required PVP fields:\n"
                        + "\n".join(missing_fields)
                    )

                compression_pvp = model["compression_pvp"].copy()
                rebound_pvp = model["rebound_pvp"].copy()

                compression_velocity = model[
                    "compression_velocity"
                ].copy()

                rebound_velocity = model[
                    "rebound_velocity"
                ].copy()

                test_speeds = model["test_speeds"].copy()
                valve_settings = model["valve_settings"].copy()
                damper_names = model["damper_names"].copy()

                if "file_present" in model.files:
                    file_present = model["file_present"].copy()
                else:
                    file_present = (
                        np.isfinite(compression_pvp)
                        & np.isfinite(rebound_pvp)
                    )

                if "pvp_file_names" in model.files:
                    pvp_file_names = model["pvp_file_names"].copy()
                else:
                    pvp_file_names = None

                if "force_units" in model.files:
                    force_units = str(model["force_units"].item())
                else:
                    force_units = "lbs"

                if "velocity_units" in model.files:
                    velocity_units = str(model["velocity_units"].item())
                else:
                    velocity_units = "in/s"

            # ------------------------------------------------
            # VALIDATE ARRAY SHAPES
            # ------------------------------------------------

            if compression_pvp.ndim != 3:
                raise ValueError(
                    "compression_pvp must have dimensions "
                    "[Damper, Valve, Speed]."
                )

            expected_shape = (
                DAMPER_COUNT,
                len(valve_settings),
                len(test_speeds)
            )

            arrays_to_check = {
                "compression_pvp": compression_pvp,
                "rebound_pvp": rebound_pvp,
                "compression_velocity": compression_velocity,
                "rebound_velocity": rebound_velocity,
                "file_present": file_present
            }

            for name, array in arrays_to_check.items():
                if array.shape != expected_shape:
                    raise ValueError(
                        f"{name} has shape {array.shape}; "
                        f"expected {expected_shape}."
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

            if test_speeds.ndim != 1 or len(test_speeds) == 0:
                raise ValueError(
                    "Test speeds must be a non-empty one-dimensional array."
                )

            if not np.all(np.isfinite(test_speeds)):
                raise ValueError("Test speeds contain invalid values.")

            if not np.all(np.isfinite(valve_settings)):
                raise ValueError("Valve settings contain invalid values.")

            if len(np.unique(valve_settings, axis=0)) != len(valve_settings):
                raise ValueError("Duplicate valve configurations found.")

            # A PVP point is only valid when both its force and
            # corresponding velocity are finite.
            for name, force_array, velocity_array in (
                (
                    "compression",
                    compression_pvp,
                    compression_velocity
                ),
                (
                    "rebound",
                    rebound_pvp,
                    rebound_velocity
                )
            ):
                force_valid = np.isfinite(force_array)
                velocity_valid = np.isfinite(velocity_array)

                if not np.array_equal(force_valid, velocity_valid):
                    raise ValueError(
                        f"{name} force and velocity arrays have "
                        "inconsistent missing-data locations."
                    )

            if not np.array_equal(
                np.isfinite(compression_pvp),
                np.isfinite(rebound_pvp)
            ):
                raise ValueError(
                    "Compression and rebound PVP arrays have "
                    "different missing-data locations."
                )

            if not np.array_equal(
                file_present,
                np.isfinite(compression_pvp)
                & np.isfinite(rebound_pvp)
            ):
                raise ValueError(
                    "file_present does not match the available PVP data."
                )

            # ------------------------------------------------
            # STORE DATA
            # ------------------------------------------------

            self.compression_pvp = compression_pvp
            self.rebound_pvp = rebound_pvp

            self.compression_velocity = compression_velocity
            self.rebound_velocity = rebound_velocity

            self.file_present = file_present
            self.pvp_file_names = pvp_file_names

            self.test_speeds = test_speeds.astype(float)
            self.valve_settings = valve_settings.astype(int)
            self.damper_names = damper_names

            self.force_units = force_units
            self.velocity_units = velocity_units

            self.selected_file = Path(selected_file)
            self.filename_var.set(self.selected_file.name)

            self.populate_dropdowns()
            self.update_view()

            valid_tests = int(np.count_nonzero(file_present))
            possible_tests = int(file_present.size)

            self.status_var.set(
                f"PVP data loaded | {valid_tests}/{possible_tests} "
                f"damper/valve/speed tests available | "
                f"{len(test_speeds)} test speeds"
            )

        except Exception as error:

            messagebox.showerror(
                "PVP Data Loading Error",
                str(error)
            )

    # ========================================================
    # DROPDOWN POPULATION
    # ========================================================

    def populate_dropdowns(self):

        valve_values = [
            f"LS {ls} / HS {hs}"
            for ls, hs in self.valve_settings
        ]

        self.valve_dropdown["values"] = valve_values

        if valve_values:
            self.valve_var.set(valve_values[0])

    # ========================================================
    # GET SELECTED CONFIGURATION
    # ========================================================

    def get_selection(self):

        valve_text = self.valve_var.get()

        valve_values = [
            f"LS {ls} / HS {hs}"
            for ls, hs in self.valve_settings
        ]

        if valve_text not in valve_values:
            raise ValueError(
                f"Selected valve configuration not found: {valve_text}"
            )

        return valve_values.index(valve_text)

    # ========================================================
    # BUILD SELECTED PVP DATA
    # ========================================================

    def extract_selected_data(self, valve_idx):

        selected_data = {}

        for damper_idx in range(DAMPER_COUNT):

            comp_force = self.compression_pvp[
                damper_idx, valve_idx, :
            ]

            reb_force = self.rebound_pvp[
                damper_idx, valve_idx, :
            ]

            comp_velocity = self.compression_velocity[
                damper_idx, valve_idx, :
            ]

            reb_velocity = self.rebound_velocity[
                damper_idx, valve_idx, :
            ]

            valid = (
                np.isfinite(comp_force)
                & np.isfinite(reb_force)
                & np.isfinite(comp_velocity)
                & np.isfinite(reb_velocity)
            )

            selected_data[damper_idx] = {
                "compression_force": comp_force.copy(),
                "rebound_force": reb_force.copy(),
                "compression_velocity": comp_velocity.copy(),
                "rebound_velocity": reb_velocity.copy(),
                "valid": valid,
                "points": int(np.count_nonzero(valid))
            }

        return selected_data

    # ========================================================
    # UPDATE VIEW
    # ========================================================

    def update_view(self, event=None):

        if self.compression_pvp is None:
            return

        try:

            valve_idx = self.get_selection()

            selected_data = self.extract_selected_data(valve_idx)

            self.update_graph(selected_data)
            self.update_statistics_table(selected_data)
            self.update_report(selected_data)

            valid_dampers = sum(
                data["points"] > 0
                for data in selected_data.values()
            )

            total_points = sum(
                data["points"] * 2
                for data in selected_data.values()
            )

            self.status_var.set(
                f"{self.valve_var.get()} | "
                f"{valid_dampers}/{DAMPER_COUNT} dampers | "
                f"{total_points} compression/rebound PVP points displayed"
            )

        except Exception as error:

            messagebox.showerror(
                "Display Error",
                str(error)
            )

    # ========================================================
    # GRAPH GENERATION
    # ========================================================

    def update_graph(self, selected_data):

        self.ax.clear()

        for damper_idx in range(DAMPER_COUNT):

            data = selected_data[damper_idx]
            color = DAMPER_COLORS[damper_idx]

            valid = data["valid"]

            if not np.any(valid):
                continue

            comp_velocity = data["compression_velocity"][valid]
            comp_force = data["compression_force"][valid]

            reb_velocity = data["rebound_velocity"][valid]
            reb_force = data["rebound_force"][valid]

            # Compression: positive velocity.
            # Rebound: negative velocity.
            # Plot lines in ascending test-speed order.

            self.ax.plot(
                comp_velocity,
                comp_force,
                color=color,
                linewidth=1.3,
                alpha=0.8
            )

            self.ax.scatter(
                comp_velocity,
                comp_force,
                color=color,
                marker="o",
                s=48,
                edgecolors="black",
                linewidths=0.45,
                label=str(self.damper_names[damper_idx]),
                zorder=3
            )

            self.ax.plot(
                reb_velocity,
                reb_force,
                color=color,
                linewidth=1.3,
                alpha=0.8
            )

            self.ax.scatter(
                reb_velocity,
                reb_force,
                color=color,
                marker="s",
                s=48,
                edgecolors="black",
                linewidths=0.45,
                zorder=3
            )

        self.ax.set_title(
            f"{self.valve_var.get()} | PVP Force vs. Velocity"
        )

        self.ax.set_xlabel(
            f"Velocity ({self.velocity_units})"
        )

        self.ax.set_ylabel(
            f"Force ({self.force_units})"
        )

        self.ax.grid(True, alpha=0.3)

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

        self.ax.margins(x=0.08, y=0.12)

        # Use one legend entry per damper, rather than one per
        # compression/rebound series.
        handles, labels = self.ax.get_legend_handles_labels()

        unique = {}
        for handle, label in zip(handles, labels):
            if label not in unique:
                unique[label] = handle

        if unique:
            self.ax.legend(
                unique.values(),
                unique.keys(),
                loc="best",
                fontsize=8
            )

        self.canvas.draw()

    # ========================================================
    # PVP STATISTICS TABLE
    # ========================================================

    def update_statistics_table(self, selected_data):

        for item in self.statistics_table.get_children():
            self.statistics_table.delete(item)

        for damper_idx in range(DAMPER_COUNT):

            data = selected_data[damper_idx]

            values = []

            # Compression values in test-speed order.
            for value in data["compression_force"]:
                values.append(
                    "--" if not np.isfinite(value)
                    else f"{value:.1f}"
                )

            # Rebound values in test-speed order.
            for value in data["rebound_force"]:
                values.append(
                    "--" if not np.isfinite(value)
                    else f"{value:.1f}"
                )

            self.statistics_table.insert(
                "",
                "end",
                text=str(self.damper_names[damper_idx]),
                values=tuple(values)
            )

    # ========================================================
    # PVP COMPARISON CALCULATION
    # ========================================================

    def calculate_pvp_comparison(self, selected_data):

        # Each damper has ten comparison positions:
        # C2, C4, C6, C8, C10, R2, R4, R6, R8, R10.

        force_vectors = {}

        for damper_idx, data in selected_data.items():

            vector = np.concatenate((
                data["compression_force"],
                data["rebound_force"]
            ))

            force_vectors[damper_idx] = vector

        # Keep dampers with at least one complete PVP pair.
        valid_dampers = [
            idx for idx, data in selected_data.items()
            if data["points"] > 0
        ]

        if len(valid_dampers) < 2:
            return None

        matrix = np.vstack([
            force_vectors[idx]
            for idx in valid_dampers
        ])

        # Compare only PVP positions present for every damper
        # in this comparison. This prevents missing data from
        # changing the reference for individual dampers.
        common_points = np.all(
            np.isfinite(matrix),
            axis=0
        )

        if np.count_nonzero(common_points) < 2:
            return None

        comparison_matrix = matrix[:, common_points]

        median_reference = np.median(
            comparison_matrix,
            axis=0
        )

        reference_force = np.max(
            np.abs(median_reference)
        )

        if reference_force < 1e-12:
            return None

        results = {}

        for row_idx, damper_idx in enumerate(valid_dampers):

            deviation = np.abs(
                comparison_matrix[row_idx] - median_reference
            )

            normalized_deviation = (
                deviation / reference_force
            ) * 100

            results[damper_idx] = {
                "average": float(np.mean(normalized_deviation)),
                "maximum": float(np.max(normalized_deviation)),
                "points": int(np.count_nonzero(common_points))
            }

        median_damper_idx = min(
            results,
            key=lambda idx: results[idx]["average"]
        )

        return {
            "results": results,
            "median_damper_idx": median_damper_idx,
            "common_points": common_points,
            "reference_force": reference_force,
            "valid_dampers": valid_dampers
        }

    # ========================================================
    # COMPARISON REPORT
    # ========================================================

    def update_report(self, selected_data):

        for item in self.report_table.get_children():
            self.report_table.delete(item)

        comparison = self.calculate_pvp_comparison(selected_data)
        self.comparison_data = comparison

        if comparison is None:

            self.median_var.set(
                "Median representative damper: "
                "Unable to calculate comparison "
                "(insufficient shared PVP data)"
            )

            for damper_idx in range(DAMPER_COUNT):
                self.report_table.insert(
                    "",
                    "end",
                    text=str(self.damper_names[damper_idx]),
                    values=("Missing / insufficient", "--", "--")
                )

            return

        results = comparison["results"]
        median_idx = comparison["median_damper_idx"]

        median_name = self.damper_names[median_idx]
        valid_count = len(results)
        point_count = int(np.count_nonzero(comparison["common_points"]))

        self.median_var.set(
            f"Closest to group median: {median_name} | "
            f"{valid_count} dampers compared | "
            f"{point_count}/10 shared PVP points"
        )

        for damper_idx in range(DAMPER_COUNT):

            if damper_idx not in results:

                self.report_table.insert(
                    "",
                    "end",
                    text=str(self.damper_names[damper_idx]),
                    values=("Missing", "Missing", "--")
                )
                continue

            result = results[damper_idx]

            damper_name = str(self.damper_names[damper_idx])

            if damper_idx == median_idx:
                damper_name += " (Closest)"

            self.report_table.insert(
                "",
                "end",
                text=damper_name,
                values=(
                    f"{result['average']:.3f}%",
                    f"{result['maximum']:.3f}%",
                    result["points"]
                )
            )

    # ========================================================
    # CLOSE APPLICATION
    # ========================================================

    def close_application(self):

        plt.close(self.figure)
        self.root.destroy()


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()
    app = DHX2Viewer(root)
    root.mainloop()