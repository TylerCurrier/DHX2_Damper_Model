
# DHX2_DAMPER_VIEWER.py
# Tyler Currier
# November 5, 2026
# 49ers Racing IC - Vehicle Dynamics
#
# DHX2 Damper Regression Comparison Viewer
#
# Features:
#   - Load compressed NumPy damper model (.npz)
#   - Select test speed
#   - Select low/high speed valve configuration
#   - Select compression or rebound
#   - Display all eight damper regression curves
#   - Display regression coefficients
#   - Calculate average percentage deviation
#   - Calculate maximum percentage deviation
#   - Identify the damper closest to the median curve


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

DIRECTION_INDEX = {
    "Compression": 0,
    "Rebound": 1
}

# Number of points used to evaluate each regression curve
GRAPH_POINTS = 250

# Exclude median reference values below this fraction of
# the maximum absolute median force when calculating percentages.
# This prevents division by values near zero.
REFERENCE_FORCE_THRESHOLD = 0.01


# ============================================================
# APPLICATION CLASS
# ============================================================

class DHX2Viewer:

    def __init__(self, root):

        self.root = root

        self.root.title("DHX2 Damper Model Viewer")
        self.root.geometry("1500x900")
        self.root.minsize(1100, 700)

        # Loaded model data
        self.model = None

        self.coefficients = None
        self.test_speeds = None
        self.valve_settings = None
        self.damper_names = None

        self.selected_file = None

        # Current graph data
        self.velocity_grid = None
        self.force_curves = None
        self.median_curve = None

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

        self.create_interface()


    # ========================================================
    # INTERFACE CREATION
    # ========================================================

    def create_interface(self):

        # Main window layout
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
            text="Open Model",
            command=self.open_model
        )

        self.file_button.grid(
            row=0,
            column=0,
            padx=(0, 10)
        )

        self.filename_var = tk.StringVar(
            value="No model selected"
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
            text="Model Selection",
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
            (0, 1, 2),
            weight=1
        )

        # Speed dropdown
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

        # Valve dropdown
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
            sticky="ew",
            padx=(0, 10)
        )

        self.valve_dropdown.bind(
            "<<ComboboxSelected>>",
            self.update_view
        )

        # Direction dropdown
        ttk.Label(
            self.control_frame,
            text="Direction"
        ).grid(
            row=0,
            column=2,
            sticky="w"
        )

        self.direction_var = tk.StringVar(
            value="Compression"
        )

        self.direction_dropdown = ttk.Combobox(
            self.control_frame,
            textvariable=self.direction_var,
            values=["Compression", "Rebound"],
            state="readonly"
        )

        self.direction_dropdown.grid(
            row=1,
            column=2,
            sticky="ew"
        )

        self.direction_dropdown.bind(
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
        self.display_frame.columnconfigure(1, weight=4)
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
                width=20,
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
            text="Force vs. Velocity",
            padding=5
        )

        self.graph_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=5
        )

        self.figure, self.ax = plt.subplots(
            figsize=(8, 6),
            dpi=100
        )

        self.figure.subplots_adjust(
            left=0.12,
            right=0.97,
            top=0.95,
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
            "Select a Damper Model"
        )

        self.ax.set_xlabel(
            "Velocity (IPS)"
        )

        self.ax.set_ylabel(
            "Force"
        )

        self.ax.grid(True, alpha=0.3)

        self.canvas.draw()


        # ----------------------------------------------------
        # RIGHT: REGRESSION COEFFICIENTS
        # ----------------------------------------------------

        self.coefficient_frame = ttk.LabelFrame(
            self.display_frame,
            text="Regression Coefficients",
            padding=5
        )

        self.coefficient_frame.grid(
            row=0,
            column=2,
            sticky="ns",
            padx=(8, 0)
        )

        self.coefficient_frame.columnconfigure(
            0,
            weight=1
        )

        self.coefficient_frame.rowconfigure(
            0,
            weight=1
        )

        self.coefficient_table = ttk.Treeview(
            self.coefficient_frame,
            columns=("a", "b", "c"),
            show="tree headings",
            height=12
        )

        self.coefficient_table.heading(
            "#0",
            text="Damper"
        )

        self.coefficient_table.heading(
            "a",
            text="a"
        )

        self.coefficient_table.heading(
            "b",
            text="b"
        )

        self.coefficient_table.heading(
            "c",
            text="c"
        )

        self.coefficient_table.column(
            "#0",
            width=45,
            stretch=False
        )

        for column in ("a", "b", "c"):

            self.coefficient_table.column(
                column,
                width=95,
                anchor="center"
            )

        self.coefficient_table.grid(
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

        # Median damper identification
        self.median_var = tk.StringVar(
            value="Median damper: --"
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
                "maximum"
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
            text="Average Deviation (%)"
        )

        self.report_table.heading(
            "maximum",
            text="Maximum Deviation (%)"
        )

        self.report_table.column(
            "#0",
            width=100
        )

        self.report_table.column(
            "average",
            width=200,
            anchor="center"
        )

        self.report_table.column(
            "maximum",
            width=200,
            anchor="center"
        )

        self.report_table.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        self.status_var = tk.StringVar(
            value="Waiting for model selection."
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

            title="Select DHX2 Damper Model",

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

            model = np.load(
                selected_file,
                allow_pickle=False
            )

            # Extract model data
            coefficients = model["coefficients"]

            test_speeds = model["test_speeds"]

            valve_settings = model["valve_settings"]

            damper_names = model["damper_names"]

            # Validate array dimensions
            expected_shape = (
                DAMPER_COUNT,
                len(test_speeds),
                len(valve_settings),
                2,
                3
            )

            if coefficients.shape != expected_shape:
                raise ValueError(
                    f"Unexpected coefficient array shape: "
                    f"{coefficients.shape}. "
                    f"Expected {expected_shape}."
                )

            if len(damper_names) != DAMPER_COUNT:
                raise ValueError(
                    "Unexpected number of dampers in model."
                )

            if valve_settings.shape != (len(valve_settings), 2):
                raise ValueError(
                    "Invalid valve settings array."
                )

            if len(np.unique(valve_settings, axis=0)) != len(valve_settings):
                raise ValueError(
                    "Duplicate valve configurations found."
                )

            if not np.all(np.isfinite(test_speeds)):
                raise ValueError(
                    "Invalid test speed metadata."
                )

            if not np.all(np.isfinite(valve_settings)):
                raise ValueError(
                    "Invalid valve setting metadata."
                )

            if not np.all(test_speeds > 0):
                raise ValueError(
                    "Test speeds must be positive."
                )

            if not np.all(np.isfinite(coefficients) | np.isnan(coefficients)):
                raise ValueError(
                    "Coefficient array contains invalid values."
                )

            if not np.any(np.isfinite(coefficients)):
                raise ValueError(
                    "Model contains no valid regressions."
                )

            model.close()

            # Store loaded data
            self.model = selected_file

            self.coefficients = coefficients

            self.test_speeds = test_speeds

            self.valve_settings = valve_settings

            self.damper_names = damper_names

            self.selected_file = Path(selected_file)

            self.filename_var.set(
                self.selected_file.name
            )

            # Populate dropdowns
            self.populate_dropdowns()

            # Display first available configuration
            self.update_view()

            self.status_var.set(
                "Model loaded successfully."
            )

        except Exception as error:

            messagebox.showerror(
                "Model Loading Error",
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
    # GET SELECTED ARRAY INDICES
    # ========================================================

    def get_selection(self):

        speed = float(
            self.speed_var.get()
        )

        valve_text = self.valve_var.get()

        # Find speed index
        speed_idx = int(
            np.where(
                self.test_speeds == speed
            )[0][0]
        )

        # Find valve index
        valve_idx = int(
            np.where(
                [
                    f"LS {ls} / HS {hs}"
                    for ls, hs in self.valve_settings
                ] == valve_text
            )[0][0]
        )

        # Direction index
        direction_idx = DIRECTION_INDEX[
            self.direction_var.get()
        ]

        return speed_idx, valve_idx, direction_idx


    # ========================================================
    # UPDATE VIEW
    # ========================================================

    def update_view(self, event=None):

        if self.coefficients is None:
            return

        try:

            speed_idx, valve_idx, direction_idx = (
                self.get_selection()
            )

            speed = self.test_speeds[speed_idx]

            # Extract selected regression coefficients
            selected_coefficients = self.coefficients[
                :,
                speed_idx,
                valve_idx,
                direction_idx,
                :
            ]

            # Update graph
            self.update_graph(
                selected_coefficients,
                speed
            )

            # Update coefficient table
            self.update_coefficient_table(
                selected_coefficients
            )

            # Update comparison report
            self.update_report(
                selected_coefficients,
                speed,
                direction_idx
            )

            self.status_var.set(
                f"Displaying {speed} IPS | "
                f"{self.valve_var.get()} | "
                f"{self.direction_var.get()}"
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
        selected_coefficients,
        speed
    ):

        self.ax.clear()

        # Velocity range
        if self.direction_var.get() == "Compression":

            velocity = np.linspace(
                0,
                speed,
                GRAPH_POINTS
            )

        else:

            velocity = np.linspace(
                -speed,
                0,
                GRAPH_POINTS
            )

        self.velocity_grid = velocity

        self.force_curves = np.full(
            (DAMPER_COUNT, GRAPH_POINTS),
            np.nan
        )

        # Generate all eight curves
        for i in range(DAMPER_COUNT):

            a, b, c = selected_coefficients[i]

            if not np.all(np.isfinite([a, b, c])):
                continue

            force = (
                a * velocity**2
                + b * velocity
                + c
            )

            self.force_curves[i] = force

            self.ax.plot(
                velocity,
                force,
                color=DAMPER_COLORS[i],
                linewidth=2,
                label=str(self.damper_names[i])
            )

        # Graph formatting
        self.ax.set_title(
            f"{self.direction_var.get()} | {speed} IPS"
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

        self.ax.axhline(
            0,
            color="black",
            linewidth=0.6,
            alpha=0.5
        )

        self.ax.axvline(
            0,
            color="black",
            linewidth=0.6,
            alpha=0.5
        )

        self.ax.margins(
            x=0.03,
            y=0.08
        )

        self.canvas.draw()


    # ========================================================
    # COEFFICIENT TABLE
    # ========================================================

    def update_coefficient_table(
        self,
        selected_coefficients
    ):

        # Clear previous entries
        for item in self.coefficient_table.get_children():

            self.coefficient_table.delete(item)

        # Populate coefficients
        for i in range(DAMPER_COUNT):

            a, b, c = selected_coefficients[i]

            if np.all(np.isfinite([a, b, c])):

                values = (
                    f"{a:.4e}",
                    f"{b:.4e}",
                    f"{c:.4e}"
                )

            else:

                values = (
                    "--",
                    "--",
                    "--"
                )

            self.coefficient_table.insert(
                "",
                "end",
                text=str(self.damper_names[i]),
                values=values
            )


    # ========================================================
    # MEDIAN AND DEVIATION CALCULATIONS
    # ========================================================

    def calculate_deviations(self):

        if self.force_curves is None:
            return None

        # Identify dampers with valid regressions
        valid_dampers = np.all(
            np.isfinite(self.force_curves),
            axis=1
        )

        valid_curves = self.force_curves[
            valid_dampers
        ]

        if len(valid_curves) == 0:

            return None

        # Calculate pointwise median force curve
        median_curve = np.median(
            valid_curves,
            axis=0
        )

        self.median_curve = median_curve

        # Establish reference threshold to avoid division
        # by zero or near-zero median force values.
        max_reference_force = np.max(
            np.abs(median_curve)
        )

        reference_threshold = max(
            1e-12,
            REFERENCE_FORCE_THRESHOLD
            * max_reference_force
        )

        valid_reference = (
            np.abs(median_curve) > reference_threshold
        )

        if not np.any(valid_reference):

            return None

        # Calculate absolute percentage deviation
        results = {}

        for i in range(DAMPER_COUNT):

            if not valid_dampers[i]:
                continue

            curve = self.force_curves[i]

            absolute_deviation = np.abs(
                curve - median_curve
            )

            percentage_deviation = (
                absolute_deviation[valid_reference]
                / np.abs(median_curve[valid_reference])
            ) * 100

            average_deviation = np.mean(
                percentage_deviation
            )

            maximum_deviation = np.max(
                percentage_deviation
            )

            results[i] = {
                "average": average_deviation,
                "maximum": maximum_deviation
            }

        # Identify damper closest to median
        # based on lowest average percentage deviation.
        median_damper_idx = min(
            results,
            key=lambda i: results[i]["average"]
        )

        return {
            "results": results,
            "median_curve": median_curve,
            "median_damper_idx": median_damper_idx,
            "valid_dampers": valid_dampers,
            "reference_threshold": reference_threshold,
            "valid_reference_points": np.count_nonzero(
                valid_reference
            )
        }


    # ========================================================
    # COMPARISON REPORT
    # ========================================================

    def update_report(
        self,
        selected_coefficients,
        speed,
        direction_idx
    ):

        # Clear previous report
        for item in self.report_table.get_children():

            self.report_table.delete(item)

        comparison = self.calculate_deviations()

        if comparison is None:

            self.median_var.set(
                "Median damper: Unable to calculate"
            )

            return

        results = comparison["results"]

        median_idx = comparison["median_damper_idx"]

        median_name = self.damper_names[median_idx]

        # Median damper identification
        self.median_var.set(
            f"Median representative damper: {median_name} "
            f"| {len(results)} valid dampers"
        )

        # Populate report
        for i in range(DAMPER_COUNT):

            if i not in results:

                self.report_table.insert(
                    "",
                    "end",
                    text=str(self.damper_names[i]),
                    values=("Missing", "Missing")
                )

                continue

            average = results[i]["average"]

            maximum = results[i]["maximum"]

            if i == median_idx:

                damper_name = (
                    f"{self.damper_names[i]} (Median)"
                )

            else:

                damper_name = str(
                    self.damper_names[i]
                )

            self.report_table.insert(
                "",
                "end",
                text=damper_name,
                values=(
                    f"{average:.3f}%",
                    f"{maximum:.3f}%"
                )
            )

        if len(results) < DAMPER_COUNT:

            self.status_var.set(
                f"Warning: Only {len(results)} of "
                f"{DAMPER_COUNT} dampers have valid regressions."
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
