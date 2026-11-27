
"""
MODEL_EVAL_VIEWER.py

Displays compression and rebound PVP data on one shared graph.

Compression:
    Positive velocity side
    Independent quadratic regression through (0, 0)

Rebound:
    Negative velocity side
    Independent quadratic regression through (0, 0)

Expected NPZ keys:
    compression_pvp
    rebound_pvp
    compression_velocity
    rebound_velocity
    valve_settings
    test_speeds

Expected valve_settings format:
    [LS clicks, HS clicks]

Expected PVP array shape:
    [Valve Configuration, Test Speed]
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = "1500x900"

COMPRESSION_COLOR = "#2878C8"
REBOUND_COLOR = "#E28B32"

GRAPH_BACKGROUND = "#FFFFFF"
WINDOW_BACKGROUND = "#F2F3F5"
TEXT_COLOR = "#30343B"
GRID_COLOR = "#D9DDE3"

GRAPH_POINTS = 300


# ============================================================
# MAIN VIEWER
# ============================================================

class ModelEvalViewer:

    def __init__(self, root):

        self.root = root
        self.root.title("MODEL EVAL - PVP Viewer")
        self.root.geometry(WINDOW_SIZE)
        self.root.minsize(1100, 700)
        self.root.configure(bg=WINDOW_BACKGROUND)

        # Data
        self.compression_pvp = None
        self.rebound_pvp = None

        self.compression_velocity = None
        self.rebound_velocity = None

        self.valve_settings = None
        self.test_speeds = None

        self.shock_model = ""
        self.shock_number = ""

        self.available_hs = []
        self.available_ls = []

        self.current_file = None

        # Dropdown variables
        self.comp_hs_var = tk.StringVar()
        self.comp_ls_var = tk.StringVar()

        self.reb_hs_var = tk.StringVar()
        self.reb_ls_var = tk.StringVar()

        # Configure styling
        self.configure_styles()

        # Build interface
        self.build_interface()

    # ========================================================
    # STYLING
    # ========================================================

    def configure_styles(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TFrame",
            background=WINDOW_BACKGROUND
        )

        style.configure(
            "TLabel",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 10)
        )

        style.configure(
            "Title.TLabel",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 17, "bold")
        )

        style.configure(
            "Section.TLabel",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 12, "bold")
        )

        style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=6
        )

        style.configure(
            "TCombobox",
            font=("Segoe UI", 10),
            padding=5,
            fieldbackground="#FFFFFF",
            background="#FFFFFF"
        )

        style.configure(
            "TLabelframe",
            background=WINDOW_BACKGROUND
        )

        style.configure(
            "TLabelframe.Label",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 11, "bold")
        )

    # ========================================================
    # INTERFACE
    # ========================================================

    def build_interface(self):

        # ----------------------------------------------------
        # TOP BAR
        # ----------------------------------------------------

        top_frame = ttk.Frame(self.root, padding=(15, 12))
        top_frame.pack(fill=tk.X)

        title = ttk.Label(
            top_frame,
            text="MODEL EVAL - PVP Viewer",
            style="Title.TLabel"
        )

        title.pack(side=tk.LEFT)

        self.file_label = ttk.Label(
            top_frame,
            text="No file loaded"
        )

        self.file_label.pack(side=tk.LEFT, padx=25)

        load_button = ttk.Button(
            top_frame,
            text="Load NPZ File",
            command=self.load_file
        )

        load_button.pack(side=tk.RIGHT)

        # ----------------------------------------------------
        # MAIN CONTENT
        # ----------------------------------------------------

        main_frame = ttk.Frame(self.root, padding=(12, 5))
        main_frame.pack(fill=tk.BOTH, expand=True)

        main_frame.columnconfigure(0, weight=5)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # ----------------------------------------------------
        # GRAPH FRAME
        # ----------------------------------------------------

        graph_frame = ttk.Frame(main_frame)
        graph_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        self.figure = Figure(
            figsize=(10, 8),
            dpi=100,
            facecolor=GRAPH_BACKGROUND
        )

        self.ax = self.figure.add_subplot(111)

        self.configure_graph()

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=graph_frame
        )

        self.canvas_widget = self.canvas.get_tk_widget()

        self.canvas_widget.pack(
            fill=tk.BOTH,
            expand=True
        )

        # ----------------------------------------------------
        # CONTROL FRAME
        # ----------------------------------------------------

        control_frame = ttk.Frame(
            main_frame,
            padding=(8, 5)
        )

        control_frame.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        control_frame.columnconfigure(0, weight=1)

        # Compression controls
        self.build_direction_controls(
            control_frame,
            "COMPRESSION",
            COMPRESSION_COLOR,
            self.comp_hs_var,
            self.comp_ls_var,
            0
        )

        # Rebound controls
        self.build_direction_controls(
            control_frame,
            "REBOUND",
            REBOUND_COLOR,
            self.reb_hs_var,
            self.reb_ls_var,
            1
        )

        # ----------------------------------------------------
        # INFORMATION
        # ----------------------------------------------------

        info_frame = ttk.LabelFrame(
            control_frame,
            text="Model Information",
            padding=10
        )

        info_frame.grid(
            row=2,
            column=0,
            sticky="ew",
            pady=(20, 0)
        )

        self.info_label = ttk.Label(
            info_frame,
            text="Load an NPZ file to begin.",
            justify=tk.LEFT,
            wraplength=220
        )

        self.info_label.pack(
            anchor=tk.W,
            fill=tk.X
        )

    # ========================================================
    # DIRECTION CONTROLS
    # ========================================================

    def build_direction_controls(
        self,
        parent,
        title,
        color,
        hs_variable,
        ls_variable,
        row
    ):

        frame = ttk.LabelFrame(
            parent,
            text=title,
            padding=12
        )

        frame.grid(
            row=row,
            column=0,
            sticky="ew",
            pady=(5, 10)
        )

        frame.columnconfigure(0, weight=1)

        title_label = tk.Label(
            frame,
            text=title,
            bg=WINDOW_BACKGROUND,
            fg=color,
            font=("Segoe UI", 13, "bold")
        )

        title_label.grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 12)
        )

        ttk.Label(
            frame,
            text="High Speed (clicks)"
        ).grid(
            row=1,
            column=0,
            sticky="w"
        )

        hs_dropdown = ttk.Combobox(
            frame,
            textvariable=hs_variable,
            state="readonly",
            width=15
        )

        hs_dropdown.grid(
            row=2,
            column=0,
            sticky="ew",
            pady=(3, 10)
        )

        ttk.Label(
            frame,
            text="Low Speed (clicks)"
        ).grid(
            row=3,
            column=0,
            sticky="w"
        )

        ls_dropdown = ttk.Combobox(
            frame,
            textvariable=ls_variable,
            state="readonly",
            width=15
        )

        ls_dropdown.grid(
            row=4,
            column=0,
            sticky="ew",
            pady=(3, 5)
        )

        # Store dropdown references
        if title == "COMPRESSION":

            self.comp_hs_dropdown = hs_dropdown
            self.comp_ls_dropdown = ls_dropdown

            hs_dropdown.bind(
                "<<ComboboxSelected>>",
                lambda event: self.update_graph()
            )

            ls_dropdown.bind(
                "<<ComboboxSelected>>",
                lambda event: self.update_graph()
            )

        else:

            self.reb_hs_dropdown = hs_dropdown
            self.reb_ls_dropdown = ls_dropdown

            hs_dropdown.bind(
                "<<ComboboxSelected>>",
                lambda event: self.update_graph()
            )

            ls_dropdown.bind(
                "<<ComboboxSelected>>",
                lambda event: self.update_graph()
            )

    # ========================================================
    # GRAPH CONFIGURATION
    # ========================================================

    def configure_graph(self):

        self.ax.clear()

        self.ax.set_facecolor(GRAPH_BACKGROUND)

        self.ax.set_title(
            "Damper Peak Velocity Point Characteristics",
            fontsize=15,
            fontweight="bold",
            color=TEXT_COLOR,
            pad=15
        )

        self.ax.set_xlabel(
            "Velocity (in/s)",
            fontsize=12,
            color=TEXT_COLOR
        )

        self.ax.set_ylabel(
            "Force (lbs)",
            fontsize=12,
            color=TEXT_COLOR
        )

        self.ax.grid(
            True,
            color=GRID_COLOR,
            linewidth=0.8,
            alpha=0.8
        )

        self.ax.axhline(
            0,
            color="#606770",
            linewidth=1.0
        )

        self.ax.axvline(
            0,
            color="#606770",
            linewidth=1.0
        )

        self.ax.tick_params(
            colors=TEXT_COLOR,
            labelsize=10
        )

        for spine in self.ax.spines.values():
            spine.set_color(GRID_COLOR)

        self.figure.tight_layout()

    # ========================================================
    # FILE LOADING
    # ========================================================

    def load_file(self):

        initial_directory = (
            Path(__file__).resolve().parent / "DATA_MODEL_EVAL"
        )

        if not initial_directory.exists():
            initial_directory = Path(__file__).resolve().parent

        file_path = filedialog.askopenfilename(
            title="Select MODEL EVAL NPZ File",
            initialdir=initial_directory,
            filetypes=[
                ("NumPy Archive", "*.npz"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        try:

            data = np.load(
                file_path,
                allow_pickle=False
            )

            required_keys = [
                "compression_pvp",
                "rebound_pvp",
                "compression_velocity",
                "rebound_velocity",
                "valve_settings",
                "test_speeds"
            ]

            missing_keys = [
                key for key in required_keys
                if key not in data
            ]

            if missing_keys:

                raise ValueError(
                    "The NPZ file is missing these required arrays:\n"
                    + "\n".join(missing_keys)
                )

            self.compression_pvp = np.asarray(
                data["compression_pvp"],
                dtype=float
            )

            self.rebound_pvp = np.asarray(
                data["rebound_pvp"],
                dtype=float
            )

            self.compression_velocity = np.asarray(
                data["compression_velocity"],
                dtype=float
            )

            self.rebound_velocity = np.asarray(
                data["rebound_velocity"],
                dtype=float
            )

            self.valve_settings = np.asarray(
                data["valve_settings"],
                dtype=int
            )

            self.test_speeds = np.asarray(
                data["test_speeds"],
                dtype=float
            )

            # Optional metadata
            self.shock_model = self.read_optional_string(
                data,
                "shock_model"
            )

            if not self.shock_model:
                self.shock_model = self.read_optional_string(
                    data,
                    "manufacturer"
                )

            self.shock_number = self.read_optional_string(
                data,
                "shock_number"
            )

            data.close()

            self.validate_data()

            self.current_file = file_path

            self.file_label.config(
                text=Path(file_path).name
            )

            self.populate_dropdowns()

            self.update_graph()

        except Exception as error:

            messagebox.showerror(
                "File Loading Error",
                str(error)
            )

    # ========================================================
    # OPTIONAL METADATA
    # ========================================================

    @staticmethod
    def read_optional_string(data, key):

        if key not in data:
            return ""

        value = np.asarray(data[key])

        if value.size == 0:
            return ""

        return str(value.item())

    # ========================================================
    # DATA VALIDATION
    # ========================================================

    def validate_data(self):

        if self.valve_settings.ndim != 2:
            raise ValueError(
                "valve_settings must be a 2D array."
            )

        if self.valve_settings.shape[1] != 2:
            raise ValueError(
                "valve_settings must contain [LS, HS] columns."
            )

        expected_shape = (
            len(self.valve_settings),
            len(self.test_speeds)
        )

        arrays = {
            "compression_pvp": self.compression_pvp,
            "rebound_pvp": self.rebound_pvp,
            "compression_velocity": self.compression_velocity,
            "rebound_velocity": self.rebound_velocity
        }

        for name, array in arrays.items():

            if array.shape != expected_shape:

                raise ValueError(
                    f"{name} has shape {array.shape}, "
                    f"but expected {expected_shape}."
                )

        self.available_ls = sorted(
            np.unique(self.valve_settings[:, 0]).tolist()
        )

        self.available_hs = sorted(
            np.unique(self.valve_settings[:, 1]).tolist()
        )

    # ========================================================
    # DROPDOWN POPULATION
    # ========================================================

    def populate_dropdowns(self):

        hs_values = [
            str(value) for value in self.available_hs
        ]

        ls_values = [
            str(value) for value in self.available_ls
        ]

        self.comp_hs_dropdown["values"] = hs_values
        self.comp_ls_dropdown["values"] = ls_values

        self.reb_hs_dropdown["values"] = hs_values
        self.reb_ls_dropdown["values"] = ls_values

        # Default to the lowest HS and LS settings
        default_hs = str(self.available_hs[0])
        default_ls = str(self.available_ls[0])

        self.comp_hs_var.set(default_hs)
        self.comp_ls_var.set(default_ls)

        self.reb_hs_var.set(default_hs)
        self.reb_ls_var.set(default_ls)

    # ========================================================
    # VALVE CONFIGURATION LOOKUP
    # ========================================================

    def get_valve_index(self, hs, ls):

        matches = np.where(
            (self.valve_settings[:, 0] == ls) &
            (self.valve_settings[:, 1] == hs)
        )[0]

        if len(matches) == 0:
            return None

        return int(matches[0])

    # ========================================================
    # REGRESSION
    # ========================================================

    @staticmethod
    def calculate_regression(velocity, force):

        """
        Fits:

            F(v) = a*v^2 + b*v

        There is intentionally no constant term.
        Therefore, the regression always passes through (0, 0).
        """

        velocity = np.asarray(velocity, dtype=float)
        force = np.asarray(force, dtype=float)

        valid = (
            np.isfinite(velocity) &
            np.isfinite(force)
        )

        velocity = velocity[valid]
        force = force[valid]

        if len(velocity) < 2:
            return None

        if np.unique(velocity).size < 2:
            return None

        matrix = np.column_stack([
            velocity ** 2,
            velocity
        ])

        coefficients, _, _, _ = np.linalg.lstsq(
            matrix,
            force,
            rcond=None
        )

        a, b = coefficients

        predicted = matrix @ coefficients

        ss_res = np.sum((force - predicted) ** 2)
        ss_tot = np.sum((force - np.mean(force)) ** 2)

        if ss_tot > 0:
            r_squared = 1 - (ss_res / ss_tot)
        else:
            r_squared = np.nan

        return a, b, r_squared

    # ========================================================
    # PLOT DIRECTION
    # ========================================================

    def plot_direction(
        self,
        direction,
        hs,
        ls,
        pvp_array,
        velocity_array,
        color,
        label
    ):

        valve_index = self.get_valve_index(hs, ls)

        if valve_index is None:

            self.ax.text(
                0.5,
                0.5,
                f"{label}: Configuration HS {hs} / LS {ls} unavailable",
                transform=self.ax.transAxes,
                ha="center",
                va="center",
                color=color,
                fontsize=10
            )

            return

        force = pvp_array[valve_index, :]

        raw_velocity = velocity_array[valve_index, :]

        # Keep the two directions on opposite sides of the origin.
        # This also handles archives that store velocity magnitudes.
        if direction == "compression":
            velocity = np.abs(raw_velocity)
        else:
            velocity = -np.abs(raw_velocity)

        valid = (
            np.isfinite(force) &
            np.isfinite(velocity)
        )

        valid_force = force[valid]
        valid_velocity = velocity[valid]
        valid_speeds = self.test_speeds[valid]

        if len(valid_velocity) == 0:
            return

        # ----------------------------------------------------
        # PVP DATA POINTS
        # ----------------------------------------------------

        self.ax.scatter(
            valid_velocity,
            valid_force,
            s=100,
            color=color,
            edgecolors="#333333",
            linewidths=0.7,
            alpha=0.95,
            label=f"{label} PVP"
        )

        # Speed labels
        for x, y, speed in zip(
            valid_velocity,
            valid_force,
            valid_speeds
        ):

            self.ax.annotate(
                f"{speed:g}",
                (x, y),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8,
                color=color,
                alpha=0.9
            )

        # ----------------------------------------------------
        # QUADRATIC REGRESSION
        # ----------------------------------------------------

        regression = self.calculate_regression(
            valid_velocity,
            valid_force
        )

        if regression is None:
            return

        a, b, r_squared = regression

        if direction == "compression":

            x_curve = np.linspace(
                0,
                max(valid_velocity),
                GRAPH_POINTS
            )

        else:

            x_curve = np.linspace(
                min(valid_velocity),
                0,
                GRAPH_POINTS
            )

        y_curve = (
            a * x_curve ** 2 +
            b * x_curve
        )

        self.ax.plot(
            x_curve,
            y_curve,
            color=color,
            linewidth=2.5,
            alpha=0.55,
            label=f"{label} Regression"
        )

        # ----------------------------------------------------
        # EQUATION INFORMATION
        # ----------------------------------------------------

        equation_text = (
            f"{label}  HS {hs} / LS {ls}\n"
            f"F(v) = {a:.4f}v² + {b:.4f}v\n"
            f"R² = {r_squared:.4f}"
            if np.isfinite(r_squared)
            else
            f"{label}  HS {hs} / LS {ls}\n"
            f"F(v) = {a:.4f}v² + {b:.4f}v\n"
            f"R² = N/A"
        )

        self.ax.plot(
            [],
            [],
            color=color,
            linewidth=2.5,
            alpha=0.55,
            label=equation_text
        )

    # ========================================================
    # UPDATE GRAPH
    # ========================================================

    def update_graph(self):

        if self.compression_pvp is None:
            return

        self.configure_graph()

        # ----------------------------------------------------
        # COMPRESSION SELECTION
        # ----------------------------------------------------

        try:

            comp_hs = int(self.comp_hs_var.get())
            comp_ls = int(self.comp_ls_var.get())

            reb_hs = int(self.reb_hs_var.get())
            reb_ls = int(self.reb_ls_var.get())

        except ValueError:
            return

        # ----------------------------------------------------
        # COMPRESSION
        # ----------------------------------------------------

        self.plot_direction(
            direction="compression",
            hs=comp_hs,
            ls=comp_ls,
            pvp_array=self.compression_pvp,
            velocity_array=self.compression_velocity,
            color=COMPRESSION_COLOR,
            label="Compression"
        )

        # ----------------------------------------------------
        # REBOUND
        # ----------------------------------------------------

        self.plot_direction(
            direction="rebound",
            hs=reb_hs,
            ls=reb_ls,
            pvp_array=self.rebound_pvp,
            velocity_array=self.rebound_velocity,
            color=REBOUND_COLOR,
            label="Rebound"
        )

        # ----------------------------------------------------
        # AXIS LIMITS
        # ----------------------------------------------------

        all_velocity = []

        for direction, hs, ls, velocity_array in [
            (
                "compression",
                comp_hs,
                comp_ls,
                self.compression_velocity
            ),
            (
                "rebound",
                reb_hs,
                reb_ls,
                self.rebound_velocity
            )
        ]:

            index = self.get_valve_index(hs, ls)

            if index is None:
                continue

            values = velocity_array[index, :]
            values = values[np.isfinite(values)]

            if len(values):
                all_velocity.extend(np.abs(values).tolist())

        if all_velocity:

            maximum_velocity = max(all_velocity) * 1.15

            if maximum_velocity == 0:
                maximum_velocity = 1

            self.ax.set_xlim(
                -maximum_velocity,
                maximum_velocity
            )

        # ----------------------------------------------------
        # TITLE / LEGEND
        # ----------------------------------------------------

        title = "Damper PVP Characteristics"

        if self.shock_model:
            title += f" - {self.shock_model}"

        if self.shock_number:
            title += f" {self.shock_number}"

        self.ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
            color=TEXT_COLOR,
            pad=15
        )

        self.ax.legend(
            loc="best",
            fontsize=8,
            framealpha=0.95,
            facecolor="#FFFFFF",
            edgecolor=GRID_COLOR
        )

        self.figure.tight_layout()

        self.canvas.draw_idle()

        # ----------------------------------------------------
        # MODEL INFORMATION
        # ----------------------------------------------------

        self.info_label.config(
            text=(
                f"File:\n{Path(self.current_file).name}\n\n"
                f"Test speeds:\n"
                f"{', '.join(str(x) for x in self.test_speeds)} IPS\n\n"
                f"Compression:\n"
                f"HS {comp_hs} / LS {comp_ls}\n\n"
                f"Rebound:\n"
                f"HS {reb_hs} / LS {reb_ls}\n\n"
                f"Valve configurations:\n"
                f"{len(self.valve_settings)}"
            )
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ModelEvalViewer(root)

    root.mainloop()
