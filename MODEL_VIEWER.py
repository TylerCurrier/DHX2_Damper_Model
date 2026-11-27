
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = "1500x900"

COMPRESSION_COLOR = "#2878C8"
REBOUND_COLOR = "#E28B32"

WINDOW_BACKGROUND = "#F2F3F5"
GRAPH_BACKGROUND = "#FFFFFF"
TEXT_COLOR = "#30343B"
GRID_COLOR = "#D9DDE3"

GRAPH_POINTS = 300


# ============================================================
# MODEL EVALUATION VIEWER
# ============================================================

class ModelEvalViewer:

    def __init__(self, root):

        self.root = root
        self.root.title("MODEL EVAL Viewer")
        self.root.geometry(WINDOW_SIZE)
        self.root.configure(bg=WINDOW_BACKGROUND)

        # ----------------------------------------------------
        # DATA
        # ----------------------------------------------------

        self.data = None
        self.current_file = None

        self.compression_pvp = None
        self.rebound_pvp = None

        self.compression_velocity = None
        self.rebound_velocity = None

        self.valve_settings = None
        self.test_speeds = None

        self.fixed_y_limits = None

        # ----------------------------------------------------
        # DISPLAY SETTINGS
        # ----------------------------------------------------

        self.display_mode = tk.StringVar(value="Regression")

        self.compression_ls = tk.StringVar()
        self.compression_hs = tk.StringVar()

        self.rebound_ls = tk.StringVar()
        self.rebound_hs = tk.StringVar()

        # ----------------------------------------------------
        # INITIALIZE UI
        # ----------------------------------------------------

        self.setup_style()
        self.create_widgets()

    # ========================================================
    # STYLE
    # ========================================================

    def setup_style(self):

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
            "Header.TLabel",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 16, "bold")
        )

        style.configure(
            "Section.TLabel",
            background=WINDOW_BACKGROUND,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 11, "bold")
        )

        style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=(10, 5)
        )

        style.configure(
            "TCombobox",
            font=("Segoe UI", 10),
            padding=4
        )

    # ========================================================
    # UI CREATION
    # ========================================================

    def create_widgets(self):

        # ----------------------------------------------------
        # TOP BAR
        # ----------------------------------------------------

        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill="x", padx=15, pady=(12, 5))

        title = ttk.Label(
            top_frame,
            text="MODEL EVAL VIEWER",
            style="Header.TLabel"
        )
        title.pack(side="left")

        self.file_label = ttk.Label(
            top_frame,
            text="No file loaded"
        )
        self.file_label.pack(side="left", padx=25)

        load_button = ttk.Button(
            top_frame,
            text="Load File",
            command=self.load_file
        )
        load_button.pack(side="right")

        # ----------------------------------------------------
        # CONTROL PANEL
        # ----------------------------------------------------

        control_frame = ttk.Frame(self.root)
        control_frame.pack(fill="x", padx=15, pady=10)

        # Compression controls

        compression_frame = ttk.Frame(control_frame)
        compression_frame.pack(side="left", padx=(0, 35))

        ttk.Label(
            compression_frame,
            text="COMPRESSION",
            style="Section.TLabel"
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 5))

        ttk.Label(
            compression_frame,
            text="LS"
        ).grid(row=1, column=0, padx=(0, 5))

        self.compression_ls_dropdown = ttk.Combobox(
            compression_frame,
            textvariable=self.compression_ls,
            state="readonly",
            width=6
        )
        self.compression_ls_dropdown.grid(row=1, column=1, padx=(0, 12))
        self.compression_ls_dropdown.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_graph()
        )

        ttk.Label(
            compression_frame,
            text="HS"
        ).grid(row=1, column=2, padx=(0, 5))

        self.compression_hs_dropdown = ttk.Combobox(
            compression_frame,
            textvariable=self.compression_hs,
            state="readonly",
            width=6
        )
        self.compression_hs_dropdown.grid(row=1, column=3)
        self.compression_hs_dropdown.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_graph()
        )

        # Rebound controls

        rebound_frame = ttk.Frame(control_frame)
        rebound_frame.pack(side="left", padx=(0, 35))

        ttk.Label(
            rebound_frame,
            text="REBOUND",
            style="Section.TLabel"
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 5))

        ttk.Label(
            rebound_frame,
            text="LS"
        ).grid(row=1, column=0, padx=(0, 5))

        self.rebound_ls_dropdown = ttk.Combobox(
            rebound_frame,
            textvariable=self.rebound_ls,
            state="readonly",
            width=6
        )
        self.rebound_ls_dropdown.grid(row=1, column=1, padx=(0, 12))
        self.rebound_ls_dropdown.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_graph()
        )

        ttk.Label(
            rebound_frame,
            text="HS"
        ).grid(row=1, column=2, padx=(0, 5))

        self.rebound_hs_dropdown = ttk.Combobox(
            rebound_frame,
            textvariable=self.rebound_hs,
            state="readonly",
            width=6
        )
        self.rebound_hs_dropdown.grid(row=1, column=3)
        self.rebound_hs_dropdown.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_graph()
        )

        # Display mode

        mode_frame = ttk.Frame(control_frame)
        mode_frame.pack(side="right")

        ttk.Label(
            mode_frame,
            text="Display:"
        ).pack(side="left", padx=(0, 6))

        self.display_dropdown = ttk.Combobox(
            mode_frame,
            textvariable=self.display_mode,
            values=["Regression", "Connect Points"],
            state="readonly",
            width=15
        )
        self.display_dropdown.pack(side="left")

        self.display_dropdown.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_graph()
        )

        # ----------------------------------------------------
        # GRAPH
        # ----------------------------------------------------

        graph_frame = ttk.Frame(self.root)
        graph_frame.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=(5, 15)
        )

        self.fig, self.ax = plt.subplots(figsize=(12, 7))

        self.fig.patch.set_facecolor(GRAPH_BACKGROUND)
        self.ax.set_facecolor(GRAPH_BACKGROUND)

        self.ax.grid(
            True,
            color=GRID_COLOR,
            linewidth=0.8,
            alpha=0.8
        )

        self.ax.axhline(
            0,
            color="#555555",
            linewidth=1.0
        )

        self.ax.axvline(
            0,
            color="#555555",
            linewidth=1.0
        )

        self.ax.set_xlabel(
            "Velocity (in/s)",
            fontsize=11,
            color=TEXT_COLOR
        )

        self.ax.set_ylabel(
            "Force (lbs)",
            fontsize=11,
            color=TEXT_COLOR
        )

        self.ax.tick_params(
            colors=TEXT_COLOR
        )

        for spine in self.ax.spines.values():
            spine.set_color(GRID_COLOR)

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=graph_frame
        )

        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self.fig.tight_layout()

        self.canvas.draw()

    # ========================================================
    # LOAD FILE
    # ========================================================

    def load_file(self):

        file_path = filedialog.askopenfilename(
            title="Select MODEL EVAL File",
            filetypes=[
                ("NumPy Archive", "*.npz"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        try:

            loaded_data = np.load(
                file_path,
                allow_pickle=False
            )

            self.data = loaded_data

            self.compression_pvp = loaded_data["compression_pvp"]
            self.rebound_pvp = loaded_data["rebound_pvp"]

            self.compression_velocity = loaded_data["compression_velocity"]
            self.rebound_velocity = loaded_data["rebound_velocity"]

            self.valve_settings = loaded_data["valve_settings"]
            self.test_speeds = loaded_data["test_speeds"]

            self.validate_data()

            # Calculate Y-axis limits once for the loaded file.
            self.calculate_fixed_y_limits()

            self.current_file = file_path

            self.file_label.config(
                text=Path(file_path).name
            )

            self.populate_dropdowns()

            self.update_graph()

        except Exception as error:

            messagebox.showerror(
                "File Loading Error",
                f"Unable to load file:\n\n{error}"
            )

    # ========================================================
    # VALIDATE DATA
    # ========================================================

    def validate_data(self):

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
                    f"{name} has an unexpected shape.\n"
                    f"Expected: {expected_shape}\n"
                    f"Received: {array.shape}"
                )

        if self.valve_settings.ndim != 2 or self.valve_settings.shape[1] != 2:

            raise ValueError(
                "valve_settings must have two columns: [LS, HS]."
            )

    # ========================================================
    # FIXED Y-AXIS LIMITS
    # ========================================================

    def calculate_fixed_y_limits(self):

        all_forces = []

        for pvp_array in [
            self.compression_pvp,
            self.rebound_pvp
        ]:

            valid_forces = pvp_array[np.isfinite(pvp_array)]

            if len(valid_forces):

                all_forces.extend(
                    valid_forces.tolist()
                )

        if not all_forces:

            self.fixed_y_limits = (-100, 100)
            return

        max_force = max(
            abs(value) for value in all_forces
        )

        if max_force == 0:

            max_force = 1

        padding = max_force * 0.10

        self.fixed_y_limits = (
            -(max_force + padding),
            max_force + padding
        )

    # ========================================================
    # POPULATE DROPDOWNS
    # ========================================================

    def populate_dropdowns(self):

        ls_values = sorted(
            set(self.valve_settings[:, 0].tolist())
        )

        hs_values = sorted(
            set(self.valve_settings[:, 1].tolist())
        )

        ls_strings = [str(value) for value in ls_values]
        hs_strings = [str(value) for value in hs_values]

        self.compression_ls_dropdown["values"] = ls_strings
        self.compression_hs_dropdown["values"] = hs_strings

        self.rebound_ls_dropdown["values"] = ls_strings
        self.rebound_hs_dropdown["values"] = hs_strings

        # Default both directions to the first available configuration.

        first_ls = str(self.valve_settings[0, 0])
        first_hs = str(self.valve_settings[0, 1])

        self.compression_ls.set(first_ls)
        self.compression_hs.set(first_hs)

        self.rebound_ls.set(first_ls)
        self.rebound_hs.set(first_hs)

    # ========================================================
    # FIND VALVE CONFIGURATION
    # ========================================================

    def get_valve_index(self, ls, hs):

        matches = np.where(
            (self.valve_settings[:, 0] == ls) &
            (self.valve_settings[:, 1] == hs)
        )[0]

        if len(matches) == 0:
            return None

        return matches[0]

    # ========================================================
    # PLOT ONE DIRECTION
    # ========================================================

    def plot_direction(
        self,
        pvp_array,
        velocity_array,
        valve_index,
        direction
    ):

        if valve_index is None:
            return

        if direction == "Compression":

            color = COMPRESSION_COLOR
            signed_direction = 1

        else:

            color = REBOUND_COLOR
            signed_direction = -1

        raw_force = np.asarray(
            pvp_array[valve_index],
            dtype=float
        )

        raw_velocity = np.asarray(
            velocity_array[valve_index],
            dtype=float
        )

        valid_mask = (
            np.isfinite(raw_force) &
            np.isfinite(raw_velocity)
        )

        valid_force = raw_force[valid_mask]
        valid_velocity = raw_velocity[valid_mask]

        if len(valid_force) == 0:
            return

        # Compression is plotted to the right of zero.
        # Rebound is plotted to the left of zero.

        if signed_direction == 1:

            plot_velocity = np.abs(valid_velocity)

        else:

            plot_velocity = -np.abs(valid_velocity)

        # ----------------------------------------------------
        # SCATTER POINTS
        # ----------------------------------------------------

        self.ax.scatter(
            plot_velocity,
            valid_force,
            color=color,
            s=85,
            zorder=5,
            edgecolors="white",
            linewidths=0.8,
            label=f"{direction} PVP"
        )

        # ----------------------------------------------------
        # CONNECT POINTS MODE
        # ----------------------------------------------------

        if self.display_mode.get() == "Connect Points":

            sort_indices = np.argsort(
                np.abs(valid_velocity)
            )

            sorted_velocity = plot_velocity[sort_indices]
            sorted_force = valid_force[sort_indices]

            # Start the line at the origin.

            line_velocity = np.concatenate(
                ([0.0], sorted_velocity)
            )

            line_force = np.concatenate(
                ([0.0], sorted_force)
            )

            self.ax.plot(
                line_velocity,
                line_force,
                color=color,
                linewidth=2.0,
                alpha=0.8,
                label=f"{direction} Connected"
            )

        # ----------------------------------------------------
        # REGRESSION MODE
        # ----------------------------------------------------

        else:

            # Fit:
            # F(v) = a*v^2 + b*v
            #
            # No intercept; the regression passes through zero.

            fit_velocity = np.abs(valid_velocity)

            if len(fit_velocity) < 2:
                return

            regression_matrix = np.column_stack((
                fit_velocity ** 2,
                fit_velocity
            ))

            coefficients, _, _, _ = np.linalg.lstsq(
                regression_matrix,
                valid_force,
                rcond=None
            )

            a, b = coefficients

            max_velocity = np.max(fit_velocity)

            regression_velocity = np.linspace(
                0,
                max_velocity,
                GRAPH_POINTS
            )

            regression_force = (
                a * regression_velocity ** 2 +
                b * regression_velocity
            )

            if signed_direction == -1:

                regression_velocity = -regression_velocity

            self.ax.plot(
                regression_velocity,
                regression_force,
                color=color,
                linewidth=2.5,
                alpha=0.45,
                label=f"{direction} Regression"
            )

    # ========================================================
    # UPDATE GRAPH
    # ========================================================

    def update_graph(self):

        if self.compression_pvp is None:
            return

        self.ax.clear()

        self.ax.set_facecolor(GRAPH_BACKGROUND)

        self.ax.grid(
            True,
            color=GRID_COLOR,
            linewidth=0.8,
            alpha=0.8
        )

        self.ax.axhline(
            0,
            color="#555555",
            linewidth=1.0
        )

        self.ax.axvline(
            0,
            color="#555555",
            linewidth=1.0
        )

        self.ax.set_xlabel(
            "Velocity (in/s)",
            fontsize=11,
            color=TEXT_COLOR
        )

        self.ax.set_ylabel(
            "Force (lbs)",
            fontsize=11,
            color=TEXT_COLOR
        )

        self.ax.tick_params(
            colors=TEXT_COLOR
        )

        for spine in self.ax.spines.values():
            spine.set_color(GRID_COLOR)

        # ----------------------------------------------------
        # GET SELECTED VALVE SETTINGS
        # ----------------------------------------------------

        try:

            compression_ls = int(self.compression_ls.get())
            compression_hs = int(self.compression_hs.get())

            rebound_ls = int(self.rebound_ls.get())
            rebound_hs = int(self.rebound_hs.get())

        except ValueError:

            self.canvas.draw()
            return

        compression_index = self.get_valve_index(
            compression_ls,
            compression_hs
        )

        rebound_index = self.get_valve_index(
            rebound_ls,
            rebound_hs
        )

        # ----------------------------------------------------
        # PLOT COMPRESSION
        # ----------------------------------------------------

        self.plot_direction(
            self.compression_pvp,
            self.compression_velocity,
            compression_index,
            "Compression"
        )

        # ----------------------------------------------------
        # PLOT REBOUND
        # ----------------------------------------------------

        self.plot_direction(
            self.rebound_pvp,
            self.rebound_velocity,
            rebound_index,
            "Rebound"
        )

        # ----------------------------------------------------
        # X-AXIS LIMITS
        # ----------------------------------------------------

        selected_velocities = []

        for array, index in [
            (self.compression_velocity, compression_index),
            (self.rebound_velocity, rebound_index)
        ]:

            if index is not None:

                values = np.asarray(
                    array[index],
                    dtype=float
                )

                values = values[np.isfinite(values)]

                if len(values):

                    selected_velocities.extend(
                        np.abs(values).tolist()
                    )

        if selected_velocities:

            max_velocity = max(selected_velocities)

            if max_velocity == 0:
                max_velocity = 1

            x_padding = max_velocity * 0.10

            self.ax.set_xlim(
                -(max_velocity + x_padding),
                max_velocity + x_padding
            )

            self.ax.set_xticks([
                -10, -8, -6, -4, -2, -1,
                0,
                1, 2, 4, 6, 8, 10
            ])

        else:

            self.ax.set_xlim(-10, 10)

        # ----------------------------------------------------
        # FIXED Y-AXIS LIMITS
        # ----------------------------------------------------

        if self.fixed_y_limits is not None:

            self.ax.set_ylim(
                self.fixed_y_limits[0],
                self.fixed_y_limits[1]
            )

        # ----------------------------------------------------
        # LEGEND AND LAYOUT
        # ----------------------------------------------------

        self.ax.legend(
            loc="best",
            frameon=True,
            facecolor=GRAPH_BACKGROUND,
            edgecolor=GRID_COLOR
        )

        self.fig.tight_layout()

        self.canvas.draw()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ModelEvalViewer(root)

    root.mainloop()
