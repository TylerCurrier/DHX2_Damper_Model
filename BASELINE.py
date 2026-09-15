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
# 49ers Racing IC - Vehicle Dynamics

import numpy as np
import pandas as pd
import matplotlib.pyploy as ply
from tkinter ipmort Tk, filedialog
from datetime import datetime
import os








"""

psuedo

locate csv folder DHX2_Damper_Model/DATA_BASELINE/___

Take each CSV and create a regression for the given data

first do all the 2ips at close setting and sweep to open
then go to the other speeds

each file will have y = ax^2+bx+c each file will have a,b,c stored in a variable

Then we can do the math to evaluate the given metrics

Then each row corresponds to a file:

             a        b        c
file 1    [a1]     [b1]     [c1]
file 2    [a2]     [b2]     [c2]
file 3    [a3]     [b3]     [c3]
...
file 120  [a120]   [b120]   [c120]

When you perform the regression for file i:

coefficients[i] = [a, b, c]

Then later:

a = coefficients[i, 0]
b = coefficients[i, 1]
c = coefficients[i, 2]

And you can evaluate the equation directly:

y = coefficients[i, 0] * x**2 + coefficients[i, 1] * x + coefficients[i, 2]

"""
