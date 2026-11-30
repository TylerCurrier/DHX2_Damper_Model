DHX2 Damper Model
Tyler Currier
September 2026

UNC Charlotte - 49ers Racing - Formula SAE IC
Vehicle Dynamics

*This model works with both Fox DHX2 and Ohlins TTX, but the name is going to stay the way it is, because I dont feel like changing it.*

==========

This is the code for baselining and creating a model from the new Fox DHX2 dampers



BASELINE.py and the DATA_BASELINE folder are used for the baselining portion of this repo
CSV files from the dyno are imported into the DATA_BASELINE folder,
and then BASELINE.py only needs to be run once to generate A report


DATA_DUMP is where all the dyno files for creating a model will go
DATA_PROC.py is run to convert those files and store them in the DATA_PROC folder
MODEL_EVAL.py takes the new csv files from DATA_PROC and creates usable equations
MODEL_EQUATIONS folder stores the .JSON files that hold the created equations
MODEL_VIEWER.py loads the equations into a display tool
