DHX2 Damper Model
Tyler Currier
September 2026

UNC Charlotte - 49ers Racing - Formula SAE IC
Vehicle Dynamics

*This model works with both Fox DHX2 and Ohlins TTX, but the name is going to stay the way it is, because I dont feel like changing it.*

==========

This repo has two main functions; Baseline and Model

Baseline:
  /DATA_BASELINE - This folder holds the dyno data related to the baseline tests. Subfolders have each csv for a given test labelled for the date. Individual .npz files hold the extracted data.

  BASELINE.py - This program uses the .csv files in the DATA_BASELINE folder to create a data array in a .npz format.

  BASELINE VIEWER.py - This program reads an individual test .npz file and loads a viewer to analyze the results.


Model:
  /DATA_DUMP - This folder holds the raw .csv data from the model tests.

  /DATA_MODEL - This folder holds the processed .csv files and the .npz files to be used in the model.

  MODEL_EVAL.py - This program takes the .csv files and creates a .npz array.

  MODEL_VIEWER.py - This program loads a .npz model into a viewer to analyze the results/
