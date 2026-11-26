#MODEL_EVAL

#we will take the csv files frm the PVP test and form each valve setting into its equation

"""
Testing plan

for each valve setting we will do a certain number of speeds and form a PVP from them. Thats easy we just need to do a lot of valve combinations 8 * 16 = 128

instead of manually saving each csv we are going to have this code directly process the ctw test file and store the data into a loadable model file
the model file can be loaded into a viewer, or a quarter car sim.
"""


#ff