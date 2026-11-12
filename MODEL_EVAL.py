#MODEL_EVAL
#This will be the script that takes the DATA_PROC files and scrum a dub dubs them to
#make them nice and pretty and sort them into nice equations

#remember comp and freb are seperately calculated


"""
import all CSV files

for each CSV:

    determine:
        shock ID
        LSC
        HSC
        LSR
        HSR
        temperature

    read:
        time
        displacement
        velocity
        force

    clean data

    remove bad/transient portions

    separate:
        compression
        rebound

    process the force/velocity data

    add processed data to master database


save master database
save lookup table
"""

