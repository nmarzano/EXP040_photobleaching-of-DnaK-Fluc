import os, re
import pandas as pd
import numpy as np
from loguru import logger
import glob
import shutil

#change these for experiment
input_folder = 'Z:/Chaperone_subgroup/NickM/Chaperones/TIRF_Bailey/240910_GA-Xlink-comparison/all_treatments/'
output_folder = 'imagejresults/all-treatment-comparison/'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
#can change based on proteins in experiment

coloc_name = 'coloc_traj'
non_coloc_name = 'non-coloc_traj'

hsp_colocalised = f'a8_{coloc_name}'
hsp_noncolocal = f'a8_{non_coloc_name}'
client_colocalised = f'FLUC_{coloc_name}'
client_noncolocal = f'FLUC_{non_coloc_name}'
# hsp_control = 'aB-c_control_traj'
# client_control = 'FLUC_control_traj'

#change these for the experiment you're using
# notes on how to structure the file hierarchy
# (0) There MUST be no underscore in the treatment name (e.g., NoXlink-5min, not NoXlink_5min) as this will not be imported correctly
# (1) The last folder referenced in the KEY should either be Client or Hsp.
# (2) The first subfolder created in the string VALUE should be the different TREATMENTS or TIMEPOINTS to be compared.
# (3) The next folder should be the PROTEIN being analysed (i.e., protein in channel).
# (4) The last folder should be the colocalised or non-colocalised data
# anything else will break the 0_match_trajectories script since it relies on this positional information
# to grab the correct folders and name the molecules appropiately

folders = {

        # NoXlink
        'NoXlink/Coloc/Client/': ('NoXlink/a8/coloc/', hsp_colocalised),
        'NoXlink/non-coloc/Client/': ('NoXlink/a8/non-coloc/', hsp_noncolocal),
        'NoXlink/Coloc/Hsp/': ('NoXlink/FLUC/coloc/', client_colocalised),
        'NoXlink/non-coloc/Hsp/': ('NoXlink/FLUC/non-coloc/', client_noncolocal),

        # NoXlink_NEF
        'NoXlink-NEF/Coloc/Client/': ('NoXlink-NEF/a8/coloc/', hsp_colocalised),
        'NoXlink-NEF/non-coloc/Client/': ('NoXlink-NEF/a8/non-coloc/', hsp_noncolocal),
        'NoXlink-NEF/Coloc/Hsp/': ('NoXlink-NEF/FLUC/coloc/', client_colocalised),
        'NoXlink-NEF/non-coloc/Hsp/': ('NoXlink-NEF/FLUC/non-coloc/', client_noncolocal),

        # # XLINK-2min
        'Xlink-2min/Coloc/Client/': ('Xlink-2min/a8/coloc/', hsp_colocalised),
        'Xlink-2min/non-coloc/Client/': ('Xlink-2min/a8/non-coloc/', hsp_noncolocal),
        'Xlink-2min/Coloc/Hsp/': ('Xlink-2min/FLUC/coloc/', client_colocalised),
        'Xlink-2min/non-coloc/Hsp/': ('Xlink-2min/FLUC/non-coloc/', client_noncolocal),

        # # XLINK-2min-NEF
        'Xlink-2min-NEF/Coloc/Client/': ('Xlink-2min-NEF/a8/coloc/', hsp_colocalised),
        'Xlink-2min-NEF/non-coloc/Client/': ('Xlink-2min-NEF/a8/non-coloc/', hsp_noncolocal),
        'Xlink-2min-NEF/Coloc/Hsp/': ('Xlink-2min-NEF/FLUC/coloc/', client_colocalised),
        'Xlink-2min-NEF/non-coloc/Hsp/': ('Xlink-2min-NEF/FLUC/non-coloc/', client_noncolocal),
        # # XLINK-5min
        'Xlink-5min/Coloc/Client/': ('Xlink-5min/a8/coloc/', hsp_colocalised),
        'Xlink-5min/non-coloc/Client/': ('Xlink-5min/a8/non-coloc/', hsp_noncolocal),
        'Xlink-5min/Coloc/Hsp/': ('Xlink-5min/FLUC/coloc/', client_colocalised),
        'Xlink-5min/non-coloc/Hsp/': ('Xlink-5min/FLUC/non-coloc/', client_noncolocal),

        # # XLINK-5min-NEF
        'Xlink-5min-NEF/Coloc/Client/': ('Xlink-5min-NEF/a8/coloc/', hsp_colocalised),
        'Xlink-5min-NEF/non-coloc/Client/': ('Xlink-5min-NEF/a8/non-coloc/', hsp_noncolocal),
        'Xlink-5min-NEF/Coloc/Hsp/': ('Xlink-5min-NEF/FLUC/coloc/', client_colocalised),
        'Xlink-5min-NEF/non-coloc/Hsp/': ('Xlink-5min-NEF/FLUC/non-coloc/', client_noncolocal),

        }
for old_folder, (new_folder, filetype) in folders.items():
        old_files = [filename for filename in os.listdir(f'{input_folder}{old_folder}') if '.csv' in filename]
        if not os.path.exists(f'{output_folder}{new_folder}'):
            os.makedirs(f'{output_folder}{new_folder}')
        for x, filename in enumerate(old_files):
            shutil.copyfile(f'{input_folder}{old_folder}{filename}', f'{output_folder}{new_folder}{filetype}{x}.csv')














