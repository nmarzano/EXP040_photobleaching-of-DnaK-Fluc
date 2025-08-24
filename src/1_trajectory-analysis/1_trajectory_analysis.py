"""runs py4bleaching on trajectories that have been matched
"""
from src.py4bleaching import analysis
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#input is the path to the imagejresults folder containing trajectories files. output_folder is python_results and whatever treatment you want it to be nested within
input_folder = 'python_results/all-treatment-comparison_matchtraj/shsp/'
output_folder = 'python_results/all-treatment-comparison_matchtraj/shsp/traj_analysis/'

model_name = 'Model_2'


trace_data = analysis.pipeline(input_folder, output_folder, probability_threshold=0.3, model_name=model_name, x_norm=False, matched=True)

# ------------------------ scripts to look at photobleaching rates ----------------------------
trace_data = pd.read_csv(f'{output_folder}predict_labels/predicted_labels.csv')


trace_data[['unique_num', 'treatment', 'protein', 'movie']] = trace_data['molecule_number'].str.rsplit('_', expand=True)[[0, 1, 3, 4]]
trace_data.drop('Unnamed: 0', axis=1, inplace=True)
clean_melt = trace_data.melt(id_vars=['molecule_number', 'treatment', 'protein', 'unique_num', 'label', 'movie'], var_name='frame', value_name='intensity')
clean_melt['frame'] = clean_melt['frame'].astype(int)
clean_melt['movie'].value_counts()


sns.lineplot(data=clean_melt, x='frame', y='intensity', hue='treatment')
plt.show()

# subset data to look at the first movie for treatments containing 'NoXlink'
subset_df = clean_melt[clean_melt['treatment'].str.contains('NoXlink')]
subset_movie0 = subset_df[subset_df['movie']=='movie0']

sns.lineplot(data=subset_movie0, x='frame', y='intensity', hue='treatment')
plt.show()

