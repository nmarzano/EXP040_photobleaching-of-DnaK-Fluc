"""finds from colocalisation data, the % of client proteins which are colocalised with a sHsp. Plots over time. This script needs to have both NON-COLOC and COLOC molecules run through py4bleaching to be accurate. If not, it will give out 100% colocalisation as the non-colocalised molecules will be excluded.


"""

import pandas as pd
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def collate(data_files):
    """this function acts to gather the cleaned trajectories that came from py4bleaching, and to split up the molecule name into metadata that is easier to filter for later.

    Args:
        data_files (list): list of files called 'cleaned_data', from two colour experiments, one for each protein (client or hsp)
    """
    molecules = []
    for filepath in data_files:
        filepath = filepath.replace('//', '/')
        data = pd.read_csv(filepath)
        data.drop([col for col in data.columns.tolist()
                   if ' ' in col], axis=1, inplace=True)

        data[['unique_num', 'timepoint', 'colocalisation', 'protein', 'num']
             ] = data['molecule_number'].str.split('_', expand=True)

        molecules.append(data)

    molecules = pd.concat(molecules)
    return molecules

def calculate_sHsp_coloc(timepoints, shsp, zero, fifteen):
    """for each timepoint find the total number of HSPS (this script is not client molecules) that are colocalised and report as a %. append this to a list for each timepoint

    Args:
        timepoints (list): timepoints
        shsp (str): shsp of interes
        zero (list): these are all lists that can be appended to
        fifteen (_type_): _description_
        thirty (_type_): _description_
        sixty (_type_): _description_
        three_hour (_type_): _description_
        four_hour (_type_): _description_
        seven_hour (_type_): _description_

    Returns:
        list: a bunch of lists with coloc data in them for each tp
    """
    #
    #find % colocalisation for shsps over time
    for timepoint in timepoints:
        timepoint
        protein = 'shsp'
        timepoint_shsp = shsp[shsp["timepoint"] == timepoint]
        total_shsp_timepoint = len(timepoint_shsp)
        coloc_timepoint_shsp = len(
            timepoint_shsp[timepoint_shsp["colocalisation"] == "Coloc"])
        if total_shsp_timepoint > 0:
            percent_colocal_shsp_timepoint = coloc_timepoint_shsp/total_shsp_timepoint*100
        else:
            percent_colocal_shsp_timepoint = 0
        listo = [timepoint, protein, total_shsp_timepoint,
                 coloc_timepoint_shsp, percent_colocal_shsp_timepoint]
        if 'zero' in timepoint:
            zero.append(listo)
        elif '15min' in timepoint:
            fifteen.append(listo)
        elif '30min' in timepoint:
            thirty.append(listo)
        elif '60min' in timepoint:
            sixty.append(listo)
        elif '180min' in timepoint:
            three_hour.append(listo)
        elif '240min' in timepoint:
            four_hour.append(listo)
        elif '420min' in timepoint:
            seven_hour.append(listo)
    return zero, fifteen

def calculate_client_coloc(timepoints, client, zero, fifteen):
    """for each timepoint find the total number of CLIENTS  that are colocalised and report as a %. append this to a list for each timepoint

    Args:
        timepoints (list): timepoints
        shsp (str): shsp of interes
        zero (list): these are all lists that can be appended to
        fifteen (_type_): _description_
        thirty (_type_): _description_
        sixty (_type_): _description_
        three_hour (_type_): _description_
        four_hour (_type_): _description_
        seven_hour (_type_): _description_

    Returns:
        list: a bunch of lists with coloc data in them for each tp
    """
    #find % colocalisation for client over time
    for timepoint in timepoints:
        timepoint
        protein = 'client'
        timepoint_client = client[client["timepoint"] == timepoint]
        total_client_timepoint = len(timepoint_client)
        coloc_timepoint_client = len(
            timepoint_client[timepoint_client["colocalisation"] == "Coloc"])
        percent_colocal_client_timepoint = coloc_timepoint_client/total_client_timepoint*100
        listo = [timepoint, protein, total_client_timepoint,
                 coloc_timepoint_client, percent_colocal_client_timepoint]
        if 'zero' in timepoint:
            zero.append(listo)
        elif '15min' in timepoint:
            fifteen.append(listo)
        elif '30min' in timepoint:
            thirty.append(listo)
        elif '60min' in timepoint:
            sixty.append(listo)
        elif '240min' in timepoint:
            four_hour.append(listo)
        elif '420min' in timepoint:
            seven_hour.append(listo)
    return zero, fifteen

def scatter_plot_client(for_plotting, output_folder):
    """plot CLIENT colocalisation at each timepoint as a lineplot

    Args:
        for_plotting (df): df with the colocalisation
        output_folder (str): where to save
    """
    #filter for only the client colocalisation
    client_only = for_plotting[for_plotting['protein'] == 'client']
    #plot as a scatterplot
    ax = plt.scatter(x=client_only['timepoint'],
                     y=client_only['value'],
                     c='darkviolet')
    ax = plt.plot(client_only['timepoint'], client_only['value'], c='plum')
    ax = plt.gca()
    ax.set_ylim([0, 100])
    plt.ylabel('Percent colocalisation (%)')
    plt.title('Percentage of client colocalised with sHsp')
    plt.xlabel('Time (h)')
    ax = ax.get_figure()
    ax.savefig(f'{output_folder}scatter_percent_colocal')

def import_colocal_non_colocal_data(treatment_list, data_directory):
    data_col = {}
    for i, treatment in enumerate(treatment_list):
        data_col[f'{treatment}_client_coloc'] = f'{data_directory}/client/{treatment}/coloc/client_coloc_traj.csv'
        data_col[f'{treatment}_client_non-coloc'] = f'{data_directory}/client/{treatment}/non-coloc/client_non-coloc_traj.csv'
        data_col[f'{treatment}_hsp_coloc'] = f'{data_directory}/shsp/{treatment}/coloc/hsp_coloc_traj.csv'
        data_col[f'{treatment}_hsp_non-coloc'] = f'{data_directory}/shsp/{treatment}/non-coloc/hsp_non-coloc_traj.csv'

    data = []
    for key, directory in data_col.items():
        df = pd.read_csv(directory)
        df.drop('Unnamed: 0', axis=1, inplace=True)
        df['treatment'] = key.split('_')[0]
        df['protein'] = key.split('_')[1]
        df['coloc_type'] = key.split('_')[-1]
        long_df = pd.melt(df, id_vars=['treatment', 'protein', 'coloc_type'], 
                  var_name='molecule', value_name='intensity')
        data.append(long_df)
    data_df = pd.concat(data)
    data_df.groupby(['treatment', 'protein', 'coloc_type'])['molecule'].nunique()
    return data_df

def calculate_colocalisation_per_movie(data_df, directory):
    summary_df = []
    for molecule, df in data_df.groupby(['treatment', 'protein', 'coloc_type', 'molecule']):
        df['movie'] = str(molecule).split('_')[-2]
        summary_df.append(df)
    data_movie = pd.concat(summary_df)


    compiled_data = []
    for (treatment, protein, movie), df in data_movie.groupby(['treatment', 'protein', 'movie']):
        coloc = df[df['coloc_type']=='coloc']['molecule'].nunique()
        noncoloc = df[df['coloc_type']=='non-coloc']['molecule'].nunique()
        total = coloc + noncoloc
        df['movie_coloc'] = (coloc/total)*100
        df['total_coloc'] = coloc
        dfs = df.iloc[-1:]
        compiled_data.append(dfs)
    compiled_df = pd.concat(compiled_data)
    compiled_df.to_csv(f'{directory}/colocalisation_data.csv')
    return compiled_df

def barplot_colocalisation(plot_export, compiled_df):
    fig, ax = plt.subplots()
    sns.set_style('ticks')
    sns.barplot(data=compiled_df, x='treatment', y='movie_coloc', hue ='protein', 
                palette='viridis', edgecolor='black', errwidth=1.5, capsize=.1)
    plt.ylim(0, 100)
    plt.legend(title='')
    plt.xticks(rotation=45)
    plt.xlabel('')
    plt.savefig(f'{plot_export}/colocalisation.svg', dpi=600)
    plt.show()

def convert_movie_to_time(data, time_per_movie):
    movie_list = list(data['movie'].unique())
    mappy = {}
    for i, item in enumerate(movie_list):
        mappy[item] = i * time_per_movie
    data['time'] = data['movie'].map(mappy)
    return data

def plot_technical_replicates(data):
    fig, ax = plt.subplots()
    sns.lineplot(data=corrected_df, x='treatment', y='movie_coloc', hue='protein')
    sns.scatterplot(data=corrected_df, x='treatment', y='movie_coloc', hue='protein')
    plt.ylim(0, 50)
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1, 1))
    plt.xlabel('')
    plt.ylabel('Colocalisation (%)')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":    

    data_directory = 'python_results/all-treatment-comparison_matchtraj'
    treatment_list = ['NoXlink', 'NoXlink-NEF','Xlink-2min', 'Xlink-2min-NEF', 'Xlink-5min', 'Xlink-5min-NEF']

    plot_export = f'{data_directory}/plots'
    if not os.path.exists(plot_export):
        os.makedirs(plot_export)


    data_df = import_colocal_non_colocal_data(treatment_list, data_directory)
    compiled_df = calculate_colocalisation_per_movie(data_df, data_directory)
    barplot_colocalisation(plot_export, compiled_df)
    corrected_df = convert_movie_to_time(compiled_df, time_per_movie=4)
    plot_technical_replicates(corrected_df)

