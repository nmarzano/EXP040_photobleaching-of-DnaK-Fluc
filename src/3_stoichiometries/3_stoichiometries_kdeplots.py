"""Finds the matched molecule sizes, and plots them in a kdeplot

"""
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import seaborn as sns
from loguru import logger

def concat(molecule_count_list):
    """concatinate molecule counts dataframes

    Args:
        molecule_count_list (list): list of files of molecule counts

    Returns:
        df: collated molecule counts
    """
    alls=[]
    for x in molecule_count_list:
        df=pd.read_csv(f'{x}')
        alls.append(df)

    alls=pd.concat(alls)
    return alls

def plot_kde(counts_collated, output_folder, pair, xlimo, ylimo, ncols, cmap):
    """plots the subunit counts (matched) as a kde (heatmap)

    Args:
        counts_collated (df): collated molecule counts dataframe
        output_folder (str): where to save to
        pair (str): which sHsp + client pair you're plotting
        xlimo (int): x limit for your graph
        ylimo (int): y limit
        ncols (int): how many timepoints you ahve (these are plotted as separate heatmaps)
        cmap (str): colour to plot 
    """
    fig, axes = plt.subplots(ncols=ncols, sharey=True, figsize=(18, 6))
    for x, (timepoint, df) in enumerate(counts_collated.groupby('treatment')):
        sns.kdeplot(ax=axes[x], x=df["client"],
                    y=df["hsp"], shade=True, cmap=cmap)
        axes[x].set_xlabel("", fontsize=2)
        axes[x].set_ylabel("sHsp", fontsize=24)
        stepsize = 10
        end = xlimo+10
        axes[x].xaxis.set_ticks(np.arange(0, end, stepsize))
        axes[x].set(xlim=(0, xlimo), ylim=(0, ylimo))

        axes[x].set_title(f'{timepoint} (min)', fontsize=20)
        axes[x].tick_params(axis='both', labelsize=20)

    fig.suptitle(
        f'Stoichiometries of {pair} in complex over time', y=1, fontsize=26)
    fig.supxlabel('Client', fontsize=24)
    fig.tight_layout()
    # plt.xlabel('xlabel', fontsize=18)

    plt.savefig(f'{output_folder}kde_plots_timepoints_{pair}.png')

    plt.show()

def truncate_colormap(cmap, minval=0.1, maxval=0.7, n=50):
    """truncates the colourmap so that the bins that are less populated are not white (shortens the range of the colourmap)

    Args:
        cmap (str): colourmap name
        minval (float, optional): bottom cutoff parameter. Defaults to 0.1.
        maxval (float, optional): top cutoff parameter. Defaults to 0.7.
        n (int, optional): bins. Defaults to 50.

    Returns:
        _type_: new, truncated colormap
    """
    new_cmap = colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
        cmap(np.linspace(minval, maxval, n)))
    return new_cmap

if __name__ == "__main__":    
    input_folder = 'python_results/all-treatment-comparison_matchtraj/'
    output_folder = 'python_results/all-treatment-comparison_matchtraj/3_stoichiometries/'

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    
    
    median_step_to_correct = 'last_step_mol_count'

    #find all molecule_counts files in your input folder (this should be where the py4bleaching output was)
    molecule_count_list = [[f'{root}/{filename}' for filename in files if 'molecule_counts.csv' in filename] for root, dirs, files in os.walk(f'{input_folder}')]

    molecule_count_list = [item for sublist in molecule_count_list for item in sublist]
    molecule_counts = concat(molecule_count_list)


    molecule_counts.groupby(['treatment', 'colocalisation', 'protein'])['Unique_ID'].count()

    molecule_counts.groupby(['protein', 'treatment'])['Unique_ID'].nunique()
    molecule_counts.to_csv(f'{output_folder}combined_mol_counts.csv')

    molecule_counts = molecule_counts[molecule_counts['colocalisation']=='Coloc']

    molecule_pivot = pd.pivot(molecule_counts,index=['treatment', 'Unique_ID'], columns='protein', values=f'{median_step_to_correct}').reset_index()
    molecule_pivot['client'] = molecule_pivot['client'].astype(float)
    molecule_pivot['hsp'] = molecule_pivot['hsp'].astype(float)

    molecule_pivot.dropna(inplace=True)
    molecule_pivot.to_csv(f'{output_folder}molecule_counts_plots_collated.csv')

    #-------------------
    #PLOTTING
    #E.G fluc and hsp27, but wahtever you want this to be saved as
    # plot_kde(counts_collated=molecule_pivot, output_folder=output_folder, pair='FLUC and hsp27', xlimo=5, ylimo=30, ncols=2, cmap='BuPu')


    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True)
    for i, dfs in enumerate(list(molecule_pivot['treatment'].unique())):
        filt_data = molecule_pivot[molecule_pivot['treatment']==dfs]
        axes[i].axhline(y=0)
        sns.scatterplot(data=filt_data, 
                    x=filt_data['client'], 
                    y=filt_data['hsp'], 
                    ax=axes[i], 
                    legend=[f'{dfs}'])
    plt.xlim(0, 10)
    # plt.legend()
    plt.show()

    molecule_pivot.groupby(['treatment'])['client'].median()
    molecule_pivot.groupby(['treatment'])['hsp'].median()

    fig, axs = plt.subplots(2, 2, sharey=True, sharex=True, gridspec_kw={'width_ratios': [7, 1], 'height_ratios':[1, 7]})
    (ax1, ax2), (ax3, ax4) = axs
    for treatment, df in molecule_pivot.groupby('treatment'):
        filt_data = molecule_pivot[molecule_pivot['treatment']==treatment]
        sns.scatterplot(data=filt_data, 
            x=filt_data['client'], 
            y=filt_data['hsp'], 
            ax=ax3,
            )
        sns.histplot(data=filt_data,
                     y=filt_data['hsp'], 
                     kde=True, 
                     ax=ax4, 
                     binwidth=2, 
                     stat='density')
        sns.histplot(data=filt_data,
                x=filt_data['client'], 
                kde=True, 
                ax=ax1, 
                binwidth=2, 
                stat='density')
        ax2.axis('off')
        ax4.set_xlim(0, 0.01)
        ax3.set_xlim(0, 10)
        plt.tight_layout()
        plt.show()




    # Create the figure and subplots
    fig, axs = plt.subplots(2, 2, gridspec_kw={'width_ratios': [7, 1], 'height_ratios':[1, 7]})
    # Unpack the axes
    (ax1, ax2), (ax3, ax4) = axs

    # Manually set the sharing of axes
    ax1.get_shared_x_axes().join(ax1, ax3)  # Share x-axis between ax1 and ax3
    ax3.get_shared_y_axes().join(ax3, ax4)  # Share y-axis between ax3 and ax4

    # Loop through treatments and plot the data
    for treatment, df in molecule_pivot.groupby('treatment'):
        filt_data = molecule_pivot[molecule_pivot['treatment']==treatment]
        
        sns.scatterplot(data=filt_data, 
                        x='client', 
                        y='hsp', 
                        ax=ax3)
        
        sns.histplot(data=filt_data,
                    y='hsp', 
                    kde=True, 
                    ax=ax4, 
                    binwidth=2, 
                    stat='density')
        
        sns.histplot(data=filt_data,
                    x='client', 
                    kde=True, 
                    ax=ax1, 
                    binwidth=1, 
                    stat='density')

        # Hide the top right subplot (ax2)
        ax2.axis('off')
        ax1.tick_params(axis='x', which='both', bottom=True, top=False, labelbottom='')
        ax1.set_xlabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
        # ax4.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax4.tick_params(axis='y', which='both', left=True, right=False, labelleft=False)
        ax4.set_ylabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)

        # Set axis limits
        # ax4.set_xlim(0, 0.01)
        ax3.set_xlim(0, 10)

        # Adjust layout
        plt.tight_layout()

        # Show the plots
        plt.show()
    plt.show()







    fig, axs = plt.subplots(2, 2, gridspec_kw={'width_ratios': [7, 1], 'height_ratios':[1, 7]})
    # Unpack the axes
    (ax1, ax2), (ax3, ax4) = axs

    # Manually set the sharing of axes
    ax1.get_shared_x_axes().join(ax1, ax3)  # Share x-axis between ax1 and ax3
    ax3.get_shared_y_axes().join(ax3, ax4)  # Share y-axis between ax3 and ax4

    # Loop through treatments and plot the data
    
    sns.scatterplot(data=molecule_pivot, 
                    x='client', 
                    y='hsp', 
                    ax=ax3, 
                    hue='treatment', 
                    alpha=0.5)
    
    sns.histplot(data=molecule_pivot,
                y='hsp', 
                kde=True, 
                ax=ax4, 
                binwidth=2, 
                stat='density', 
                hue='treatment',
                common_norm=False, 
                legend=False)
    
    sns.histplot(data=molecule_pivot,
                x='client', 
                kde=True, 
                ax=ax1, 
                binwidth=1, 
                stat='density', 
                hue='treatment',
                common_norm=False, 
                legend=False, 
                binrange=(0, 20))
    
    sns.kdeplot(data=molecule_pivot, 
                x='client', 
                y='hsp', 
                ax=ax3, 
                hue='treatment', 
                alpha=0.5)

    # Hide the top right subplot (ax2)
    ax2.axis('off')
    ax1.tick_params(axis='x', which='both', bottom=True, top=False, labelbottom='')
    ax1.set_xlabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    # ax4.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax4.tick_params(axis='y', which='both', left=True, right=False, labelleft=False)
    ax4.set_ylabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    ax3.legend(title='')
    # Set axis limits
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)


    # Adjust layout
    plt.tight_layout()

    # Show the plots
    plt.show()



    cleaned_data_client = pd.read_csv('python_results/Non-xlink-comparison_matchtraj/client/traj_analysis/clean_data/cleaned_data.csv')
    cleaned_data_shsp = pd.read_csv('python_results/Non-xlink-comparison_matchtraj/shsp/traj_analysis/clean_data/cleaned_data.csv')
    
    cook = []
    for molecule, df in cleaned_data_shsp.groupby('molecule_number'):
        df['unique_id'] = int(list(df['molecule_number'].str.split('_'))[0][0])
        cook.append(df)
    label_df = pd.concat(cook)
    cooked_hsp = label_df.loc[label_df['unique_id'].isin(molecule_pivot['Unique_ID'])]

    cook = []
    for molecule, df in cleaned_data_client.groupby('molecule_number'):
        df['unique_id'] = int(list(df['molecule_number'].str.split('_'))[0][0])
        cook.append(df)
    label_df = pd.concat(cook)
    cooked_client = label_df.loc[label_df['unique_id'].isin(molecule_pivot['Unique_ID'])]

    merged_df = pd.concat([cooked_hsp, cooked_client])
    merged_df.drop('Unnamed: 0', axis=1, inplace=True)

    merged_df_lf = merged_df.melt(id_vars=['unique_id', 'molecule_number'], var_name='timepoint')

    for complex_id, df in merged_df_lf.groupby('unique_id'):
        hsp_df = df.loc[df['molecule_number'].str.contains('hsp')]
        client_df = df.loc[df['molecule_number'].str.contains('client')]
        if complex_id%1 == 0:
            # Create a figure and axis
            fig, (ax, ax1) = plt.subplots(2, 1, sharex=True)
            ax.axhline(y=0, linestyle='--', color='grey')
            ax1.axhline(y=0, linestyle='--', color='grey')

            sns.lineplot(data=hsp_df, x='timepoint', y='value', ax=ax, color='black')
            sns.lineplot(data=client_df, x='timepoint', y='value', ax=ax1, color='grey')
            plt.xticks(np.arange(0, 900, step=100))
            plt.tight_layout()
            ax.legend(list(round(molecule_pivot[molecule_pivot['Unique_ID']==complex_id]['hsp'], 1)))
            ax1.legend(list(round(molecule_pivot[molecule_pivot['Unique_ID']==complex_id]['client'], 1)))

            plt.show()

