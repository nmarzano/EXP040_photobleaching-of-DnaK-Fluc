import os
import re
from random import sample
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sdt import changepoint
from tensorflow import keras
from src.py4bleaching.utilities.collect_model import download_model
import quickpbsa as pbsa
import pandas as pd
import matplotlib.pyplot as plt
import os
import pandas as pd
import glob
#step01 cleanup trajectories 
def clean_trajectories(input_folder, output_folder, matched, coloc_only=True):
    """reads in trajectories from imagej output, and keeps the metadata stored in a 'molecule name' which is unique so that multiple files with many molecules can be combined.

    Args:
        input_folder (str): input path
        output_folder (str): output path
        matched (Bool): have you matched the trajectories before running py4bleaching? need to say True if yes, False if no, this determines how the molecule name is managed.
    """

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    #want to find the folders in the dummy data 
    folder_list = [folder for folder in os.listdir(input_folder)]

    #now loop through those folders  and pull out the CSV files in each folder and put them in a dataframe with the extra columns (so need to figure out what to call location name and stuff)
    all_trajectory_data = []
    for folder in folder_list:
        #this line needs some sort of string formatting to fetch all the .csv files !!! only is taking the exact name of the folder and I can't figure it out. want to SPLIT on /*csv in all of my dummy data
        folder
        if coloc_only==True:
            trajectories_files_list = [[f'{root}/{filename}' for filename in files if '_coloc_traj.csv' in filename] for root, dirs, files in os.walk(f'{input_folder}{folder}')]
        else:
            trajectories_files_list = [[f'{root}/{filename}' for filename in files if '.csv' in filename] for root, dirs, files in os.walk(f'{input_folder}{folder}')]

        #the below line is a confusing sentence that flattens the list from being multiple lists into one list
        trajectories_files_list = [item for sublist in trajectories_files_list for item in sublist]
        for filepath in trajectories_files_list:
            #changes the file path to replace weight back slashes that os.walk adds in, and makes hard to split on
            filepath = filepath.replace('//', '/')
            filepath = filepath.replace('\\', '/')
            file_details = re.split('/|////', filepath)
            exp_condition = file_details[-3].split('_')[-1]
            coloc_type = file_details[-2]
            protein_type = file_details[-1].split('_')[0]

            raw_trajectories = pd.read_csv(f"{filepath}")
            # see pd.concat documentation for more info
            raw_trajectories.drop([col for col in raw_trajectories.columns.tolist() if ' ' in col], axis=1, inplace = True)
            raw_trajectories = raw_trajectories.T.reset_index().rename(columns = {'index': 'molecule_number'})
            if len(raw_trajectories['molecule_number'].tolist()[0].split('_'))==5:
                coords_all=[]
                IDs=[]
                for row in raw_trajectories['molecule_number']:
                    split=row.split('_')
                    coords=split[-2]+'_'+split[-1]
                    contour_ID=split[-3]
                    IDs.append(contour_ID)
                    coords_all.append(coords)
                raw_trajectories['coords']=coords_all
                raw_trajectories['Contour_ID']=IDs
            if matched==True:
                uniqueID=[]
                movie_id = []
                for row in raw_trajectories['molecule_number']:
                    split=row.split('_')
                    ids=split[3]
                    movie_ids = split[-2]
                    uniqueID.append(ids)
                    movie_id.append(movie_ids)
                raw_trajectories['uniqueID']=uniqueID
                raw_trajectories['movie'] = movie_id # want to test
            raw_trajectories['treatment'] = exp_condition
            raw_trajectories['colocalisation'] = coloc_type
            raw_trajectories['protein'] = protein_type
            raw_trajectories['file_path'] = filepath
            # store DataFrame in list
            all_trajectory_data.append(raw_trajectories)
    smooshed_trajectories = pd.concat(all_trajectory_data)
    smooshed_trajectories['colocalisation'] = smooshed_trajectories['colocalisation'].str.capitalize()

    #now need to output this file as the original data before renaming the molecules
    smooshed_trajectories.to_csv(f'{output_folder}/{folder}_initial_compiled_data.csv')

    #now need to assign unique names to the molecules
    #smooshed_trajectories['metadata'] = smooshed_trajectories['treatment'] + '_' + smooshed_trajectories['colocalisation'] + '_' + smooshed_trajectories['protein'] + '_' + smooshed_trajectories['Contour_ID'] + '_' + smooshed_trajectories['coords'] 
    colx=['uniqueID','treatment', 'colocalisation', 'protein', 'coords', 'Contour_ID', 'movie']
    #
    smooshed_trajectories['metadata']=['_'.join(vals) for vals in smooshed_trajectories[[col for col in colx if col in smooshed_trajectories.columns]].values]
    #line below does exact same thing as above, but different way (in case u want to change later)
    #smooshed_trajectories ['metadata'] = [f'{treatment}_{coloc_type}_{protein_type}' for treatment, coloc_type, protein_type in smooshed_trajectories[['treatment', 'colocalisation', 'protein']].values]
    smooshed_trajectories['molecule_number'] = [f'{metadata}_{x}' for x, metadata in enumerate(smooshed_trajectories['metadata'])]
    timeseries_data = ['molecule_number'] + [col for col in smooshed_trajectories.columns.tolist() if type(col) == int]
    timeseries_data = smooshed_trajectories[timeseries_data].copy()
    #this line saves the UNIQUE MOLECULE NUMBERS with the RAW TRAJECTORIES (not normalised or anything)
    timeseries_data.to_csv(f'{output_folder}cleaned_data.csv')

    #now to normalise on the y axis so that we can feed normalised data to the model, which will always have a normalised Y axis
    normalised_trajectories = timeseries_data.copy().set_index('molecule_number')
    normalised_trajectories = (normalised_trajectories.T/normalised_trajectories.T.max()).T.reset_index()

    #split up into smaller chunks easier for streamlit stuff 
    normalised_trajectories.to_csv(f'{output_folder}normalised_clean_data.csv') 
#step02 predict labels section 
def prepare_data_for_training(X_train, y_train, X_test, y_test,):
    """changes the format of the data so that the machine learning model can train the shape of the data. This function should only be called during training (not here), or if you need to 'build new model' 

    Args:
        X_train (array): array of the x and y train and test data
        y_train (array): array of the x and y train and test data
        X_test (array): array of the x and y train and test data
        y_test (array): array of the x and y train and test data

    Returns:
        _type_: _description_
    """
    # transform the labels from integers to one hot vectors
    enc = preprocessing.OneHotEncoder(categories='auto')
    enc.fit(np.concatenate((y_train, y_test), axis=0).reshape(-1, 1))
    y_train = enc.transform(y_train.values.reshape(-1, 1)).toarray()
    y_test = enc.transform(y_test.values.reshape(-1, 1)).toarray()

    # save orignal y because later we will use binary
    y_true = np.argmax(y_test, axis=1)

    if len(X_train.shape) == 2:  # if univariate
        # add a dimension to make it multivariate with one dimension 
        X_train = X_train.values.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.values.reshape((X_test.shape[0], X_test.shape[1], 1))

    return X_train, y_train, X_test, y_test

def fit_classifier(X_train, y_train, X_test, y_test, classifier_name, output_directory):
    """like prepare data for training, this only required for building a new model in this context. this fits the desired classifier (we use resnet) to the data you have, using the test and train arrays

    Args:
        classifier_name (str): type of classifier you want to use (resnet is used in this context)
        output_directory (str): where to save
    """
    classifier = create_classifier(classifier_name, input_shape, nb_classes, output_directory)

    classifier.fit(X_train, y_train, X_test, y_test, y_true)

def create_classifier(classifier_name, input_shape, nb_classes, output_directory, verbose=False):
    """creates your classifier based on what you specify

    Args:
        classifier_name (str): whichever type you choose
        input_shape: (len(time_data.T), 1)
        nb_classes (int): _description_
        output_directory (str): _description_
        verbose (bool, optional): _description_. Defaults to False.


    """
    if classifier_name == 'fcn':
        from dl4tsc.classifiers import fcn
        return fcn.Classifier_FCN(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'mlp':
        from dl4tsc.classifiers import mlp
        return mlp.Classifier_MLP(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'resnet':
        from dl4tsc.classifiers import resnet
        return resnet.Classifier_RESNET(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'mcnn':
        from dl4tsc.classifiers import mcnn
        return mcnn.Classifier_MCNN(output_directory, verbose)
    if classifier_name == 'tlenet':
        from dl4tsc.classifiers import tlenet
        return tlenet.Classifier_TLENET(output_directory, verbose)
    if classifier_name == 'twiesn':
        from dl4tsc.classifiers import twiesn
        return twiesn.Classifier_TWIESN(output_directory, verbose)
    if classifier_name == 'encoder':
        from dl4tsc.classifiers import encoder
        return encoder.Classifier_ENCODER(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'mcdcnn':
        from dl4tsc.classifiers import mcdcnn
        return mcdcnn.Classifier_MCDCNN(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'cnn':  # Time-CNN
        from dl4tsc.classifiers import cnn
        return cnn.Classifier_CNN(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == 'inception':
        from dl4tsc.classifiers import inception
        return inception.Classifier_INCEPTION(output_directory, input_shape, nb_classes, verbose)

# to build new model without training, need to DEFINE the 'resnet' class neural network. did this by defining the class but created this classifier using the function 'create_classifier' which I used in my training script, but to do this also had to create shape of data and nb classes using 'long_trajectories' dataframe (because 'create_classifier' function imports the class 'resnet' and gives shape etc. based on a datafram  to get the shape)

def make_new_model(time_data, output_folder, robust_weights_path):
    """this function does the work when you choose to use a model which is made via weights transfer. This one makes the actual new model architecture based on the x and y axis of newly obtained data, then adds the weights of another learning model into this new architecture.

    Args:
        time_data (df): dataframe containing the fluorescence trajectories without molecule names (just timeseries data)
        output_folder (str): where to save
        robust_weights_path (str): path to the model whose weights you wish to transfer

    Returns:
        _type_: the time data dataframe, and the new model
    """
    #define the other inputs to be able to create the classifier
    nb_classes = 3
    input_shape = (len(time_data.T), 1)
    classifier_name = 'resnet'
    

    #create the model architecture ('resnet' neural network) that is not built based on training
    classifier = create_classifier(classifier_name, input_shape, nb_classes, output_directory=output_folder)

    #call the 'build_model' function within the class called 'resnet'
    model = classifier.build_model(input_shape= input_shape, nb_classes=nb_classes)
    #save this new architecture (no weights adjusted yet )
    model.save(output_folder + 'new_model_architecture.hdf5')

    #make sure the model we made using resnet architecture but trained using only short trajectoreis is loaded as such
    robust_weights_model = keras.models.load_model(robust_weights_path)

    #rename the model archietecture we just madewith resnet but did not train, as adjusted weights as we are about to adjust them using the weights from the short trajectory trained model
    adjusted_weights_model = model

    #set the weights of the new model to the weights we extract from the short only model
    adjusted_weights_model.set_weights(robust_weights_model.get_weights())

    #save this new model to the output folder to test. 
    adjusted_weights_model.save(output_folder + 'new_model_robust_weights.hdf5')
    model_name = 'new_model_robust_weights'
    return time_data, model_name

def prepare_data_to_predict(raw_data, time_data, output_folder, model_path, model_name, x_norm=False):
    """formats data so that the model is able to predict labels 

    Args:
        raw_data (df): unprocessed data
        time_data (df): data with ONLY fluorescence timeseries (no other info)
        output_folder (str): where to save
        model_path (str): where to find model
        model_name (str): name of model to fetch
        x_norm (bool, optional): how to treat the x-axis (options are 'build new model', 'noise_50', 'FillNAs' which should match to whichever model you want to use to predict labels). Defaults to False.

    """
    time_columns = [int(col) for col in time_data.columns.tolist() if col not in ['molecule_number', 'label']]
    # if max(time_columns) != 1000:
    # new_columns = [str(timepoint) for timepoint in range(max(time_columns)+1, 1000)]
    # time_data[new_columns] = np.nan
    #return time_data.values.reshape((time_data.shape[0], time_data.shape[1], 1))
    if x_norm == 'build_new_model':
        robust_weights_path = model_path
        output_folder = f'{output_folder}model_for_prediction/'
        time_data, model_name = make_new_model(time_data, output_folder, robust_weights_path)

    #noise_50 keyword results in all trajectories bcoming the same length of time columns, then filling any missing values with random noise generated from the last 50 values of the trajectory. Then it spits out time_data with these filled values

    elif x_norm == 'noise_50':
        if max(time_columns) != 1000:

            new_columns = [str(timepoint) for timepoint in range(max(time_columns)+1, 1000)]
            raw_data[new_columns] = np.nan
        #this chunk melts trajectories and turns it into 'data'. then data is grouped and the max value in thaat trajectory is found and turned into a new datafram called max_times. we then make a dictionary out of the molecule number (key) and the max time (value) and map this onto the original dataframe (data) to make a new column to say how long they are. 
        data=pd.melt(raw_data, id_vars=['molecule_number', 'label'], value_vars=[col for col in raw_data.columns.tolist() if col not in ['molecule_number', 'label']], var_name='time', value_name='intensity')
        #data=data.dropna(subset=['intensity'])
        #now to find the last 50 intensity values and average + SD of each molecule intensity. this results in the new DF being made with both SD and mean for every single molecule, which we can use to make a normal distribution to draw from when 
        filled_data=[]
        for group, df in data.groupby(['molecule_number', 'label']):
            missing_values = df[df['intensity'].isnull()]
            complete_values = df[~df['intensity'].isnull()]
            last_fifty_av = complete_values.tail(50).mean()['intensity']
            last_fifty_sd = complete_values.tail(50).std()['intensity']
            missing_values['intensity'] = np.random.normal(last_fifty_av, last_fifty_sd, len(missing_values['intensity']))
            df = pd.concat([complete_values, missing_values])
            filled_data.append(df)

        raw_data=pd.concat(filled_data)

        #now to unmelt the dataframe and save it to csv to be imported in my training script :) 
        raw_data = raw_data.set_index(['molecule_number', 'label', 'time'])['intensity'].unstack().reset_index()
        time_data = raw_data[[col for col in raw_data.columns.tolist() if col not in ['molecule_number', 'label']]]

        if len(time_data.shape) == 2:  # if univariate
            # add a dimension to make it multivariate with one dimension 
            time_data = time_data.values.reshape((time_data.shape[0], time_data.shape[1], 1))

        model_name = model_name
        #fillNAs takes the y normalised trajectories, and fills the empty spots with NAN'S which isn't going to be good but needed for validation. spits out time_data ready for prediction with NAns 

    elif x_norm == 'fillNAs': 
        if max(time_columns) != 1000:

            new_columns = [str(timepoint) for timepoint in range(max(time_columns)+1, 1000)]
            time_data[new_columns] = np.nan
         
        if len(time_data.shape) == 2:  # if univariate
            # add a dimension to make it multivariate with one dimension 
            time_data = time_data.values.reshape((time_data.shape[0], time_data.shape[1], 1))

        model_name=model_name
     

    #this one results in the data just staying as is! not adusting the x axis AT ALL. USe this version when you've created a new model with the short weights and new shape , or if you have the correct shape for an existing model already and don't need to change the x axis at all :) 

    if len(time_data.shape) == 2:  # if univariate
        # add a dimension to make it multivariate with one dimension 
        time_data = time_data.values.reshape((time_data.shape[0], time_data.shape[1], 1))

    model_name=model_name

    return time_data, model_name

def predict_labels(raw_data, time_data, output_folder, model_path, model_name, x_norm=False):
    """predicts the labels on the data using whichever specified model you want to use

    Args:
        raw_data (df): dataframe with all data
        time_data (df): dataframe with only fluorescence 
        output_folder (str): where to save
        model_path (str): path to model location
        model_name (str): name of the model you want to use
        x_norm (bool, optional): how to treat the x-axis (options are 'build new model', 'noise_50', 'FillNAs' which should match to whichever model you want to use to predict labels). Defaults to False.

    Returns:
        _type_: _description_
    """
    # evaluate best model on new dataset
    x_predict, model_name = prepare_data_to_predict(raw_data, time_data, output_folder, model_path, model_name, x_norm=x_norm)
    input_shape = x_predict.shape[1:]

    model_path = f'{output_folder}model_for_prediction/{model_name}.hdf5'
    #feeds data into the model
    model = keras.models.load_model(model_path)
    #gives probability that at that time point, there is a particular label
    y_pred = model.predict(x_predict)
    #decides if it is that label based on the max probability and then assigns to y_pred for adding to a new label column
    y_pred = np.argmax(y_pred, axis=1)

    # Add labels back to original dataframe
    time_data['label'] = y_pred

    return time_data

def find_changepoints(df, output_folder, molecule_names=False, intensity_column='fluorescence', probability_threshold=0.5, visualise=False):
    """this function has the purpose of using the 'Bayesian offline' changepoint module to find the changepoints in the trajectories of all the 'small molecules' in the trajectories that have been picked by the model and processed with labels. This module outputs the probability of a change point (a step in fluorescence) at every single point in the trajectory. we then use this data to determine what changepoints are real, and then find the step size. 

    Args:
        df (dataframe): this is the dataframe which contains all the trajectories with unique names from the 'clean data' script.
        output_folder ([type]): this is the folder where we put the graphs to check that the changpoint threshold is picking everything up that we want, and matches them to the molecule name. 
        molecule_names (list): list of unique names to test, default is all molecules when 'False' 
        intensity_column (str, optional): [the name of the column containing the fluorescence intensity values from the trajectory (not the changepoint lines)]. Defaults to 'fluorescence'.
        probability_threshold (float, optional): [the threshold for the probability of a changepoint occurring, anything above this value is officially a 'changepoint' and thus we get an output of changepoint indices instead of probabilities which they are previously]. Defaults to 0.2.
        visualise (bool, optional): [if TRUE it visualises the probability at every point on the left in a graph, with the probability threshold shown to see how many changepoints are above that. on the right it will plot the trajectory with the changpoint data plotted over the top to see how well it fits]. Defaults to False.

    Returns:
        [dataframe]: [dataframe with the changepoints and the trajectories for every molecule]
    """
    if not molecule_names:
        molecule_names=[col for col in df.columns if not col =='time']
    processed_dfs=[]
    for molecule in molecule_names:
        molecule
        molecule_df = df[['time', molecule]].rename(columns={molecule:'fluorescence'})
        molecule_df['time']= molecule_df['time'].astype(int)
        molecule_array = np.array(molecule_df[intensity_column])
        
        det = changepoint.BayesOffline("const", "gauss")
        molecule_df['changepoint_probs'] = det.find_changepoints(molecule_array)

        change_points = molecule_df[molecule_df['changepoint_probs'] >= probability_threshold].index.tolist()
        
         # Assign step labels according to changepoints above probability_threshold
        molecule_df = label_steps(molecule_df, probability_threshold=probability_threshold)

        # add a column to contain the molecule name for later grouping
        molecule_df['molecule_name'] = molecule

        if visualise == True:
            fig, axes = plt.subplots(1, 2, figsize=(20,5))
            sns.lineplot(data=molecule_df, x='time', y='changepoint_probs', ax=axes[0])
            axes[0].axhline(probability_threshold, color='green', linestyle='dotted')
            sns.lineplot(data=molecule_df, x='time', y=intensity_column, ax=axes[1])
            for changes in change_points:
                axes[1].axvline(changes, color='red', linestyle='--')
            plt.title(f'molecule {molecule}')
            plt.savefig(f'{output_folder}{molecule}_{probability_threshold}.png')
            plt.show()
        
        processed_dfs.append(molecule_df)

    return pd.concat(processed_dfs)

def label_steps(molecule_df, probability_threshold=0.5):
    """[goes through the dataframe containing the changepoint steps, and then makes a new column with labels at every point at each 'level' of the changepoint steps so that we can average all the fluorescence at each of these step levels]

    Args:
        molecule_df ([data frame]): [the dataframe with the changepoints and the fluorescence ]
        probability_threshold (float, optional): [decided according to plotting changepoint to decide the best value for picking up changepoints]. Defaults to 0.2.

    Returns:
        [dataframe]: [df containing the trajectories, the changepoints, and each point at each step labelled]
    """
    x = 0
    step_labels = []
    for prob in molecule_df['changepoint_probs']:
        if prob >= probability_threshold:
            x += 1
        step_labels.append(x)
    molecule_df['step_label'] = step_labels

    return molecule_df

def plot_fitted_example(processed_molecules, molecule_name, output_folder=False):
    """Plots line plot for processed molecule data, including fluorescence, changepoints and fitted steps.

    Args:
        processed_molecules (df): DataFrame containing fluorescence, step_label, changepoint_probs, step_fluorescence
        molecule_name (int): number of the molecule to preview
        output_folder (bool, optional): If str output_folder is passed, save plot to fitted_molecules folder withint output_folder. Defaults to False.
    """
    
    if not os.path.exists(f'{output_folder}fitted_molecules/'):
        os.makedirs(f'{output_folder}fitted_molecules/')

    molecule_df = processed_molecules[processed_molecules['molecule_name'] == molecule_name]
    
    fig, ax = plt.subplots()
    for changes in molecule_df[molecule_df['changepoint_probs'] >= probability_threshold]['time'].tolist():
        ax.axvline(changes, color='red', linestyle='--')
    sns.lineplot(data=molecule_df, x='time', y='fluorescence', color='black')
    sns.lineplot(data=molecule_df, x='time', y='step_fluorescence', hue='step_label', palette='bright')
    
    if output_folder:
        plt.savefig(f'{output_folder}fitted_molecules/{molecule_name}.png')
    plt.show()

def find_photobleaching_steps(processed_molecules):
    
    """ calcucate the mean fluorescence value at each step before it steps down to the next level

    Args:
        processed_molecules (df): the molecules that have been processed by model and changepoint identification

    Returns:
        df: df containing step sizes and also one with the processed molecules
    """
    step_fluorescence = processed_molecules.groupby(['molecule_name', 'step_label']).median()['fluorescence'].reset_index().rename(columns={'fluorescence': 'step_fluorescence'})

    processed_molecules = pd.merge(processed_molecules, step_fluorescence, on=['molecule_name', 'step_label'], how='outer')
    # calculate stepsize
    step_sizes=[]
    for molecule, df in step_fluorescence.groupby('molecule_name'):
        steps = df['step_fluorescence'].tolist()
        step_size = [np.nan] + [steps[x] - steps[x+1]  for x in range(len(steps)-1)]
        df['step_size'] = step_size
        step_sizes.append(df)
    step_sizes=pd.concat(step_sizes)
    #next line filters out the steps back up in intensity (these are negative values) and leaves you with all the steps down
    step_sizes = step_sizes[step_sizes['step_size'] > 0]
    return processed_molecules, step_sizes

def calculating_step_sizes(step_sizes, output_folder):
    """finds the median size of each 'type' of step (small molecules, last steps down, and single step trajectories)

    Args:
        step_sizes (df): dataframe with the step sizes in it
        output_folder (str): where to save them

    Returns:
        median step sizes df, and step sizes df
    """
    # collect list of matched molecule names and steps for each condition type: last steps with highest step label, and then single steps with highest step label in molecules that only have one step
    last_steps = [(molecule, df.sort_values('step_label').iloc[-1]['step_label']) for molecule, df in step_sizes.groupby('molecule_name')]
    single_steps = [(molecule, df.sort_values('step_label').iloc[-1]['step_label']) for molecule, df in step_sizes.groupby('molecule_name') if len(df) == 2]

    #now assigns a 1 to the molecule name in whichever condition it meets: ie. all small molecules are every value as we are already looking at 'small molecules' data frame. so every value =1. Then looks for the molecule names and step labels that are in the 'last steps' defined above, and the step label and if it's in thaat list then assign 1 etc. (grabs actual step size value at this point by the .values part)
    step_sizes['all_small'] = 1
    step_sizes['last_step'] = [1 if (molecule, step) in last_steps else 0 for molecule, step in step_sizes[['molecule_name', 'step_label']].values]
    step_sizes['single_step'] = [1 if (molecule, step) in single_steps else 0 for molecule, step in step_sizes[['molecule_name', 'step_label']].values]

    median_steps={}
    for molecule_type in ['all_small', 'last_step', 'single_step']:
        filtered_df = step_sizes[step_sizes[molecule_type]==1].copy()
        #calculate the average / median step size for each step type
        median_steps[molecule_type]=filtered_df['step_size'].median()

        fig,ax = plt.subplots() 
        sns.distplot(filtered_df['step_size'])
        ax.axvline(filtered_df['step_size'].median(), linestyle='--', color='red')
        ax.annotate(f'median = {round(filtered_df["step_size"].median(), 2)}', xy = (0.8, 0.8), xycoords = 'figure fraction')
        plt.title(molecule_type)
        plt.savefig(f'{output_folder}{molecule_type}_step_type_dist.png')
        plt.show()
        
    median_steps=pd.DataFrame(median_steps, index=['step_size']).T.reset_index().rename(columns={'index':'step_type'})
    return step_sizes, median_steps

#step04 calculating molecules sizes and plotting distributions   
def calculating_stoichiometries(clean_data, step_sizes, matched):
    """calculate the actual molecule size from the step size and raw data

    Args:
        clean_data (df): contains all raw trajectories
        step_sizes (df): contains steps size data for this dataset
        matched (bool): did you match teh molecules before this analysis? if yes, it will determine how the module deals with the mol names

    Returns:
        molecule_counts: dataframe with the count of number of molecules / trajectory
    """
    # filter out throwaway trajectories
    usable_trajectories = clean_data[clean_data['label'] != 2.0].copy()
    #usable_trajectories = clean_data.copy()
    # collect (max) fluorescence values for each trajectory
    timepoint_columns = [col for col in usable_trajectories.columns.tolist() if col not in ['molecule_number', 'label']]

    molecule_counts = []
    for molecule, df in usable_trajectories.groupby('molecule_number'):
        #max_fluorescence_value = np.max(sorted(df[timepoint_columns].values[0], reverse=True))
        max_fluorescence_value = max(df[timepoint_columns].values[0])
        # Calculate average number of molecules by mean fluorescence / step size
        molecule_counts.append(pd.DataFrame([molecule, max_fluorescence_value]).T)

    molecule_counts = pd.concat(molecule_counts)
    molecule_counts.columns = ['molecule_number', 'max_fluorescence']
    for size_type, size in step_sizes.items():
        size_type=size_type.replace('_stepsize', '')
        molecule_counts[f'{size_type}_mol_count'] = molecule_counts['max_fluorescence'] / size
        
    molecule_counts[[col for col in molecule_counts.columns if 'molecule_number' not in col]]=molecule_counts[[col for col in molecule_counts.columns if 'molecule_number' not in col]].astype(float)
    if matched==True:
        molecule_counts[['Unique_ID','treatment', 'colocalisation', 'protein', 'movie', 'molecule_number']] = molecule_counts['molecule_number'].str.split('_', expand=True)
    else:
        molecule_counts[['treatment', 'colocalisation', 'protein','molecule_number']] = molecule_counts['molecule_number'].str.split('_', expand = True)
    return molecule_counts

def plotting_molecule_size(step_sizes, molecule_counts, output_folder):
    """plot the molecule size in a histogram

    Args:
        step_sizes (df): 
        molecule_counts (df): 
        output_folder (str): where to save
    """
    #split and plot for different experiment treatments
    # Visualise distribution of molecules
    for size_type, size in step_sizes.items():
        size_type=size_type.replace('_stepsize', '')
        #make the dataframe manually binned for the histogram, counts how many molecules counted in each bin, then takes the max so you can set the y limit accordingly (scales all histograms to max value) 
        max_hist_count = pd.cut(molecule_counts[f'{size_type}_mol_count'], bins=np.arange(0, 50)).reset_index().groupby(f'{size_type}_mol_count').count().max().tolist()[0]
        x_limits = molecule_counts.max()
        
        for group, df in molecule_counts.groupby(['colocalisation', 'treatment']): 
            fig, ax = plt.subplots()
            sns.histplot(df[f'{size_type}_mol_count'], binwidth=1, color='#20731f', binrange=(0.5, 50.5))
            ax.annotate(f"median={round(df[f'{size_type}_mol_count'].median(), 2)}", xy=(0.7, 0.8), xycoords='figure fraction')
            ax.axvline(df[f'{size_type}_mol_count'].median(), linestyle='--', color='red')
            plt.title(f'{group} {size_type}')
            plt.xlim(0,df[f'{size_type}_mol_count'].max())
            plt.ylim(0, max_hist_count)
            plt.xlabel('Molecule count')
            plt.savefig(f'{output_folder}/histogram_{group}_{size_type}.png')
            plt.tight_layout()
            plt.show()

def sanity_checks(clean_data, matched):
    """plots the average fluorescene intensity of each treatment in the experiment

    Args:
        clean_data (_type_): _description_
        matched (_type_): _description_
    """
    time_data = clean_data[[col for col in clean_data.columns.tolist() if col not in ['molecule_number', 'label']]].reset_index(drop=True)
    test_Df = pd.melt(clean_data, id_vars= ['label', 'molecule_number'], value_vars=[f'{x}' for x in range(0, len(time_data.columns))], var_name='timepoint', value_name='intensity' )

    if matched == True:
        test_Df[['Unique_ID', 'treatment', 'colocalisation', 'protein', 'movie',
        'molecule_number']] = test_Df['molecule_number'].str.split('_', expand=True)
    else:
        test_Df[['treatment', 'colocalisation', 'protein', 'molecule_number']
                ] = test_Df['molecule_number'].str.split('_', expand=True)
        
    #test_Df[['treatment', 'colocalisation', 'protein', 'Contour_ID', 'coordsX','coordsY', 'molecule_number']] = test_Df['molecule_number'].str.split('_', expand = True)

    test_Df['timepoint']=test_Df['timepoint'].astype(int)
    sns.lineplot(data=test_Df, x='timepoint', y='intensity', hue='treatment')
    plt.show()

    for treatment, df in test_Df.groupby('treatment'):     
        sns.lineplot(data=df, x='timepoint', y='intensity', hue='label')
        plt.title(treatment)
        plt.show()
    return test_Df

def pipeline(input_folder,output_folder, probability_threshold, model_name, x_norm, matched):
    """runs all the functions to find molecule step size

    Args:
        input_folder (str): location of the trajectories (raw trajectories nested from imagej)
        output_folder (str): where to save this data
        probability_threshold (float): the threshold for defining a changepoint
        model_name (str): the name of the model you want to use
        x_norm (str): how to handle the x axis (to match the chosen model)
        matched (bool): whether the molecules are matched prior to running this
    """
    output_folders = ['clean_data', 'predict_labels', 'fitting_changepoints','calculate_molecule_size', 'model_for_prediction']
    
    for folder in output_folders:
        if not os.path.exists(f'{output_folder}{folder}/'):
            os.makedirs(f'{output_folder}{folder}/')
    #this bit says if the model isnt in the output folder then download it
    if not os.path.exists(f'{output_folder}model_for_prediction/{model_name}.hdf5'):
        download_model(model_name, f'{output_folder}model_for_prediction/')

    model_path = f'{output_folder}model_for_prediction/{model_name}.hdf5'

    clean_trajectories(input_folder, f'{output_folder}clean_data/', matched=matched)
    #----------------------------------------------------
    #now predict labels
    # Read in dataset
    raw_data = pd.read_csv(f'{output_folder}clean_data/cleaned_data.csv')
    raw_data.drop([col for col in raw_data.columns.tolist() if 'Unnamed: ' in col], axis=1, inplace=True)
    normalised_data = pd.read_csv(f'{output_folder}clean_data/normalised_clean_data.csv')
    normalised_data.drop([col for col in normalised_data.columns.tolist() if 'Unnamed: ' in col], axis=1, inplace=True)
    # prepare time series data (leaves only time so that the model knows how to read it)
    time_data = normalised_data[[col for col in normalised_data.columns.tolist() if col not in ['molecule_number', 'label']]].reset_index(drop=True)
   
    #this is the actual prediction part
    time_data = predict_labels(raw_data, time_data, output_folder, model_path, model_name, x_norm=x_norm)

    #adds molecule numbers from original dataframe back onto the labelled time data (normalised here)
    time_data['molecule_number'] = normalised_data['molecule_number']

    # Save to csv (normalised)
    time_data.to_csv(f'{output_folder}/predict_labels/normalised_with_labels.csv')

    #now need to also map the labels from the time_data above, onto the raw data using a dictionary to match up the label to the molecule number (call this predicted_labels.csv)
    labels_dict = dict(time_data[['molecule_number','label']].values)

    #map these labels onto raw data
    raw_data['label'] = raw_data['molecule_number'].map(labels_dict)
    raw_data.to_csv(f'{output_folder}/predict_labels/predicted_labels.csv')


    #--------------------------------------------------------

    #reading in labelled data and cleaning it up a bit for the function. This is specific to each experiment (potentially for a while and helps to look at the data, one day shouldn't be so different)
    clean_data = pd.read_csv(f'{output_folder}predict_labels/predicted_labels.csv')
    clean_data = clean_data.drop([col for col in clean_data.columns.tolist() if 'Unnamed: 0' in col], axis=1)
    small_molecules = clean_data[clean_data['label'] != 2].copy().set_index('molecule_number')
    small_molecules= small_molecules [[col for col in small_molecules.columns.tolist() if col not in ['molecule_number', 'label']]].copy().T.reset_index().rename(columns={'index':'time'})
    
    #creates a subset of the data randomly to visualise the thresholds for small molecules
    test_list = [col for col in small_molecules.columns.tolist() if col is not 'time']
    molecules_to_test = sample(test_list, 10)

    #performs the function and visualise the sample. once probability is checked can move forward
    test_probs = find_changepoints(small_molecules, f'{output_folder}fitting_changepoints/', molecules_to_test, intensity_column='fluorescence', probability_threshold=probability_threshold, visualise=True)


    # actual changepoint finding for all molecules
    processed_molecules = find_changepoints(small_molecules, f'{output_folder}fitting_changepoints/', molecule_names=False, intensity_column='fluorescence', probability_threshold=probability_threshold, visualise=False)

    #this calls the function that finds the median fluorescence at each changepoint, calls this a step fluorescence, and then also calculates the step size. Passes back the step fluorescence in processed molecules and step sizes filtered to remove the steps back up in fluorescence (step_sizes)
    processed_molecules, step_sizes = find_photobleaching_steps(processed_molecules)

    #if you want to plot the changepoints, uncomment line below 
    # for molecule in processed_molecules['molecule_name'].unique().tolist():
    #     molecule
    #     plot_fitted_example(processed_molecules, molecule_name= molecule, f'{output_folder}fitting_changepoints/'=False)

    step_sizes, median_steps= calculating_step_sizes(step_sizes,f'{output_folder}fitting_changepoints/')
    step_sizes.to_csv(f'{output_folder}fitting_changepoints/step_sizes.csv')
    median_steps.to_csv(f'{output_folder}fitting_changepoints/median_steps.csv')

    #----------------------------------------------------------------

        #reading in step sizes 
    step_sizes = pd.read_csv(f'{output_folder}fitting_changepoints/median_steps.csv')
    step_sizes = step_sizes.drop([col for col in step_sizes.columns.tolist() if 'Unnamed: 0' in col], axis=1)
    step_sizes=dict(step_sizes[['step_type', 'step_size']].values)

    #reading in trajectory data
    clean_data = pd.read_csv(f'{output_folder}predict_labels/predicted_labels.csv')
    clean_data = clean_data.drop([col for col in clean_data.columns.tolist() if 'Unnamed: 0' in col], axis=1)

    molecule_counts=calculating_stoichiometries(clean_data,step_sizes, matched=matched)
    plotting_molecule_size(step_sizes,molecule_counts,output_folder=f'{output_folder}calculate_molecule_size/')
    sanity_checks(clean_data, matched=matched)

    # save the data! YAY!
    molecule_counts.to_csv(f'{output_folder}calculate_molecule_size/molecule_counts.csv')
    molecule_counts.groupby(['treatment', 'colocalisation', 'protein']).median().reset_index().to_csv(f'{output_folder}calculate_molecule_size/molecule_counts_median.csv')
    return clean_data

# ----------------------------------- new pbsa analysis ----------------------------------------------------------

def photobleaching_analysis(input_dir, threshold, treatment):
        pardict = {'length_laststep': 2, 'percentile_step': [5, 95]}
        pbsa.pbsa_file(f'{input_dir}/cleaned_data_trajonly_{treatment}.csv', threshold, 200, num_cores=8, filter_optional=pardict)
        pb_analysis = pd.read_csv(f'{input_dir}/cleaned_data_trajonly_{treatment}_result.csv')
        df_reset = pb_analysis.reset_index()
        # Set the first row as the new header
        df_reset.columns = df_reset.iloc[0]
        # Drop the first row
        df_reset = df_reset[1:]
        # Reset the index to get back a standard DataFrame
        df_reset = df_reset.reset_index(drop=True)
        column_list = list(df_reset.columns)
        column_list[0] = 'molecule_number'
        df_reset.columns = column_list
        longform_df = df_reset.melt(id_vars = ['molecule_number', 'crop_index', 'kv_time [s]', 'kv_iter', 'laststep', 'sdev_laststep','bg','sdev_bg','flag','step2_time [s]','sic_final','type','step2_time'], var_name='timepoint')
        return df_reset, longform_df

def concat_files(directory, protein_identifier, datafile):
    # Find files with similar names (e.g., both files containing 'common_pattern')
    csv_files = glob.glob(os.path.join(directory, f'*{protein_identifier}_{datafile}_*.csv'))
    dataframes = []
    # Loop through the found CSV files and read them
    for files in csv_files:
        df = pd.read_csv(files)
        dataframes.append(df)
    # Example 1: Concatenate the dataframes (if they all have the same structure)
    combined_df = pd.concat(dataframes, ignore_index=True)
    # Save the combined DataFrame
    combined_df.to_csv(os.path.join(directory, 'combined_output.csv'), index=False)
    return combined_df

def combine_protein_data(client_dir, chaperone_dir):
    client_longform = concat_files(f'{client_dir}/', protein_identifier='client', datafile='longform')
    hsp_longform = concat_files(f'{chaperone_dir}/', protein_identifier='shsp', datafile='longform')

    client_longform['flag'] = client_longform['flag'].astype(int)
    client_longform_filt = client_longform[client_longform['flag']==1].copy()
    client_longform_filt['protein'] = 'client'

    hsp_longform['flag'] = hsp_longform['flag'].astype(int)
    hsp_longform_filt = hsp_longform[hsp_longform['flag']==1].copy()
    hsp_longform_filt['protein'] = 'hsp'

    hsp_uniquemol = list(hsp_longform_filt['molecule_number'].unique())
    client_uniquemol = list(client_longform_filt['molecule_number'].unique())
    shared_mol = [element for element in hsp_uniquemol if element in client_uniquemol]

    merge_df = pd.concat([hsp_longform_filt, client_longform_filt])
    merge_df_filt = merge_df[merge_df['molecule_number'].isin(shared_mol)]

    merge_df_filt['molecule_number'] = merge_df_filt['molecule_number'].astype(int)

    print(hsp_longform['flag'].value_counts())
    
    print(client_longform['flag'].value_counts())
    return merge_df_filt

def collate_data_for_stoichiometry(col_df, directory):
    stoich = {}
    for (treatment, molecule), df in col_df.groupby(['treatment', 'molecule_number']):
        df_fluors = df[df['type']=='fluors_full']
        df_fluors_hsp = df_fluors[df_fluors['protein']=='hsp']
        df_fluors_client = df_fluors[df_fluors['protein']=='client']
        stoich[molecule] = df_fluors_hsp['value'].max(), df_fluors_client['value'].max(), df_fluors_client['treatment'].iloc[0],df_fluors_client['movie'].iloc[0] 

    stoich_df =  pd.DataFrame.from_dict(stoich, orient='index', columns=['hsp', 'client', 'treatment', 'movie'])
    # Reset the index to make the keys a column
    stoich_df = stoich_df.reset_index().rename(columns={'index': 'molecule'})
    stoich_df.to_csv(f'{directory}/stoich_df.csv')
    return stoich_df

def plot_photobleaching_traces(merge_df_filt, save_loc, plot_every_n=20):
    for (treatment, molecule), df in merge_df_filt.groupby(['treatment', 'molecule_number']):
        if molecule%plot_every_n == 0:
            fig, axes = plt.subplots(2, 1, sharex=True)
            sns.set_style('ticks')
            for i, protein in enumerate(list(df['protein'].unique())):
                filt_df = df[df['protein']==protein]
                sns.lineplot(data=filt_df[filt_df['type']=='trace'], x='timepoint', y='value', color='black', ax=axes[i])
                sns.lineplot(data=filt_df[filt_df['type']=='kv_mean'], x='timepoint', y='value', color='darkorange', ax=axes[i])
                axes[i].legend([str(filt_df[filt_df['type']=='fluors_full']['value'].max())])
                axes[i].set_ylabel('Fluorescence (a.u.)')
                axes[i].set_xlabel('Time (frames)')
                plt.title(f'{molecule}+{treatment}')
                plt.savefig(f'{save_loc}/photobleaching_traj_{treatment}_{molecule}.svg', dpi=600)
            plt.show()

def plot_stoichiometry(df, save_loc, treatment, palette):
    fig, axs = plt.subplots(2, 2, gridspec_kw={'width_ratios': [7, 1], 'height_ratios':[1, 7]}, figsize=(5, 5))
    sns.set_style('ticks')
    # Unpack the axes
    (ax1, ax2), (ax3, ax4) = axs

    # Manually set the sharing of axes
    ax1.get_shared_x_axes().join(ax1, ax3)  # Share x-axis between ax1 and ax3
    ax3.get_shared_y_axes().join(ax3, ax4)  # Share y-axis between ax3 and ax4

    # Loop through treatments and plot the data
    
    sns.histplot(data=df,
                y='hsp', 
                kde=False, 
                ax=ax4, 
                binwidth=1, 
                stat='density', 
                common_norm=False, 
                legend=False, 
                binrange=(0.5, 20.5), 
                bins=20, 
                color=palette,
                edgecolor='black')
    
    sns.histplot(data=df,
                x='client', 
                kde=False, 
                ax=ax1, 
                binwidth=1, 
                stat='density', 
                common_norm=False, 
                legend=False, 
                binrange=(0.5, 20.5), 
                bins=20,
                color=palette,
                edgecolor='black')
    
    sns.kdeplot(data=df, 
                x='client', 
                y='hsp', 
                ax=ax3, 
                # alpha=0.5, 
                color=palette, 
                fill=True)
    
    sns.kdeplot(data=df, 
                x='client', 
                y='hsp', 
                ax=ax3, 
                # alpha=0.5, 
                color='black')

    # Hide the top right subplot (ax2)
    ax2.axis('off')
    ax1.tick_params(axis='x', which='both', bottom=True, top=False, labelbottom='')
    ax1.set_xlabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    ax3.set_ylabel('# chaperone')
    ax3.set_xlabel('# client')

    # ax4.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax4.tick_params(axis='y', which='both', left=True, right=False, labelleft=False)
    ax4.set_ylabel('')# ax1.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    # ax3.legend('')
    # Set axis limits
    ax3.set_xlim(0, 6)
    ax3.set_ylim(0, 10)
    # Adjust layout
    plt.tight_layout()
    fig.savefig(f'{save_loc}/stoich_{treatment}.svg', dpi=600)
    # Show the plots
    plt.show()

def fit_pb_traces(data_dir, treatment_list, step_dict):
    for protein, dirs in data_dir.items():
        for treatment in treatment_list:
            cleaned_data = pd.read_csv(dirs)
            cleaned_data[['treatment', 'protein', 'movie']] = cleaned_data['molecule_number'].str.split('_', expand=True)[[1, 3, 4]]
            cleaned_data = cleaned_data[cleaned_data['treatment']==treatment]
            
            test = {}
            for mol in cleaned_data.index:
                test[mol] = cleaned_data.loc[mol, 'movie']
            cleaned_data.drop(['Unnamed: 0', 'molecule_number', 'treatment', 'protein', 'movie'], inplace=True, axis=1)
            cleaned_data.to_csv(dirs.rsplit('/', 1)[0]+f'/cleaned_data_trajonly_{treatment}.csv')
            data_df, data_longform = photobleaching_analysis(dirs.rsplit('/', 1)[0], step_dict[protein], treatment)
            data_df['treatment'] = treatment
            data_df['protein'] = protein
            data_longform['treatment'] = treatment
            data_longform['protein'] = protein
            data_longform['molecule_number'] = data_longform['molecule_number'].astype(int)
            data_longform['movie'] = data_longform['molecule_number'].map(test)

            data_df.to_csv(dirs.rsplit('/', 1)[0]+f'/{protein}_df_{treatment}.csv')
            data_longform.to_csv(dirs.rsplit('/', 1)[0]+f'/{protein}_longform_{treatment}.csv')

if __name__ == "__main__":

    input_folder = 'python_results/client/'
    output_folder = 'python_results/client/py4bleaching/'

    #change this according to the model that you'd like to use (from the repo with all the models)
    model_name = 'Model_2'
    #update x_norm to be whatever you need it to be! i.e nothing if your model matches the shape of your data, 'build_new_model' if you want to use a model you like's weights but you performed a new experiment with vaiable timeseries length (ie the good model is 600 timepoints, and the new data is 900 timepoints), 'noise_50' if you use the model that was trained on data with the x axis padded with noise all to the same length (now pads your new data with noise all to the length of the data the model was trained on)(not so good). 'fill NAs' fills the x axis with NaN's (not good)
    matched = True
    x_norm = False
    pipeline(input_folder, output_folder, probability_threshold=0.5, model_name=model_name, x_norm=' ', matched=False)

# ---------------------------------- start of pbsa analysis ----------------------------------------------------

    data_dir = {'shsp': 'python_results/all-treatment-comparison_matchtraj/shsp/traj_analysis/clean_data/cleaned_data.csv', 
                'client':'python_results/all-treatment-comparison_matchtraj/client/traj_analysis/clean_data/cleaned_data.csv'}

    step_dict = {'shsp': 1500, 
                'client':1000}
    
    treatment_list = ['NoXlink', 'NoXlink-NEF','Xlink-2min', 'Xlink-2min-NEF', 'Xlink-5min', 'Xlink-5min-NEF']


    plot_export = data_dir['client'].rsplit('/', 4)[0]+'/plots'
    if not os.path.exists(plot_export):
        os.makedirs(plot_export)
    
    font = {'weight' : 'normal', 'size': 12 }
    plt.rcParams['font.sans-serif'] = "Arial"
    plt.rcParams['font.family'] = "sans-serif"
    plt.rc('font', **font)
    plt.rcParams['svg.fonttype'] = 'none'


    fit_pb_traces(data_dir, treatment_list, step_dict)

    merge_df_filt = combine_protein_data(client_dir=data_dir['client'].rsplit('/', 1)[0], 
                                        chaperone_dir=data_dir['shsp'].rsplit('/', 1)[0])

    plot_photobleaching_traces(merge_df_filt, plot_export, 10)
    stoich_df = collate_data_for_stoichiometry(merge_df_filt, data_dir['client'].rsplit('/', 4)[0])

    for treatment, df in stoich_df.groupby('treatment'):
        plot_stoichiometry(df, save_loc=plot_export, treatment=treatment, palette='skyblue')

    stoich_df.groupby('treatment')['molecule'].nunique()
    stoich_df.groupby(['treatment'])['hsp', 'client'].mean()
    

    stoich_df.groupby(['movie', 'treatment'])['molecule'].nunique()

    NoXlink = stoich_df[stoich_df['treatment']=='NoXlink']
    for treatment, df in NoXlink.groupby('movie'):
        plot_stoichiometry(df, save_loc=plot_export, treatment=treatment, palette='skyblue')

    NoXlink.groupby(['movie'])['hsp', 'client'].mean()

    sns.scatterplot(data=stoich_df, x='client', y='hsp', hue='treatment')
    sns.kdeplot(data=stoich_df, x='client', y='hsp', hue='treatment')
    plt.show()


    sns.histplot(data=stoich_df,
                    x='hsp', 
                    kde=False, 
                    binwidth=1, 
                    stat='density', 
                    common_norm=False, 
                    legend=True, 
                    binrange=(0.5, 20.5), 
                    bins=20, 
                    edgecolor='black', 
                    hue='treatment', 
                    palette='viridis_r')
    plt.show()


# -------------------------------------- animate photobleaching trajectories -------------------------------------
    import matplotlib.animation as animation  
    import matplotlib.pyplot as plt  
    import numpy as np  
    from matplotlib import pyplot as plt 
    import numpy as np 

    import seaborn as sns

    mol750 = merge_df_filt[merge_df_filt['molecule_number']==750]
    mol750_hsp = mol750[mol750['protein']=='client']
    mol750_hsp_filt = mol750_hsp[(mol750_hsp['type']=='trace')|(mol750_hsp['type']=='kv_mean')]
    pivot_df = mol750_hsp_filt.pivot(index='timepoint', columns='type', values='value')
    pivot_df.reset_index(inplace=True)
    pivot_df.columns = ['timepoint', 'Idealized FRET', 'smoothed_FRET']
    pivot_df['timepoint'] = pivot_df['timepoint']/5
    treatment = pivot_df

    # treatment = data.iloc[::10]

    def plot_type(df, datatype='FRET'):
        fig = plt.figure(figsize=(10, 4))  
        sns.set(style='ticks', font_scale=1.5)
        # plt.axhline(y=0, linestyle='--')

        if datatype=='FRET':
            axis = plt.axes(xlim =(0, 100), ylim =(-1000, 3000)) 
            plt.ylabel('Fluorescence')
            line_smoothed, = axis.plot([], [], lw = 4, color='cyan', label='smoothed_FRET')
            line_idealized, = axis.plot([], [], lw = 2, color='black', label='Idealized FRET')
        else:
            axis = plt.axes(xlim =(0, 200), ylim=(0, df[['donor', 'acceptor']].max().max())) 
            plt.ylabel('Intensity')
            line_smoothed, = axis.plot([], [], lw = 2, color='green', label='donor')
            line_idealized, = axis.plot([], [], lw = 2, color='purple', label='acceptor')

        [x.set_linewidth(2) for x in axis.spines.values()]
        [x.set_color('black') for x in axis.spines.values()]
        plt.xlabel('Time (s)')
        # plt.axhline(y=0, linestyle='--')
        plt.tight_layout()

        return fig, line_smoothed, line_idealized

    fig_FRET, line_smoothed_FRET, line_idealized_FRET = plot_type(treatment, datatype='FRET')  
    # fig_intensity, line_smoothed_intensity, line_idealized_intensity = plot_type(treatment, datatype='Intensity')  


    def init():  
        line_smoothed_FRET.set_data([], [])  
        line_idealized_FRET.set_data([], [])
        return line_smoothed_FRET, line_idealized_FRET


    # def init_intensity():  
    #     line_smoothed_intensity.set_data([], [])  
    #     line_idealized_intensity.set_data([], [])
    #     return line_smoothed_intensity, line_idealized_intensity

    xdata, ydata_smoothed, ydata_idealized = [], [], []
    # xdata_intensity, ydata_smoothed_intensity, ydata_idealized_intensity = [], [], []

    def animate_FRET(i):  
        x = treatment['timepoint'].values[i]
        y_smoothed = treatment['smoothed_FRET'].values[i]
        y_idealized = treatment['Idealized FRET'].values[i]

        xdata.append(x)  
        ydata_smoothed.append(y_smoothed)  
        ydata_idealized.append(y_idealized)  
        
        line_smoothed_FRET.set_data(xdata, ydata_smoothed)
        line_idealized_FRET.set_data(xdata, ydata_idealized)

        return line_smoothed_FRET, line_idealized_FRET

    # def animate_intensity(i):  
    #     x = treatment['Time'].values[i]
    #     y_smoothed = treatment['donor'].values[i]
    #     y_idealized = treatment['acceptor'].values[i]

    #     xdata_intensity.append(x)  
    #     ydata_smoothed_intensity.append(y_smoothed)  
    #     ydata_idealized_intensity.append(y_idealized)  
        
    #     line_smoothed_intensity.set_data(xdata_intensity, ydata_smoothed_intensity)
    #     line_idealized_intensity.set_data(xdata_intensity, ydata_idealized_intensity)

    #     return line_smoothed_intensity, line_idealized_intensity




    anim_FRET = animation.FuncAnimation(fig_FRET, animate_FRET, init_func=init,  
                                        frames=len(treatment['smoothed_FRET']), interval=1, blit=True)
    anim_FRET.save(f'Z:/Chaperone_subgroup/NickM/Chaperones/Conferences/MH_symposium_2024/Slide_3/FRET_ani_750.mp4', writer='ffmpeg', fps=30)

