import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import tensorflow_hub as hub
import tensorflow_text as text
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

hparams = {
    # Task specific constants
    "TASK_PROP__NUM_CLASSES": 3,

    # Dataset preprocessing
    "TRAINING_SPLIT": 0.9,
    "BATCH_SIZE": 16,
    "SHUFFLE_BUFFER_SIZE": 1000,
    "SPLIT_TIME": 0.9,
    "WINDOW_SIZE": 20,

    # Model params
    "OPTIMIZER_TYPE": 'adam',
    "LOSS_FUNCTION": 'sparse_categorical_crossentropy',
    "CONV_FILTERS_1": 32,
    "CONV_KERNEL_1": 5,
    "CONV_UNITS_1": 16,
    "LSTM_UNITS_1": 64,
    "LSTM_UNITS_2": 64,
    "DENSE_UNITS_1": 30,
    "DENSE_UNITS_2": 10,
    "L2_REG_RATE": 0.006,
    "DROPOUT": 0.6,
    #"KERNEL_INITIALIZER": 'glorot_uniform', # Added weight initializer. #'he_normal'
    #"BIAS_INITIALIZER": 'zeros',         # Added bias initializer

    # Training
    "LEARNING_RATE": 0.0001,
    "EARLY_STOP_PATIENCE": 10,
    "REDUCE_LR_PATIENCE": 5,
    "REDUCE_LR_FACTOR": 0.5,
    "REDUCE_LR_MIN_LR": 0.00001,
    "EPOCHS": 100
}

def read_data_from_csv(file_path, is_training_data=True):
    """
    Loads the sales training dataset from a CSV file, processes it, 
    and separates it into features and a target.

    Args:
        file_path (str): The full path to the training CSV file.

    Returns:
        (pd.DataFrame, pd.Series): A tuple containing:
            - A DataFrame of features (X).
            - A Series representing the target variable (y), which is 'sales'.
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)

    df['date'] = pd.to_datetime(df['date'])
    
    if is_training_data:
        target = df['sales']

    features = df.drop(columns=['id'])
    
    print("Data loaded and processed successfully.")
    
    if is_training_data:
        return features, target
    else:
        return features

def print_data_head(*data, num_rows=5):
    """
    Prints the beginning of the DataFrame(s) and/or Series returned 
    by the data loading function.

    Args:
        *data: The variable(s) returned by the loading function.
        num_rows (int): The number of rows to display.
    """
    if len(data) == 2:
        features, target = data
        print(f"\n--- Displaying first {num_rows} rows of features ---")
        print(features.head(num_rows))
        print(f"\n--- Displaying first {num_rows} rows of target ---")
        print(target.head(num_rows))
    elif len(data) == 1:
        features = data[0]
        print(f"\n--- Displaying first {num_rows} rows of features ---")
        print(features.head(num_rows))
    else:
        print("Invalid number of arguments passed to print_data_head.")
    print("-" * 50)

def replace_yearly_data(sales_df, start_date_str, length_days, source_year):
    """
    Replaces a segment of a time series with data from the same period in a different year.
    This version is optimized for performance on large DataFrames.

    Args:
        sales_df (pd.DataFrame): DataFrame with sales data, including a 'date' column.
        start_date_str (str): The start date of the period to replace (e.g., "2023-01-15").
        length_days (int): The number of days to replace from the start date.
        source_year (int): The year to copy the data from.

    Returns:
        pd.DataFrame: A new DataFrame with the specified date range replaced.
    """
    
    df = sales_df.copy()
    df['date'] = pd.to_datetime(df['date'])

    # Define the target period to be replaced
    start_date = pd.to_datetime(start_date_str)
    end_date = start_date + pd.Timedelta(days=length_days - 1)
    
    # Define the source period to copy from
    source_start_date = start_date.replace(year=source_year)
    source_end_date = end_date.replace(year=source_year)
    
    # 1. Select the source data using a boolean mask
    source_mask = (df['date'] >= source_start_date) & (df['date'] <= source_end_date)
    source_data = df[source_mask].copy()

    # Check if the source data is empty
    if source_data.empty:
        print(f"Error: No data found for the source period between {source_start_date.date()} and {source_end_date.date()}. No changes were made.")
        return sales_df

    # 2. Calculate the time difference and shift the dates in the source data (fast vectorized operation)
    time_delta = start_date - source_start_date
    source_data['date'] = source_data['date'] + time_delta

    # 3. Create a mask for the target period to be removed from the original dataframe
    target_mask = (df['date'] >= start_date) & (df['date'] <= end_date)

    # 4. Combine the original data (excluding the target period) with the new source data
    result_df = pd.concat([df[~target_mask], source_data], ignore_index=True)

    # 5. Sort the final dataframe by date to restore the correct order
    result_df.sort_values(by='date', inplace=True)

    print(f"Successfully replaced data from {start_date.date()} to {end_date.date()} with data from {source_year}.")
    
    return result_df

def train_val_split(time, series):
    """ Splits time series into train and validations sets"""
    split_coord = int(len(time)*hparams['SPLIT_TIME'])

    time_train = time[:split_coord]
    series_train = series[:split_coord]
    time_valid = time[split_coord:]
    series_valid = series[split_coord:]

    return time_train, series_train, time_valid, series_valid

def generate_sales_dashboard(sales_df, events_df=None, output_filename="sales_dashboard.html"):
    """
    Generates an interactive HTML dashboard with sales data and optional event markers.

    Args:
        sales_df (pd.DataFrame): DataFrame with sales data. 
                                    Must contain 'date', 'family', and 'sales' columns.
        events_df (pd.DataFrame, optional): DataFrame with event data. 
                                            Must contain 'date' and 'description' columns. Defaults to None.
        output_filename (str): The name of the output HTML file.
    """
    
    # Prepare the Data 
    
    # Ensure date column is in datetime format
    sales_df['date'] = pd.to_datetime(sales_df['date'])
    
    # Aggregate total sales per day for the first chart
    total_sales_by_date = sales_df.groupby('date')['sales'].sum().reset_index()
    
    # Pivot the data for the second chart to have one column per product family
    family_sales_by_date = sales_df.pivot_table(
        index='date', 
        columns='family', 
        values='sales', 
        aggfunc='sum'
    ).fillna(0)

    # Create the Figure with Subplots
    fig = make_subplots(
        rows=2, 
        cols=1, 
        subplot_titles=("Total Store Sales", "Sales by Product Family"),
        vertical_spacing=0.15
    )

    # Add Traces for the First Chart (Total Sales)
    fig.add_trace(
        go.Scatter(
            x=total_sales_by_date['date'], 
            y=total_sales_by_date['sales'], 
            mode='lines', 
            name='Total Sales',
            line=dict(color='royalblue')
        ), 
        row=1, col=1
    )

    # Add Traces for the Second Chart (Sales by Family)
    for family in family_sales_by_date.columns:
        fig.add_trace(
            go.Scatter(
                x=family_sales_by_date.index, 
                y=family_sales_by_date[family], 
                mode='lines', 
                name=family
            ), 
            row=2, col=1
        )
        
    # Add Event Markers if events_df is provided
    if events_df is not None:
        events_df['date'] = pd.to_datetime(events_df['date'])
        
        # Add an invisible scatter trace for hover text
        if not total_sales_by_date.empty:
            fig.add_trace(
                go.Scatter(
                    x=events_df['date'],
                    # Position markers near the top of the chart
                    y=[total_sales_by_date['sales'].max() * 0.95] * len(events_df),
                    mode='markers',
                    marker=dict(color='rgba(0,0,0,0)', size=10), # Invisible markers
                    hoverinfo='text',
                    text=events_df['description'], # Text to show on hover
                    name='Events',
                    showlegend=False
                ),
                row=1, col=1
            )

        for index, event in events_df.iterrows():
            # Add a vertical line for the event date on both charts
            fig.add_vline(x=event['date'], line_width=1, line_dash="dash", line_color="red", row="all", col=1)

    #Update Layout and Save
    fig.update_layout(
        title_text="Store Sales In Ecuador",
        height=800,
        legend_title_text='Product Family'
    )
    
    fig.update_yaxes(title_text="Total Sales", row=1, col=1)
    fig.update_yaxes(title_text="Sales per Family", row=2, col=1)

    try:
        fig.write_html(output_filename)
        print(f"Interactive chart saved successfully to '{output_filename}'")
    except IOError as e:
        print(f"Error saving chart: {e}")

def group_sales_by_family(sales_df):
    """
    Groups a sales DataFrame by the 'family' column and returns a list 
    of DataFrames, one for each product family.

    Args:
        sales_df (pd.DataFrame): The input DataFrame containing sales data
                                 with a 'family' column.

    Returns:
        list: A list of pandas DataFrames, where each DataFrame contains 
              the data for a single product family.
    """
    
    # Use the .groupby() method to create a grouping object
    grouped = sales_df.groupby('family')
    
    # Use a list comprehension to create a list of DataFrames from the groups.
    # The 'group' variable in the loop is the actual DataFrame for each family.
    # The 'name' variable (which we ignore with '_') is the family name (e.g., 'AUTOMOTIVE').
    list_of_dfs = [group for _, group in grouped]
    
    print(f"Successfully grouped the data into {len(list_of_dfs)} separate DataFrames.")
    
    return list_of_dfs

def windowed_dataset(series, window_size):
    """Creates windowed dataset"""
    series = tf.expand_dims(series, axis=-1)
    dataset = tf.data.Dataset.from_tensor_slices(series)
    dataset = dataset.window(window_size + 1, shift=1, drop_remainder=True)
    dataset = dataset.flat_map(lambda window: window.batch(window_size + 1))
    dataset = dataset.shuffle(hparams['SHUFFLE_BUFFER_SIZE'])
    dataset = dataset.map(lambda window: (window[:-1], window[-1]))
    dataset = dataset.batch(hparams['BATCH_SIZE']).prefetch(1)
    return dataset

def create_uncompiled_model_wo_antioverfitting():
    """Define uncompiled model

    Returns:
        tf.keras.Model: uncompiled model
    """
  
    model = tf.keras.models.Sequential([
        tf.keras.Input(shape=(hparams['WINDOW_SIZE'],1)),
        tf.keras.layers.Conv1D(filters=hparams['CONV_FILTERS_1'], kernel_size=hparams['CONV_KERNEL_1'], strides=1,padding="causal", activation="relu"),
        tf.keras.layers.LSTM(hparams['LSTM_UNITS_1'], return_sequences=True),
        tf.keras.layers.LSTM(hparams['LSTM_UNITS_2']),
        tf.keras.layers.Dense(hparams['DENSE_UNITS_1'], activation="relu"), 
        tf.keras.layers.Dense(hparams['DENSE_UNITS_2'], activation="relu"),
        tf.keras.layers.Dense(1)  
        ])
    
    return model

def adjust_learning_rate(dataset):
    """Fit model using different learning rates

    Args:
        dataset (tf.data.Dataset): train dataset

    Returns:
        tf.keras.callbacks.History: callback history
    """

    model = create_uncompiled_model_wo_antioverfitting()
    
    lr_schedule = tf.keras.callbacks.LearningRateScheduler(lambda epoch: 1e-5 * 10**(epoch / 20))
      
    # Select your optimizer
    optimizer = tf.keras.optimizers.SGD(momentum=0.9)
    
    # Compile the model passing in the appropriate loss
    model.compile(loss=tf.keras.losses.Huber(),
                  optimizer=optimizer, 
                  metrics=["mae"]) 

    history = model.fit(dataset, epochs=100, callbacks=[lr_schedule])
    
    return history

def create_and_compile_model(dense_layers, dense_units, dense_units_2, learning_rate, l2_rate, dropout_param):
    """
    Builds an advanced NLI model using pre-computed BERT embeddings
    and a cross-attention mechanism.
    """
    # --- 1. Define the two input layers for the pre-computed embeddings ---
    # The shape corresponds to (sequence_length, embedding_dim) from BERT
    input_premise_embedding = tf.keras.layers.Input(shape=(128, 768), name='input_premise_embedding')
    input_hypothesis_embedding = tf.keras.layers.Input(shape=(128, 768), name='input_hypothesis_embedding')

    # --- 2. Apply Cross-Attention ---
    # The hypothesis attends to the premise to create a context-aware representation
    attention_layer = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=64)
    attended_hypothesis = attention_layer(query=input_hypothesis_embedding, value=input_premise_embedding, key=input_premise_embedding)

    # --- 3. Pool the outputs to get sentence-level vectors (Symmetrical Pooling) ---
    premise_pooled = tf.keras.layers.GlobalAveragePooling1D()(input_premise_embedding)
    hypothesis_pooled = tf.keras.layers.GlobalAveragePooling1D()(attended_hypothesis)

    # --- 4. Concatenate for the Final Classifier ---
    concatenated = tf.keras.layers.concatenate(
        [premise_pooled, hypothesis_pooled], name='concatenated_layer'
    )

    # --- 5. Add the Classifier (Dense Layers) ---
    dense_1 = tf.keras.layers.Dense(dense_units, 
                                     activation='relu', 
                                     #kernel_initializer=kernel_initializer,
                                     #bias_initializer=bias_initializer,
                                     name='dense_1', 
                                     kernel_regularizer=tf.keras.regularizers.l2(l2_rate))(concatenated)
    dropout_1 = tf.keras.layers.Dropout(dropout_param, name='dropout_1')(dense_1)

    if dense_layers>1:
        dense_2 = tf.keras.layers.Dense(dense_units_2, 
                                     activation='relu',
                                     #kernel_initializer=kernel_initializer,
                                     #bias_initializer=bias_initializer,
                                     name='dense_2', 
                                     kernel_regularizer=tf.keras.regularizers.l2(l2_rate))(dropout_1)
        dropout_2 = tf.keras.layers.Dropout(dropout_param, name='dropout_2')(dense_2)
    
    # --- 6. Define the Final Output Layer ---
    output = tf.keras.layers.Dense(hparams['TASK_PROP__NUM_CLASSES'], activation='softmax', name='output')(dropout_2 if dense_layers>1 else dropout_1)

    # --- 7. Build and Compile the Final Model ---
    model = tf.keras.Model(inputs=[input_premise_embedding, input_hypothesis_embedding], outputs=output)
 
    if hparams['OPTIMIZER_TYPE'] == 'adam':
        optimizer =tf.keras.optimizers.Adam(learning_rate=learning_rate,
                                        #beta_1=0.9,
                                        #beta_2=0.999,
                                        #epsilon=1e-07,
                                        #amsgrad=False,
                                        #weight_decay=None,
                                        #clipnorm=None,
                                        #clipvalue=None,
                                        #global_clipnorm=None,
                                        #use_ema=False,
                                        #ema_momentum=0.99,
                                        #ema_overwrite_frequency=None,
                                        #loss_scale_factor=None,
                                        #gradient_accumulation_steps=None,
                                        name='adam',
                                        #**kwargs
                                    ) 
        
    elif hparams['OPTIMIZER_TYPE'] == 'rmsprop':
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    
    else:
        print(f"Warning: Optimizer type '{hparams['OPTIMIZER_TYPE']}' not recognized. Defaulting to Adam.")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(optimizer=optimizer,
                  loss=hparams['LOSS_FUNCTION'],
                  #loss_weights=None,
                  metrics=['accuracy'],
                  #weighted_metrics=None,
                  #run_eagerly=False,
                  #steps_per_execution=1,
                  #jit_compile='auto',
                  #auto_scale_loss=True
                  )

    return model 
    

def plot_training_charts(training_history, json_log_path, output_filename):
    """
    Saves the Keras training history to JSON and plots the loss and
    accuracy metrics as an interactive HTML chart. This version displays
    only curves and includes the best values in the legend.

    Args:
        training_history: A Keras History object from model.fit().
        json_log_path (str): Path to save the history log.
        output_filename (str): Path to save the interactive HTML chart.
    """
    history_dict = training_history.history
    serializable_history = {key: [float(value) for value in values] for key, values in history_dict.items()}

    # --- 1. Save the history dictionary to a JSON file ---
    print(f"Saving training history log to {json_log_path}...")
    try:
        with open(json_log_path, 'w') as f:
            json.dump(serializable_history, f, indent=4)
        print("History log saved successfully.")
    except IOError as e:
        print(f"Error saving history log: {e}")

    # --- 2. Create the interactive plot ---
    print(f"\nVisualizing training history and saving to {output_filename}...")
    
    if not history_dict or 'loss' not in history_dict or 'accuracy' not in history_dict:
        print("Warning: History is missing 'loss' or 'accuracy' keys. Cannot plot chart.")
        return

    fig = make_subplots(rows=1, cols=2, subplot_titles=('Model Loss', 'Model Accuracy'))
    epochs = list(range(1, len(history_dict['loss']) + 1))

    # --- Plot Loss (Training vs. Validation) ---
    min_loss = min(history_dict['loss'])
    fig.add_trace(go.Scatter(
        x=epochs, 
        y=history_dict['loss'], 
        name=f'Training Loss (Min: {min_loss:.4f})', 
        mode='lines'  # Changed from 'lines+markers' to 'lines'
    ), row=1, col=1)
    
    if 'val_loss' in history_dict:
        min_val_loss = min(history_dict['val_loss'])
        fig.add_trace(go.Scatter(
            x=epochs, 
            y=history_dict['val_loss'], 
            name=f'Validation Loss (Min: {min_val_loss:.4f})', 
            mode='lines'
        ), row=1, col=1)

    # --- Plot Accuracy (Training vs. Validation) ---
    max_accuracy = max(history_dict['accuracy'])
    fig.add_trace(go.Scatter(
        x=epochs, 
        y=history_dict['accuracy'], 
        name=f'Training Accuracy (Max: {max_accuracy:.4f})', 
        mode='lines'
    ), row=1, col=2)
    
    if 'val_accuracy' in history_dict:
        max_val_accuracy = max(history_dict['val_accuracy'])
        fig.add_trace(go.Scatter(
            x=epochs, 
            y=history_dict['val_accuracy'], 
            name=f'Validation Accuracy (Max: {max_val_accuracy:.4f})', 
            mode='lines'
        ), row=1, col=2)

    # --- Update layout, titles, and legend ---
    fig.update_layout(
        title_text="Model Training History",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy", row=1, col=2)

    # --- 3. Save the figure to an HTML file ---
    try:
        fig.write_html(output_filename)
        print(f"Interactive chart saved successfully to {output_filename}")
    except IOError as e:
        print(f"Error saving chart: {e}")

def save_predictions_to_csv(predictions, ids, output_path):
    """
    Saves the model's predictions to a CSV file in the required submission format.

    Args:
        predictions (np.ndarray): The output from the model.predict() method.
        ids (np.ndarray): The array of ids corresponding to the predictions.
        output_path (str): The file path where the submission CSV will be saved.
    """
    # Get the predicted label for each prediction
    predicted_labels = np.argmax(predictions, axis=1)

    # Create a pandas DataFrame with the specified column names
    submission_df = pd.DataFrame({
        'id': ids,
        'prediction': predicted_labels
    })

    # Save the DataFrame to a CSV file
    try:
        submission_df.to_csv(output_path, index=False)
        print(f"Successfully saved {len(predicted_labels)} predictions to {output_path}")
    except IOError as e:
        print(f"Error saving file: {e}")

if __name__ == '__main__':

    try:
        current_dir = os.getcwd()
        print(f"Current dir: {current_dir}")

        TRAIN_DATA_CSV_PATH = os.path.join(current_dir, "train.csv")
        TEST_DATA_CSV_PATH = os.path.join(current_dir, "test.csv")
        
        # Read the data from CSV files once
        data_train, _ = read_data_from_csv(TRAIN_DATA_CSV_PATH, is_training_data=True)
        features_test = read_data_from_csv(TEST_DATA_CSV_PATH, is_training_data=False)

        print_data_head(data_train)

        # Print the train data
        generate_sales_dashboard(data_train,  output_filename="ecuador_sales_dashboard.html")

        # A magnitude 7.8 earthquake struck Ecuador on April 16, 2016. People rallied in relief efforts donating water and other first need products which greatly affected supermarket sales for several weeks after the earthquake
        data_train_wo_earthquake = replace_yearly_data(
            sales_df=data_train, 
            start_date_str="2016-04-16", 
            length_days=30, 
            source_year=2017
        )
        events_data = [
            {'date': '2016-04-16', 'description': 'earthquake struck'},
        ]
        events_df = pd.DataFrame(events_data)
        generate_sales_dashboard(data_train_wo_earthquake, events_df=events_df,  output_filename="ecuador_sales_dashboard_wo_earthquake.html")

        families = data_train_wo_earthquake['family'].unique()
        print(families)

        grouped_by_family = group_sales_by_family(data_train_wo_earthquake)
        print(grouped_by_family[0].head(20))

        exit()

        #drop header
        data_train_wo_earthquake = data_train_wo_earthquake[1:]

        time_train, features_train, time_valid, features_valid = train_val_split(data_train_wo_earthquake['date'], data_train_wo_earthquake['sales'])

        train_dataset = windowed_dataset(features_train, window_size=hparams['WINDOW_SIZE'])

        #learning rate optimization
        lr_history = adjust_learning_rate(train_dataset)
        plt.semilogx(lr_history.history["learning_rate"], lr_history.history["loss"])

        uncompiled_model = create_uncompiled_model_wo_antioverfitting()
        uncompiled_model.summary()
    
        print(f"Training dataset contains {len(train_dataset_csv)} examples\n")
        print(f"Test dataset contains {len(test_dataset_raw)} examples\n")

        SHUFFLE_BUFFER_SIZE = 1000
        PREFETCH_BUFFER_SIZE = tf.data.AUTOTUNE
        train_dataset_final = train_dataset.cache().shuffle(SHUFFLE_BUFFER_SIZE).prefetch(PREFETCH_BUFFER_SIZE).batch(hparams['BATCH_SIZE'])
        validation_dataset_final = validation_dataset.cache().prefetch(PREFETCH_BUFFER_SIZE).batch(hparams['BATCH_SIZE'])

        print(f"Buffered {SHUFFLE_BUFFER_SIZE} elements for the training dataset.")

        print()

        print(f"There are {len(train_dataset_final)} batches for a total of {hparams['BATCH_SIZE']*len(train_dataset_final)} elements for training.\n")
        print(f"There are {len(validation_dataset_final)} batches for a total of {hparams['BATCH_SIZE']*len(validation_dataset_final)} elements for validation.\n")

        print()

        print(f"Create and compile model")
        nn_model = create_and_compile_model(
            hparams['DENSE_LAYERS'], 
            hparams['DENSE_UNITS_1'],
            hparams['DENSE_UNITS_2'], 
            hparams['LEARNING_RATE'],
            hparams['L2_REG_RATE'],
            hparams['DROPOUT']
        )
        nn_model.summary()

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',    # Monitor the validation loss
            #min_delta = 0,
            patience=hparams['EARLY_STOP_PATIENCE'],            # Stop if val_loss doesn't improve for 5 epochs
            verbose=1,
            #mode='auto',
            #baseline=None,
            restore_best_weights=True # Restore model weights from the epoch with the best val_loss
            #start_from_epoch=0
        )

        learning_rate_scheduler = tf.keras.callbacks.ReduceLROnPlateau(   monitor='val_accuracy',
                                                factor=hparams['REDUCE_LR_FACTOR'],
                                                patience=hparams['REDUCE_LR_PATIENCE'],
                                                verbose=1,
                                                #mode='auto',
                                                #min_delta=0.0001,
                                                #cooldown=0,
                                                min_lr=hparams['REDUCE_LR_MIN_LR'],
                                                #**kwargs
                                            )

        training_history = nn_model.fit(x=train_dataset_final,
                                        #y=None,
                                        #batch_size=None,
                                        epochs=hparams['EPOCHS'],
                                        #verbose='auto',
                                        callbacks=[early_stopping_callback, learning_rate_scheduler],
                                        #validation_split=0.0,
                                        validation_data=validation_dataset_final,
                                        #shuffle=True,
                                        #class_weight=None,
                                        #sample_weight=None,
                                        #initial_epoch=0,
                                        #steps_per_epoch=None,
                                        #validation_steps=None,
                                        #validation_batch_size=None,
                                        #validation_freq=1
                                        ) 
        
        print()

        history_log_path = os.path.join(current_dir, "training_history.json")
        loss_acc_chart_path = os.path.join(current_dir, "training_loss_acc_chart.html")
        plot_training_charts(training_history, history_log_path, loss_acc_chart_path)

        SAVED_MODEL_PATH = os.path.join(current_dir, "trained_model_complete.tf")
        nn_model.save(SAVED_MODEL_PATH, save_format='tf')
        print("\nModel saved to {SAVED_MODEL_PATH}")

        predictions = nn_model.predict(test_dataset_raw.batch(hparams['BATCH_SIZE']), #x
                                       #batch_size=None, 
                                       verbose=False, 
                                       #steps=None, 
                                       #callbacks=None
                                       )

        prediction_csv_path = os.path.join(current_dir, "submission.csv")
        save_predictions_to_csv(predictions, ids_test, prediction_csv_path)

        # Print the hyperparameter table
        print("-" * 50)
        print("Hyperparameters for this run:")
        for key, value in hparams.items():
            print(f"{key:<25}: {value}")
        print("-" * 50)

    except ValueError as e:
        print(f"\nError: {e}")