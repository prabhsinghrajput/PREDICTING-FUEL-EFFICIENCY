# ================================================
# PREDICT FUEL EFFICIENCY (MPG) USING TENSORFLOW
# ================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------
# LOAD THE DATA
# --------------------------------
dataset = pd.read_csv("auto.csv")

# Drop rows with missing values
dataset = dataset.replace("?", np.nan)
dataset = dataset.dropna()

# Convert numeric columns from object to float
numeric_columns = ['mpg', 'cylinders', 'displacement', 'horsepower',
                   'weight', 'acceleration', 'model year', 'origin']
dataset[numeric_columns] = dataset[numeric_columns].astype(float)

# Drop 'car name' (not useful for regression)
dataset = dataset.drop(columns=['car name'])

# --------------------------------
# ONE-HOT ENCODE 'origin'
# --------------------------------
origin = dataset.pop('origin')
dataset['USA'] = (origin == 1) * 1.0
dataset['Europe'] = (origin == 2) * 1.0
dataset['Japan'] = (origin == 3) * 1.0

# --------------------------------
# TRAIN / TEST SPLIT
# --------------------------------
train_dataset = dataset.sample(frac=0.8, random_state=0)
test_dataset = dataset.drop(train_dataset.index)

# --------------------------------
# SEPARATE LABELS (TARGET)
# --------------------------------
train_labels = train_dataset.pop('mpg')
test_labels = test_dataset.pop('mpg')

# --------------------------------
# NORMALIZE THE DATA
# --------------------------------
train_stats = train_dataset.describe().transpose()

def norm(x):
    return (x - train_stats['mean']) / train_stats['std']

normed_train_data = norm(train_dataset)
normed_test_data = norm(test_dataset)

# --------------------------------
# BUILD MODEL
# --------------------------------
def build_model():
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=[len(train_dataset.keys())]),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])

    optimizer = tf.keras.optimizers.RMSprop(0.001)

    model.compile(loss='mean_squared_error',
                  optimizer=optimizer,
                  metrics=['mean_absolute_error', 'mean_squared_error'])
    return model

model = build_model()
model.summary()

# --------------------------------
# EARLY STOPPING CALLBACK
# --------------------------------
class PrintDot(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs):
        if epoch % 100 == 0:
            print('')
        print('.', end='')

EPOCHS = 1000
early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

# --------------------------------
# TRAIN MODEL
# --------------------------------
history = model.fit(
    normed_train_data, train_labels,
    epochs=EPOCHS, validation_split=0.2, verbose=0,
    callbacks=[early_stop, PrintDot()]
)

# --------------------------------
# VISUALIZE TRAINING
# --------------------------------
def plot_history(history):
    hist = pd.DataFrame(history.history)
    hist['epoch'] = history.epoch

    plt.figure()
    plt.xlabel('Epoch')
    plt.ylabel('Mean Abs Error [MPG]')
    plt.plot(hist['epoch'], hist['mean_absolute_error'], label='Train Error')
    plt.plot(hist['epoch'], hist['val_mean_absolute_error'], label='Val Error')
    plt.ylim([0,5])
    plt.legend()

    plt.figure()
    plt.xlabel('Epoch')
    plt.ylabel('Mean Square Error [$MPG^2$]')
    plt.plot(hist['epoch'], hist['mean_squared_error'], label='Train Error')
    plt.plot(hist['epoch'], hist['val_mean_squared_error'], label='Val Error')
    plt.ylim([0,20])
    plt.legend()
    plt.show()

plot_history(history)

# --------------------------------
# EVALUATE ON TEST DATA
# --------------------------------
loss, mae, mse = model.evaluate(normed_test_data, test_labels, verbose=0)
print("\nTesting set Mean Abs Error: {:5.2f} MPG".format(mae))

# --------------------------------
# MAKE PREDICTIONS
# --------------------------------
test_predictions = model.predict(normed_test_data).flatten()

plt.figure()
plt.scatter(test_labels, test_predictions)
plt.xlabel('True Values [MPG]')
plt.ylabel('Predictions [MPG]')
plt.axis('equal')
plt.axis('square')
plt.plot([-100, 100], [-100, 100])
plt.show()
