
import os
import numpy as np
import pandas as pd

DATA_FRAME = pd.read_csv('') #data
DATA_FRAME

DATA_FRAME.drop(['Unnamed: 0.1', 'Unnamed: 0'], inplace=True, axis=1)
DATA_FRAME

df = DATA_FRAME.set_index(['Year', 'Area'])

years = DATA_FRAME.Year.unique()

inputs = np.zeros((3179, 4, 2))
outputs = []
index = 0
for year in years:
  areas = list(set([ilvl[1] for ilvl in df.query('Year == {}'.format(year)).index.values]))
  for area in areas:
    values = df.query('Year == {} and Area == {}'.format(year, area)).values
    if values.shape == (4, 3):
      inputs[index, :, :] = values[:, :-1]
      outputs.append(np.mean(values, axis=0)[-1])
      index += 1

outputs = np.array(outputs).reshape((-1, 1))
inputs = inputs.reshape((-1, inputs.shape[1], inputs.shape[2], 1))

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(inputs, outputs, test_size=0.3)
print(X_train.shape, X_test.shape, Y_train.shape, Y_test.shape)



import tensorflow as tf
from alibi.explainers import IntegratedGradients

model = tf.keras.models.load_model("")  #model

ig  = IntegratedGradients(model,
                          layer = None,
                          target_fn = None,
                          method="gausslegendre",
                          n_steps=50)

predictions = model.predict(X_train)
explanation = ig.explain(X_train, 
                         baselines=None,
                         target=None)

explanation.meta

explanation.data.keys()

attrs = explanation.attributions[0]

attrs

attrs = attrs.reshape((-1, attrs.shape[1], attrs.shape[2]))

attrs

attrs = attrs.reshape((attrs.shape[0]*attrs.shape[1], attrs.shape[2]))

Y_train.shape

Y_train = np.repeat(Y_train, 4).reshape((-1, 1))

final = np.concatenate((attrs, Y_train), axis = 1)

np.savetxt("igdata.csv", final, delimiter=",")