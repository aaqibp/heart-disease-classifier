import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
df = pd.read_csv('/content/drive/MyDrive/heart.csv')

#data exploration
df.head()
df.describe()
sns.distplot(df['age']);

sns.distplot(df['sex']);

sns.distplot(df['cp']);

sns.distplot(df['trestbps']);

sns.distplot(df['chol']);

sns.distplot(df['fbs']);

sns.distplot(df['restecg']);

sns.distplot(df['exang']);

sns.distplot(df['oldpeak']);

sns.distplot(df['slope']);

sns.distplot(df['ca']);

sns.distplot(df['thal']);

sns.distplot(df['target']);

matrix = df.corr()
print(matrix)

#detect duplicate rows
df.duplicated().sum()

#check for any null values
df.info()

#drop uninformative features
df = df.drop(columns=['chol','fbs','restecg','trestbps'])

#drop duplicate rows
df = df.drop_duplicates()
df.duplicated().sum()

#one-hot-encoding for nominal attributes
df = pd.get_dummies(df, columns = ['thal','slope','cp'])

#Separate dimensions and target attribute
df_target = df['target']
df = df.drop(columns=['target'])

#Scale features and split into train and test set
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(df, df_target, test_size=0.30, train_size = 0.70, random_state=0)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#confirming 70 to 30 split
print(len(X_train))
print(len(X_test))
print(len(Y_train))
print(len(Y_test))

#Import tensorflow for modeling
import tensorflow as tf

#Model 1
tf.random.set_seed(0)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='sigmoid'),
    tf.keras.layers.Dense(128, activation='sigmoid'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.Adam(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)])

history1 = model.fit(X_train, Y_train, epochs=10, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history1.history['accuracy'])
plt.plot(history1.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history1.history['loss'])
plt.plot(history1.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig

#Model 2
tf.random.set_seed(0)
model2 = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='sigmoid'),
    tf.keras.layers.Dense(128, activation='sigmoid'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model2.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.Adam(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)])

history2 = model2.fit(X_train, Y_train, epochs=100, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history2.history['accuracy'])
plt.plot(history2.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history2.history['loss'])
plt.plot(history2.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig

#Model 3
tf.random.set_seed(0)
model3 = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='sigmoid'),
    tf.keras.layers.Dense(256, activation='sigmoid'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model3.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.Adam(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)])

history3 = model3.fit(X_train, Y_train, epochs=10, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history3.history['accuracy'])
plt.plot(history3.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history3.history['loss'])
plt.plot(history3.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig

#Model 4
tf.random.set_seed(0)
model4 = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='sigmoid'),
    tf.keras.layers.Dense(256, activation='sigmoid'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model4.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.Adam(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)])

history4 = model4.fit(X_train, Y_train, epochs=100, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history4.history['accuracy'])
plt.plot(history4.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history4.history['loss'])
plt.plot(history4.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig

#Model 5
tf.random.set_seed(0)
model5 = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='ReLU'),
    tf.keras.layers.Dense(256, activation='ReLU'),
    tf.keras.layers.Dense(1, activation='ReLU')
])
model5.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.SGD(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)])

history5 = model5.fit(X_train, Y_train, epochs=10, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history5.history['accuracy'])
plt.plot(history5.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history5.history['loss'])
plt.plot(history5.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig

#Model 6
tf.random.set_seed(0)
model6 = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='ReLU'),
    tf.keras.layers.Dense(256, activation='ReLU'),
    tf.keras.layers.Dense(1, activation='ReLU')
])
model6.compile(
    loss=tf.keras.losses.binary_crossentropy,
    optimizer=tf.keras.optimizers.SGD(lr=0.10),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='roc',)]
)
history6 = model6.fit(X_train, Y_train, epochs=100, validation_data =(X_test, Y_test))
fig=plt.figure()
plt.subplot(2,1,1)
plt.plot(history6.history['accuracy'])
plt.plot(history6.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='lower right')
plt.subplot(2,1,2)
plt.plot(history6.history['loss'])
plt.plot(history6.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','test'], loc='upper right')
plt.tight_layout()
fig