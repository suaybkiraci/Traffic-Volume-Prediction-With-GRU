import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler # for scaling features
import joblib # for saving the scaler

df=pd.read_csv('Metro_Interstate_Traffic_Volume.csv')
df['date_time'] = pd.to_datetime(df['date_time'])
df.set_index('date_time', inplace=True)

# time-based features
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek # 0=monday, 1=tuesday ...
df['month'] = df.index.month # 1-12

# input and target values for use in modeling
features = ['temp', 'rain_1h', 'snow_1h', 'clouds_all','hour', 'day_of_week', 'month']  #input features
target = 'traffic_volume' # target variable

df= df[features + [target]].dropna() # drop rows with missing values and keep only relevant columns

#normalize 
scaler_X = MinMaxScaler() #for input
scaler_y = MinMaxScaler() #for target

X_scaled = scaler_X.fit_transform(df[features])
y_scaled = scaler_y.fit_transform(df[[target]])

# save the scalers for later use
joblib.dump(scaler_X, 'scaler_X.save')
joblib.dump(scaler_y, 'scaler_y.save')

# create sequences for time series modeling
def create_sequences(X, y, seq_length):
    X_seqs, y_seqs = [], []
    for i in range(len(X) - seq_length):
        X_seqs.append(X[i:i+seq_length])
        y_seqs.append(y[i+seq_length])
    return np.array(X_seqs), np.array(y_seqs)

SEQ_LEN=24
X_seqs, y_seqs = create_sequences(X_scaled, y_scaled, SEQ_LEN)

# train-test split
split_idx = int(0.8 * len(X_seqs))

X_train= X_seqs[:split_idx]
y_train= y_seqs[:split_idx]

X_test= X_seqs[split_idx:]
y_test= y_seqs[split_idx:]

np.save('X_train.npy', X_train)
np.save('y_train.npy', y_train)
np.save('X_test.npy', X_test)
np.save('y_test.npy', y_test)