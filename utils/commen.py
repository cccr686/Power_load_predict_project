import pandas as pd
from config.config import data_path
import os

def get_handle_train_data(file_path):
    data = pd.read_csv(file_path)
    data['time'] = pd.to_datetime(data['time'])
    #划分时间特征
    year = data['time'].dt.year
    month = data['time'].dt.month
    day = data['time'].dt.day
    hour = data['time'].dt.hour
    #提取滞后特征
    last_hour_load = data['power_load'].shift(1)
    yestday_load = data['power_load'].shift(24)
    #合并数据
    new_data = pd.concat([data['time'],year, month, day, hour], axis=1)
    new_data.columns = ['time', 'year', 'month', 'day', 'hour']
    new_data['power_load'] = data['power_load']
    new_data['last_hour_load'] = last_hour_load
    new_data['yesterday_load'] = yestday_load
    new_data = new_data.dropna()
    return new_data

def get_handle_test_data(file_path):
    data = pd.read_csv(file_path)
    data['time'] = pd.to_datetime(data['time'])
    #划分时间特征
    year = data['time'].dt.year
    month = data['time'].dt.month
    day = data['time'].dt.day
    hour = data['time'].dt.hour
    #合并数据
    new_data = pd.concat([data['time'],year, month, day, hour], axis=1)
    new_data.columns = ['time', 'year', 'month', 'day', 'hour']
    new_data["power_load"] = data["power_load"]
    return new_data

def get_one_test_data(one_row, train_data):
    last_hour_load = train_data['power_load'][one_row['time']== train_data['time'] + pd.Timedelta(hours=1)]
    yesterday_load = train_data['power_load'][one_row['time']== train_data['time'] + pd.Timedelta(hours=24)]
    new_data = one_row.copy()
    new_data['last_hour_load'] = last_hour_load.values[0] 
    new_data['yesterday_load'] = yesterday_load.values[0]
    return new_data
    


if __name__ == "__main__":
    train_data = get_handle_train_data(os.path.join(data_path, 'train.csv'))
    print(train_data)
    test_data = get_handle_test_data(os.path.join(data_path, 'test.csv'))
    print(test_data)
    one_test_data = get_one_test_data(test_data.iloc[0], train_data)
    print(one_test_data)
    if one_test_data["time"] not in train_data["time"].values:
        train_data = train_data._append(one_test_data, ignore_index=True)
    print(train_data)