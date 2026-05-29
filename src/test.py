import joblib
import os
import pandas as pd
from utils.commen import get_handle_test_data, get_one_test_data, get_handle_train_data
from config.config import data_path, model_save_path,results_path
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error,root_mean_squared_error
from matplotlib import pyplot as plt
from utils.log import Logger

def test():
    logger = Logger(root_path='.', log_name='test').get_logger()
    logger.info("开始测试模型")
    train_data = get_handle_train_data(os.path.join(data_path, 'train.csv'))
    test_data = get_handle_test_data(os.path.join(data_path, 'test.csv'))
    model = joblib.load(os.path.join(model_save_path, 'xgb_model.pkl'))
    power_load_predictions = []
    for i in range(len(test_data)):
        one_row = test_data.iloc[i]
        one_test_data = get_one_test_data(one_row, train_data)
        x_test = one_test_data.drop(['time', 'power_load']).values.reshape(1, -1)
        y_pred = model.predict(x_test)
        power_load_predictions.append(y_pred[0])
        if one_test_data["time"] not in train_data["time"].values:
            train_data = train_data._append(one_test_data, ignore_index=True)
    logger.info("模型测试完成")

    data = pd.concat([test_data['time'], test_data['power_load'], pd.Series(power_load_predictions, name='predicted_power_load')], axis=1)
    os.makedirs(results_path, exist_ok=True)
    data.to_csv(os.path.join(results_path, 'test_predictions.csv'), index=False)
    logger.info("测试集预测结果保存到: {}".format(os.path.join(results_path, 'test_predictions.csv')))

if __name__ == "__main__":
    test()