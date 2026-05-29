import pandas as pd
import numpy as np
import os
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from utils.log import Logger
from utils.commen import get_handle_train_data, get_handle_test_data, get_one_test_data
from config.config import data_path,model_save_path,results_path
from matplotlib import pyplot as plt
from sklearn.model_selection import GridSearchCV
import joblib

def train():
    logger = Logger(root_path='.', log_name='train').get_logger()
    logger.info("开始训练模型")
    train_data = get_handle_train_data(os.path.join(data_path, 'train.csv'))
    x_train = train_data.drop(['time', 'power_load'], axis=1)
    y_train = train_data['power_load']
    # GD = GridSearchCV(
    # estimator=XGBRegressor(
    #     objective='reg:squarederror',
    #     random_state=42,
    #     n_jobs=-1
    # ),
    # param_grid={
    #     # 只调最有效、最安全的3个参数
    #     'max_depth': [3, 4, 5],
    #     'learning_rate': [0.08, 0.1],
    #     'n_estimators': [150, 200]
    # },
    # cv=5,
    # scoring='r2',
    # n_jobs=-1
    # )
    # 最佳参数:  {'learning_rate': 0.08, 'max_depth': 3, 'n_estimators': 150}
    xgb = XGBRegressor(learning_rate=0.08, max_depth=3, n_estimators=150,random_state=42)
    xgb.fit(x_train, y_train)
    os.makedirs(model_save_path, exist_ok=True)
    joblib.dump(xgb, os.path.join(model_save_path, 'xgb_model.pkl'))
    logger.info("模型训练完成,保存模型到: {}".format(os.path.join(model_save_path, 'xgb_model.pkl')))

    y_pred = xgb.predict(x_train)
    data=pd.concat([train_data['time'], y_train, pd.Series(y_pred, name='predicted_power_load')], axis=1)

    os.makedirs(results_path, exist_ok=True)
    data.to_csv(os.path.join(results_path, 'train_predictions.csv'), index=False)
    logger.info("训练集预测结果保存到: {}".format(os.path.join(results_path, 'train_predictions.csv')))
    
if __name__ == "__main__":
    train()
    
