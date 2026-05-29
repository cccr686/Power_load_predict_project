import os
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error,root_mean_squared_error
from config.config import results_path

def save_score_results(data_path):
    train_predictions = pd.read_csv(os.path.join(data_path, 'train_predictions.csv')).dropna()
    test_predictions = pd.read_csv(os.path.join(data_path, 'test_predictions.csv')).dropna()

    train_mse = mean_squared_error(train_predictions['power_load'], train_predictions['predicted_power_load'])
    train_r2 = r2_score(train_predictions['power_load'], train_predictions['predicted_power_load'])
    train_mae = mean_absolute_error(train_predictions['power_load'], train_predictions['predicted_power_load'])
    train_rmse = root_mean_squared_error(train_predictions['power_load'], train_predictions['predicted_power_load'])

    test_mse = mean_squared_error(test_predictions['power_load'], test_predictions['predicted_power_load'])
    test_r2 = r2_score(test_predictions['power_load'], test_predictions['predicted_power_load'])
    test_mae = mean_absolute_error(test_predictions['power_load'], test_predictions['predicted_power_load'])
    test_rmse = root_mean_squared_error(test_predictions['power_load'], test_predictions['predicted_power_load'])

    score_data = pd.DataFrame({
        'dataset': ['train', 'test'],
        'mse': [train_mse, test_mse],
        'rmse': [train_rmse, test_rmse],
        'mae': [train_mae, test_mae],
        'r2': [train_r2, test_r2]
    })
    score_data.to_csv(os.path.join(results_path, 'score_results.csv'), index=False)

if __name__ == "__main__":
    save_score_results(results_path)