from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import ExtraTreesRegressor

from sklearn.svm import SVR

from xgboost import XGBRegressor


def get_models():

    models = {

        "Linear Regression":
            LinearRegression(),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=200,
                random_state=42
            ),

        "Gradient Boosting":
            GradientBoostingRegressor(
                random_state=42
            ),

        "Extra Trees":
            ExtraTreesRegressor(
                n_estimators=200,
                random_state=42
            ),

        "SVR":
            SVR(kernel='rbf'),

        "XGBoost":
            XGBRegressor(
                random_state=42
            )
    }

    return models