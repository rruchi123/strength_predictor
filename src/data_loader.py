import pandas as pd


def load_data():
    path = "data/raw/INTERNSHIP DATA.xlsx"
    df = pd.read_excel(path)

    print(df.head())
    print(df.info())

    return df