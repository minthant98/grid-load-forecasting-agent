import pandas as pd

TRAIN_END = '2016-12-31 23:00:00'
VAL_END   = '2017-12-31 23:00:00'


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological train/validation/test split.
    Train: 2002-2016
    Val:   2017
    Test:  2018
    """
    train = df[df.index <= TRAIN_END]
    val   = df[(df.index > TRAIN_END) & (df.index <= VAL_END)]
    test  = df[df.index > VAL_END]

    return train, val, test