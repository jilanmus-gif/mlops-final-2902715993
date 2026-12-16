
import pandas as pd
import pytest

from sklearn.metrics import f1_score
from train import load_data, train_model


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def trained_model(data):

    X_train, X_test, y_train, y_test = data

    model = train_model(X_train, y_train)

    predictions = model.predict(X_test)

    return X_train, X_test, y_train, y_test, predictions


def test_data_has_five_features_and_10000_rows(data):

    X_train, X_test, y_train, y_test = data

    assert X_train.shape[1] == 5
    assert X_test.shape[1] == 5

    assert len(X_train) + len(X_test) == 10000


def test_data_has_no_missing_values(data):

    X_train, X_test, y_train, y_test = data

    X = pd.concat([X_train, X_test])
    y = pd.concat([y_train, y_test])

    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_predictions_length_and_values(trained_model):

    X_train, X_test, y_train, y_test, predictions = trained_model

    assert len(predictions) == len(X_test)

    assert set(predictions).issubset({0, 1})


def test_f1_score_at_least_070(trained_model):

    X_train, X_test, y_train, y_test, predictions = trained_model

    score = f1_score(y_test, predictions)

    assert score >= 0.70
