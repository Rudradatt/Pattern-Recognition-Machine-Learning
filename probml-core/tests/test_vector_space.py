import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from probml.classifiers.naive_bayes import MultinomialNaiveBayes, GaussianNaiveBayes


def text_data():
    X = [
        ["free", "money", "now"],
        ["free", "offer", "now"],
        ["meeting", "schedule", "today"],
        ["meeting", "project", "today"]
    ]
    y = ["spam", "spam", "not_spam", "not_spam"]
    return X, y


def test_multinomial_fit():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert "free" in model.vocab
    assert "meeting" in model.vocab
    assert model.class_priors["spam"] == 0.5
    assert model.class_priors["not_spam"] == 0.5


def test_laplace_smoothing():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert np.exp(model._log_likelihood("free", "spam")) == pytest.approx(3 / 14)


def test_lidstone_smoothing():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="lidstone", alpha=0.5).fit(X, y)
    assert np.exp(model._log_likelihood("free", "spam")) == pytest.approx(2.5 / 10)


def test_unseen_word_is_ignored():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert model.predict_log_proba(["free"]) == model.predict_log_proba(["free", "unknownword"])


def test_text_prediction():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert model.predict(["free", "money"]) == "spam"


def test_invalid_smoothing():
    with pytest.raises(ValueError):
        MultinomialNaiveBayes(smoothing="unknown")


def test_gaussian_nb_matches_sklearn():
    X = np.array([
        [1.0, 2.0], [1.2, 1.8], [0.8, 2.2],
        [2.0, 3.0], [2.2, 2.8], [1.8, 3.2],
        [5.0, 6.0], [5.2, 5.8], [4.8, 6.2],
        [6.0, 7.0], [6.2, 6.8], [5.8, 7.2]
    ])
    y = np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "D"])

    ours = GaussianNaiveBayes().fit(X, y)
    sklearn_model = GaussianNB().fit(X, y)

    our_predictions = np.array([ours.predict(row) for row in X])
    sklearn_predictions = sklearn_model.predict(X)
    assert np.array_equal(our_predictions, sklearn_predictions)


def test_gaussian_nb_prediction():
    X = np.array([[1.0, 2.0], [1.2, 1.8], [0.8, 2.2],
                  [2.0, 3.0], [2.2, 2.8], [1.8, 3.2]])
    y = np.array(["A", "A", "A", "B", "B", "B"])
    model = GaussianNaiveBayes().fit(X, y)
    assert model.predict(np.array([2.1, 3.1])) == "B"
