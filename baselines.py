"""Two cheap baselines: the most common label, and TF-IDF with logistic regression."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


def most_common(train_texts: list[str], train_labels: list[int]) -> DummyClassifier:
    """Always predicts the most common training label."""
    return DummyClassifier(strategy="most_frequent").fit(train_texts, train_labels)


def tfidf(train_texts: list[str], train_labels: list[int]) -> Pipeline:
    """Word and word-pair weights, then a logistic regression. Training rows only."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=1000),
    )
    return model.fit(train_texts, train_labels)
