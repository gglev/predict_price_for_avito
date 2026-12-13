"""Nonlinear alternative for short messages and structured features."""
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2


class Boost:
    def __init__(self, seed):
        self.encoder = DictVectorizer()
        self.grams = CountVectorizer(analyzer="char", ngram_range=(2, 4), min_df=50, binary=True)
        self.selector = SelectKBest(chi2, k=270)
        self.model = HistGradientBoostingClassifier(
            max_iter=145, max_leaf_nodes=15, min_samples_leaf=18,
            l2_regularization=1.5, random_state=seed, early_stopping=False
        )

    def matrix(self, rows, fit=False):
        method = "fit_transform" if fit else "transform"
        metadata = getattr(self.encoder, method)([r.features for r in rows])
        text = getattr(self.grams, method)([r.context for r in rows])
        return hstack([metadata, text], format="csr")

    def fit(self, rows, labels):
        # Fit chi-square selection inside each training fold before densifying.
        matrix = self.matrix(rows, fit=True)
        selected = self.selector.fit_transform(matrix, labels)
        self.model.fit(selected.toarray(), labels)

    def predict(self, rows):
        selected = self.selector.transform(self.matrix(rows))
        return self.model.predict_proba(selected.toarray())[:, 1]
