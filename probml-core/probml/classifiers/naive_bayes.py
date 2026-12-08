
import numpy as np
from collections import Counter, defaultdict
from probml.probability.distributions import Gaussian


class MultinomialNaiveBayes:
    """Naive Bayes classifier for text and categorical word-count data."""

    def __init__(self, smoothing="lidstone", alpha=1.0):
        if smoothing not in ("none", "laplace", "lidstone"):
            raise ValueError(
                "smoothing must be 'none', 'laplace', or 'lidstone'."
            )

        if alpha <= 0:
            raise ValueError("alpha must be greater than zero.")

        self.smoothing = smoothing

        if smoothing == "none":
            self.alpha = 0.0
        elif smoothing == "laplace":
            self.alpha = 1.0
        else:
            self.alpha = float(alpha)

        self.vocab = set()
        self.classes = []
        self.class_priors = {}
        self.word_counts = {}
        self.class_totals = {}
        self.is_fitted = False

    def fit(self, X: list[list[str]], y: list[str]):
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must have the same non-zero length.")

        if any(not isinstance(doc, (list, tuple)) for doc in X):
            raise ValueError("Each document must be a list or tuple of words.")

        self.classes = list(dict.fromkeys(y))

        self.vocab = {
            word
            for doc in X
            for word in doc
        }

        if not self.vocab:
            raise ValueError("Training documents must contain words.")

        self.class_priors = {}
        self.word_counts = {}
        self.class_totals = {}

        for cls in self.classes:
            documents = [
                doc for doc, label in zip(X, y)
                if label == cls
            ]

            self.class_priors[cls] = len(documents) / len(y)

            counts = Counter(
                word
                for doc in documents
                for word in doc
            )

            self.word_counts[cls] = dict(counts)
            self.class_totals[cls] = sum(counts.values())

        self.is_fitted = True

        return self

    def _log_likelihood(self, word: str, cls: str) -> float:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before prediction.")

        if word not in self.vocab:
            return 0.0

        count = self.word_counts[cls].get(word, 0)
        total = self.class_totals[cls]
        vocabulary_size = len(self.vocab)

        numerator = count + self.alpha
        denominator = total + vocabulary_size * self.alpha

        if numerator == 0 or denominator == 0:
            return -np.inf

        return float(np.log(numerator / denominator))

    def predict_log_proba(self, doc: list[str]) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before prediction.")

        scores = {}

        for cls in self.classes:
            score = np.log(self.class_priors[cls])

            for word in doc:
                score += self._log_likelihood(word, cls)

            scores[cls] = float(score)

        return scores

    def predict_joint_proba(self, doc: list[str]) -> dict[str, float]:
        """Return unnormalized P(class) * P(document | class)."""

        log_scores = self.predict_log_proba(doc)

        return {
            cls: float(np.exp(score))
            for cls, score in log_scores.items()
        }

    def predict(self, doc: list[str]) -> str:
        scores = self.predict_log_proba(doc)

        return max(scores, key=scores.get)


class GaussianNaiveBayes:
    """Naive Bayes classifier for continuous numerical features."""

    def __init__(self, var_smoothing=1e-9):
        if var_smoothing < 0:
            raise ValueError("var_smoothing cannot be negative.")

        self.var_smoothing = var_smoothing
        self.classes = []
        self.class_priors = {}
        self.gaussians = {}
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("X must be 2D and y must be 1D.")

        if X.shape[0] == 0 or X.shape[0] != len(y):
            raise ValueError("X and y must have matching non-zero samples.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        self.classes = np.unique(y)

        global_variance = np.var(X, axis=0)
        variance_floor = self.var_smoothing * np.max(global_variance)

        self.class_priors = {}
        self.gaussians = {}

        for cls in self.classes:
            class_data = X[y == cls]

            self.class_priors[cls] = len(class_data) / len(y)

            feature_models = []

            for feature_index in range(X.shape[1]):
                feature_data = class_data[:, feature_index]

                gaussian = Gaussian.fit_mle(feature_data)

                gaussian.sigma2 = max(
                    gaussian.sigma2,
                    variance_floor,
                    1e-12
                )

                feature_models.append(gaussian)

            self.gaussians[cls] = feature_models

        self.is_fitted = True

        return self

    def predict_log_proba(self, x: np.ndarray) -> dict:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before prediction.")

        x = np.asarray(x, dtype=float)

        if x.ndim != 1:
            raise ValueError("Input sample must be one-dimensional.")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input sample must contain finite values.")

        scores = {}

        for cls in self.classes:
            score = np.log(self.class_priors[cls])

            for i, gaussian in enumerate(self.gaussians[cls]):
                mu = gaussian.mu
                sigma2 = gaussian.sigma2

                log_pdf = (
                    -0.5 * np.log(2 * np.pi * sigma2)
                    - ((x[i] - mu) ** 2) / (2 * sigma2)
                )

                score += log_pdf

            scores[cls] = float(score)

        return scores

    def predict(self, x: np.ndarray):
        scores = self.predict_log_proba(x)

        return max(scores, key=scores.get)


if __name__ == "__main__":
    from sklearn.naive_bayes import GaussianNB

    print("NAIVE BAYES CLASSIFIERS")

    
    # TEST 1: MULTINOMIAL NAIVE BAYES
    

    print("1. MULTINOMIAL NAIVE BAYES")

    X_text = [
        ["free", "money", "now"],
        ["free", "offer", "now"],
        ["meeting", "schedule", "today"],
        ["meeting", "project", "today"]
    ]

    y_text = [
        "spam",
        "spam",
        "not_spam",
        "not_spam"
    ]

    model = MultinomialNaiveBayes(
        smoothing="laplace"
    )

    model.fit(X_text, y_text)

    test_doc = ["free", "meeting"]

    print("Vocabulary:", sorted(model.vocab))
    print("Class priors:", model.class_priors)
    print("Word counts:", model.word_counts)
    print("Class totals:", model.class_totals)

    print("\nDocument:", test_doc)

    print("Log scores:", model.predict_log_proba(test_doc))
    print("Joint probabilities:", model.predict_joint_proba(test_doc))
    print("Predicted class:", model.predict(test_doc))

    
    # TEST 2: LIDSTONE SMOOTHING
    

    print("\n2. LIDSTONE SMOOTHING (alpha=0.5)")

    lidstone_model = MultinomialNaiveBayes(
        smoothing="lidstone",
        alpha=0.5
    )

    lidstone_model.fit(X_text, y_text)

    print(
        "Joint probabilities:",
        lidstone_model.predict_joint_proba(test_doc)
    )

    print(
        "Log scores:",
        lidstone_model.predict_log_proba(test_doc)
    )

    print(
        "Predicted class:",
        lidstone_model.predict(test_doc)
    )

    
    # TEST 3: UNSEEN WORD HANDLING
    

    print("\n3. UNSEEN WORD HANDLING")

    unseen_doc = ["free", "unknownword"]

    print("Document:", unseen_doc)
    print("Log scores:", model.predict_log_proba(unseen_doc))
    print("Prediction:", model.predict(unseen_doc))

    
    # TEST 4: GAUSSIAN NAIVE BAYES
    

    print("\n4. GAUSSIAN NAIVE BAYES")

    X_numeric = np.array([
        [1.0, 2.0],
        [1.2, 1.8],
        [0.8, 2.2],
        [2.0, 3.0],
        [2.2, 2.8],
        [1.8, 3.2],
        [5.0, 6.0],
        [5.2, 5.8],
        [4.8, 6.2],
        [6.0, 7.0],
        [6.2, 6.8],
        [5.8, 7.2]
    ])

    y_numeric = np.array([
        "A", "A", "A",
        "B", "B", "B",
        "C", "C", "C",
        "D", "D", "D"
    ])

    gaussian_model = GaussianNaiveBayes()

    gaussian_model.fit(X_numeric, y_numeric)

    test_sample = np.array([2.1, 3.1])

    print("Test sample:", test_sample)
    print("Class priors:", gaussian_model.class_priors)

    print(
        "Log scores:",
        gaussian_model.predict_log_proba(test_sample)
    )

    print(
        "Predicted class:",
        gaussian_model.predict(test_sample)
    )

   
    # TEST 5: SCIKIT-LEARN COMPARISON

    print("\n5. SCIKIT-LEARN COMPARISON")

    sklearn_model = GaussianNB()
    sklearn_model.fit(X_numeric, y_numeric)

    # Predict each sample individually
    our_predictions = np.array([
        gaussian_model.predict(row)
        for row in X_numeric
    ])

    sklearn_predictions = sklearn_model.predict(X_numeric)

    print("Actual labels:     ", y_numeric)
    print("Our predictions:   ", our_predictions)
    print("Sklearn predictions:", sklearn_predictions)

    print(
        "Predictions match:",
        np.array_equal(our_predictions, sklearn_predictions)
    )

    print(
        "Our accuracy:",
        np.mean(our_predictions == y_numeric)
    )

    print(
        "Sklearn accuracy:",
        np.mean(sklearn_predictions == y_numeric)
    )

    
    # TEST 6: NUMERICAL STABILITY
    

    print("\n6. LOG-SPACE NUMERICAL STABILITY")

    long_document = ["free"] * 1000 + ["money"] * 1000

    print(
        "Log scores:",
        model.predict_log_proba(long_document)
    )

    print(
        "Predicted class:",
        model.predict(long_document)
    )

    print("EXECUTION COMPLETED")
