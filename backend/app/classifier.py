"""TF-IDF multi-model classifier (Logistic Regression, Linear SVM, Naive Bayes) for arXiv categories."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .papers_data import PaperRecord


@dataclass(frozen=True)
class CategoryPrediction:
    predicted_category: str
    confidence: float
    scores: list[dict[str, float | str]]


class CategoryClassifier:
    """Predict primary arXiv subject category from paper title and abstract."""

    def __init__(self) -> None:
        self._vectorizer = self._make_vectorizer()
        self._model: object = LogisticRegression(max_iter=1000, class_weight="balanced")
        self._model_name = "Logistic Regression"
        self._fitted = False
        self._classes: list[str] = []

    @staticmethod
    def _make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            stop_words="english",
            sublinear_tf=True,
        )

    @staticmethod
    def _build_candidates(min_class_count: int) -> dict[str, object]:
        candidates: dict[str, object] = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        }
        if min_class_count >= 2:
            svm_cv = min(3, min_class_count)
            candidates["Linear SVM"] = CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", random_state=42), cv=svm_cv
            )
        return candidates

    def fit(self, papers: list[PaperRecord], model_name: str | None = None) -> None:
        texts = [f"{p.title}. {p.abstract}" for p in papers]
        labels = [p.primary_category for p in papers]
        unique_labels = set(labels)
        if len(unique_labels) < 2:
            self._fitted = False
            return
        min_class_count = min(labels.count(c) for c in unique_labels)
        candidates = self._build_candidates(min_class_count)
        chosen = model_name if model_name in candidates else "Logistic Regression"
        self._model_name = chosen
        self._model = candidates[chosen]
        self._vectorizer = self._make_vectorizer()
        x = self._vectorizer.fit_transform(texts)
        self._model.fit(x, labels)  # type: ignore[union-attr]
        self._classes = [str(c) for c in self._model.classes_]  # type: ignore[union-attr]
        self._fitted = True

    def predict(self, title: str, abstract: str) -> CategoryPrediction:
        if not self._fitted:
            raise RuntimeError("Classifier is not fitted")
        text = f"{title.strip()}. {abstract.strip()}"
        x = self._vectorizer.transform([text])
        probs = self._model.predict_proba(x)[0]  # type: ignore[union-attr]
        ranked = sorted(
            zip(self._classes, probs, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        best_cat, best_prob = ranked[0]
        return CategoryPrediction(
            predicted_category=best_cat,
            confidence=round(float(best_prob), 4),
            scores=[{"category": cat, "probability": round(float(prob), 4)} for cat, prob in ranked],
        )

    def evaluate_cv(self, papers: list[PaperRecord], n_splits: int = 5) -> dict[str, object]:
        """Compare Logistic Regression, Linear SVM, and Multinomial Naive Bayes via leak-free stratified CV.

        The TF-IDF vectorizer is inside the pipeline so it is re-fitted on each training fold only.
        """
        texts = [f"{p.title}. {p.abstract}" for p in papers]
        labels = [p.primary_category for p in papers]
        counts = {c: labels.count(c) for c in set(labels)}
        min_class_count = min(counts.values())
        folds = max(2, min(n_splits, min_class_count))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

        comparison: dict[str, dict[str, float]] = {}
        best_name = "Logistic Regression"
        best_f1 = -1.0
        best_acc = 0.0

        for name, clf in self._build_candidates(min_class_count).items():
            pipeline = Pipeline([("tfidf", self._make_vectorizer()), ("clf", clf)])
            preds = cross_val_predict(pipeline, texts, labels, cv=cv)
            acc = round(float(accuracy_score(labels, preds)), 4)
            macro_f1 = round(float(f1_score(labels, preds, average="macro")), 4)
            comparison[name] = {"accuracy": acc, "macro_f1": macro_f1}
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_acc = acc
                best_name = name

        return {
            "accuracy": best_acc,
            "macro_f1": best_f1,
            "best_model": best_name,
            "model_comparison": comparison,
            "n_splits": folds,
            "n_papers": len(papers),
            "classes": sorted(set(labels)),
        }
