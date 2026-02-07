from sklearn.model_selection import StratifiedKFold, cross_val_score
from numpy import ndarray

def evaluate(model,
             X,
             y,
             scoring: str = "f1",
             n_splits: int = 5
             )-> tuple[float, list[float]]:
    """
    Evaluate a model using cross-validation. 

    Args
    ----------
    model
        A scikit-learn compatible model (with fit and predict methods)
    X
        Feature matrix (shape: (n_samples, n_features))
    y
        Target labels (shape: (n_samples,))
    scoring
        Scoring metric to use (default: "f1")
    n_splits
        Number of cross-validation splits (default: 5)

    Returns
    ----------
        Tuple containing the mean score and a list of scores for each fold.
    """
    cv: StratifiedKFold = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )
    scores: ndarray = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return scores.mean(), scores
