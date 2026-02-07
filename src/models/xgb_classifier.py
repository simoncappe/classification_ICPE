from xgboost import XGBClassifier

def make_model(
        n_estimators: int = 200,
        max_depth: int = None,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        objective : str = "binary:logistic",
        eval_metric: str = "logloss",
        n_jobs: int = -1,
        average: str = "binary",
        random_state: int = 42 ):
    """
    Creates an XGBoost classifier with the specified hyperparameters.

    Args
    ----------
    n_estimators
        The number of boosting rounds (default : 200)
    max_depth
        The maximum depth of a tree (default : No limit)
    learning_rate
        The learning rate in the gradient descent process (default : 0.03)
    subsample
        The fraction of samples to be used for fitting the individual base learners (default : 0.8)
    colsample_bytree
        The fraction of features to be used for fitting the individual base learners (default : 0.8)
    objective
        The learning task and the corresponding learning objectives (default : "binary:logistic")
    eval_metric
        The metric to be used for validation data (default: "logloss")
    n_jobs
        The number of parallel threads to use for running XGBoost (default: all available)
    average
        The type of averaging performed on the data (default: "binary")
    random_state
        The random seed for reproducibility (default: 42)
    
    Returns
    ----------
        An instance of XGBClassifier with the specified hyperparameters. 
    """
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective=objective,
        eval_metric=eval_metric,
        average = average,
        n_jobs=n_jobs,
        random_state=random_state,
    )
