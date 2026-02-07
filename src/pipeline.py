from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from scipy.sparse import spmatrix

def run_pipeline(features_df, target)-> tuple:
    """
    Runs the feature extraction pipeline on the input DataFrame and target variable.
    
    Args
    ----------
    features_df
        A DataFrame containing the features extracted from the raw data

    target
        The target variable corresponding to the input features.
    
    Returns
    ----------
    tuple
        A tuple containing: 
        - X: A sparse matrix of shape (n_samples, n_features)
        - target: The input target variable, unchanged.
    """
    tfidf_title: TfidfVectorizer = TfidfVectorizer(
        ngram_range=(1,2),
        max_features=2000,
        min_df=2
    )

    tfidf_text: TfidfVectorizer = TfidfVectorizer(
        ngram_range=(1,2),
        max_features=5000,
        min_df=3
    )

    X_title: spmatrix = tfidf_title.fit_transform(features_df["clean_title"])
    X_text: spmatrix = tfidf_text.fit_transform(features_df["text_window"])

    tabular = features_df.drop(
        columns=["clean_title", "text_window"]
    ).values

    X = hstack([X_title, X_text, tabular])
    return X, target
