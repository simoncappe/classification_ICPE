import pandas as pd
from .title_features import clean_title, keyword_features
from .html_features import (
    html_to_text, count_articles, verb_counts, text_window
)

def build_features(df: pd.DataFrame, html_loader: callable) -> pd.DataFrame:
    """
    Builds a feature DataFrame from the input DataFrame and an HTML loader function.

    Args
    ----------
    df
        Input DataFrame containing at least a "Nom fichier" column. 
    
    html_loader
        A function that takes a dataframe row and returns the corresponding HTML content as a string. 

    Returns
    ----------
    pd.DataFrame
        A dataframe where each row corresponds to the features extracted from the input DataFrame. The features include:
        - "clean_title": The cleaned title extracted from the "Nom fichier" column.
        - "text_window": A window of text extracted from the HTML content.
        - "n_articles": The number of articles counte in the HTML content.
        - Additional keyword features extracted from the title. 
        - Verb counts extracted from the HTML content.
    """
    rows: list[dict] = []

    for _, row in df.iterrows():
        title: str = clean_title(row["Nom fichier"])
        html: str = html_loader(row)
        text: str = html_to_text(html)

        feats: dict[str, any] = {
            "clean_title": title,
            "text_window": text_window(text),
            "n_articles": count_articles(text),
        }

        feats.update(keyword_features(title))
        feats.update(verb_counts(text))

        rows.append(feats)

    return pd.DataFrame(rows)
