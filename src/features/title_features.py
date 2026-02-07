import re

def clean_title(title: str) -> str:
    """
    Clean and normalize the title of a document by : 
    - Convert to lowercase
    - Replaces underscores with spaces
    - Remove file extensions like .pdf 
    - Remove particular date formats
    - Remove numbers (document, law, ...)
    - Replace common abbreviations to lighten the vocabulary size 
    
    Args
    ----------
    title 
        The original title of the document 

    
    Returns
    ----------
        The cleaned title to vectorize and extract features from
    """
    title: str = title.lower()
    title: str = title.replace("_", " ")
    title: str = re.sub(r"\.pdf$", "", title)
    title: str = re.sub(r"\d{4}-\d{2}-\d{2}", " ", title)
    title: str = re.sub(r"\d+", " ", title)
    title: str = re.sub(r"\s+", " ", title)
    title: str = re.sub(r"apc", "arrêté préfectoral complémentaire", title)
    title: str = re.sub(r"ap", "arrêté préfectoral", title)
    return title.strip()


KEYWORDS: list[str] = [
    "autorisation",
     "complémentaire", "apc",
    "annexe", "prescriptions", "modification"
]

def keyword_features(text: str) -> dict:
    """
    Counts the occurence of specific keywords in the title to make it into a feature vector 

    Args
    ----------
    text
        The title to extract the features from

    Returns
    ----------
        A dictionnary with the keywords as keys and their occurence as values
    """
    return {f"kw_{kw}": int(kw in text) for kw in KEYWORDS}
