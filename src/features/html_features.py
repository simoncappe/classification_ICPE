import re
from bs4 import BeautifulSoup

def html_to_text(html: str) -> str:
    """
    Extracts and cleans the text content from an HTML document by : 
    - Removing script, style, header, footer and nav tags
    - Extracting the text and normalizing whitespace
    - Converting to lowercase 

    Args
    ----------
    html
        The raw HTML content of the document

    Returns
    ----------
        The cleaned text content
    """
    soup: BeautifulSoup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "header", "footer", "nav"]):
        tag.decompose()

    text: str = soup.get_text(" ")
    text: str = " ".join(text.split())
    return text.lower()


ARTICLE_PATTERNS: list[str] = [
    r"article\s+1\b",
    r"article\s+premier\b",
    r"article\s+\d+(\.\d+)*"
]

def count_articles(text: str) -> int:
    """
    Counts the number of occurrences of legal articles referenced in the text by looking for patterns
    defined in the ARTICLE_PATTERNS list. 

    Args
    ----------
    text
        The text content to analyze

    Returns
    ----------
        An integer count of how many times legal articles are mentioned in the text
    """
    return sum(len(re.findall(p, text)) for p in ARTICLE_PATTERNS)


LEGAL_VERBS: dict[str, list[str]] = {
    "autorise": ["autorise", "autorisation"],
    "complete": ["complète", "complémentaire"],
    "modifie": ["modifie", "modification"],
    "prescrit": ["prescrit", "prescriptions"],
    "annexe": ["annexe"]
}

def verb_counts(text: str) -> dict:
    """
    Counts the occurence of specific legal verbs in the text to make it into a feature.
    
    Args
    ----------
    text 
        The text content to analyze

    Returns
    ----------
        A dictionnary with the verb categories as keys and their counts as values
    """
    return {
        f"v_{k}": sum(text.count(w) for w in words)
        for k, words in LEGAL_VERBS.items()
    }


def text_window(text: str, n=2000) -> str:
    """
    Extract a window of text that includes the first n characters and the first few 
    sentences that mention legal articles. 
    
    Args 
    ----------
    text
        The text content to extract the window from 
    n
        The number of characters to include in the initial window (default: 2000)
    
    Returns
    ----------
        A string containing the extracted window of text
    """
    intro: str = text[:n]
    idx: int = text.find("article")
    articles: str = text[idx:idx+n] if idx != -1 else ""
    return " ".join([intro, articles])
