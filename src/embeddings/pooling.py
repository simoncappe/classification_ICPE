import torch

def cls_pooling(hidden_states: torch.Tensor)->torch.Tensor:
    """
    CLS pooling: take the first token ([CLS]) representation as the sentence embdedding.

    Args
    ----------
    hidden_states 
        Torch tensor of size (batch, seq_len, hidden_dim)
    
        
    Returns
    ----------
        CLS token representation of size (batch, hidden_dim)
    """
    return hidden_states[:, 0, :]


def mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor)->torch.Tensor:

    """
    Perform mean pooling, taking into account the attention mask to ignore padding tokens.

    Args
    ----------
    hidden states
        Torch tensor of size (batch, seq_len, hidden_dim)
    attention_mask
        Torch tensor of size (batch, seq_len) with 1 for real tokens and 0 for padding tokens

    Returns
    ----------
        Mean pooled representation of size (batch, hidden_dim)
    """
    mask: torch.Tensor = attention_mask.unsqueeze(-1).float()
    summed: torch.Tensor = torch.sum(hidden_states * mask, dim=1)
    counts: torch.Tensor = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts
