import torch


def get_confidence(logits):
    probs = torch.softmax(logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    return pred.item(), confidence.item(), probs.squeeze(0).tolist()