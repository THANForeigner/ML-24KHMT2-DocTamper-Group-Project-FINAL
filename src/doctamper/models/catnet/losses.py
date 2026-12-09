"""Two-class segmentation losses computed in FP32."""

import torch
from torch.nn import functional as F


def lovasz_softmax(probabilities, target):
    batch_losses = []
    for probs, labels_2d in zip(probabilities, target, strict=True):
        losses = []
        for class_index in range(probs.shape[0]):
            labels = (labels_2d == class_index).flatten().to(probs.dtype)
            if not labels.any():
                continue
            errors = (labels - probs[class_index].reshape(-1)).abs()
            sorted_errors, order = errors.sort(descending=True)
            labels = labels[order]
            foreground = labels.sum()
            intersection = foreground - labels.cumsum(0)
            union = foreground + (1 - labels).cumsum(0)
            jaccard = 1 - intersection / union
            gradient = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
            losses.append(torch.dot(sorted_errors, gradient))
        if losses:
            batch_losses.append(torch.stack(losses).mean())
    return torch.stack(batch_losses).mean()


def segmentation_loss(logits, target, objective="ce_lovasz"):
    logits = logits.float()
    ce = F.cross_entropy(logits, target)
    probs = logits.softmax(dim=1)
    if objective == "ce_lovasz":
        return ce + lovasz_softmax(probs, target)
    if objective == "ce_dice":
        positive = probs[:, 1]
        return ce + 1 - (2 * (positive * target).sum() + 1) / (positive.sum() + target.sum() + 1)
    raise ValueError(f"Unknown loss: {objective}")
