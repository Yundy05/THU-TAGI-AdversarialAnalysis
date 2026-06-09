import torch


def entropy_of_predictions(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()


def confidence_regularization(logits_adv_a, logits_adv_b=None):
    if logits_adv_b is None:
        return -entropy_of_predictions(logits_adv_a)
    return -0.5 * (entropy_of_predictions(logits_adv_a) + entropy_of_predictions(logits_adv_b))
