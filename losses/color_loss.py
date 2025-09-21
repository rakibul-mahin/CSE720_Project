import torch.nn.functional as F

def color_loss(pred, target):
    return F.l1_loss(pred, target)
