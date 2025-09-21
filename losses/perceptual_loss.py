import torch.nn.functional as F

def perceptual_loss(vgg, fake, real):
    f_fake = vgg(fake)
    f_real = vgg(real)
    return F.l1_loss(f_fake, f_real)
