import torch

def gan_loss(D, real, fake, device, use_r1=False):
    if use_r1:
        real.requires_grad_()
        real_out = D(real)
        grad_real = torch.autograd.grad(outputs=real_out.sum(), inputs=real, create_graph=True)[0]
        r1_penalty = grad_real.pow(2).reshape(grad_real.size(0),-1).sum(1).mean()
    else:
        real_out = D(real)
        r1_penalty = 0
    
    fake_out = D(fake.detach())

    d_loss = torch.mean(torch.relu(1.0 - real_out)) + torch.mean(torch.relu(1.0 + fake_out))
    g_loss = -torch.mean(D(fake))

    if use_r1:
        d_loss += 10 * r1_penalty

    return g_loss, d_loss
