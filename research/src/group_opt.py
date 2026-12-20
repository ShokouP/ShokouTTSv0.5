"""Group-relative optimization for low-dimensional continuous actions.

The scorer need not be differentiable. Only the controller is optimized.
All shapes are [items, candidates, ...]. No dependency on a particular TTS model.
"""
import math
import torch
import torch.nn.functional as F

def aggregate(values, weights, *, eps=1e-4, cap=3.):
    if values.ndim!=3 or values.shape[1]<2:raise ValueError('Expected B x K x scores, K >= 2')
    w=torch.as_tensor(weights,dtype=values.dtype,device=values.device)
    if w.ndim!=1 or len(w)!=values.size(2):raise ValueError('Reward dimensions differ')
    def scale(x):
        # Flat groups contribute no update instead of producing arbitrary winners.
        z=x-x.mean(1,keepdim=True)
        sd=z.square().mean(1,keepdim=True).sqrt()
        return (z/sd.clamp_min(eps)).clamp(-cap,cap)*(sd>=eps)
    r=scale(values)
    return scale((r*w).sum(-1)).detach()

def draw(mu,n,sigma,*,generator=None):
    if n<2 or not sigma>0:raise ValueError('Need at least two candidates and positive sigma')
    noise=torch.randn((len(mu),n,mu.shape[-1]),device=mu.device,generator=generator)
    return (mu.detach().unsqueeze(1)+sigma*noise).detach()
def log_kernel(action,mean,sigma):
    return -.5*((action-mean[:,None])/sigma).square().sum(-1)

def group_loss(mean,previous,actions,adv,sigma,*,clip=.2,weight=.008):
    # Exact joint likelihood ratio for a single diagonal-Gaussian action.
    # The frozen reference has mean zero and the same variance.
    logratio=log_kernel(actions,mean,sigma)-log_kernel(actions,previous.detach(),sigma)
    ratio=logratio.clamp(-12,12).exp()
    ppo=torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
    kl=.5*(mean/sigma).square().sum(-1)
    return -ppo.mean()+weight*kl.mean()

def best_loss(mean,actions,adv,*,weight=.008):
    win=actions[torch.arange(len(mean),device=mean.device),adv.argmax(1)]
    loss=(mean-win).square().mean(-1)
    return (loss*(adv.max(1).values>0)).mean()+weight*mean.square().mean()
