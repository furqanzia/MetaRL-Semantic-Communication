"""Actor–critic with tanh-squashed diagonal Gaussian, first-order updates."""
import copy, math
import torch
from torch import nn
from torch.nn import functional as F

class StateScaler(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer('mean',torch.zeros(8)); self.register_buffer('std',torch.ones(8))
    @torch.no_grad()
    def fit(self,z): self.mean.copy_(z.mean(0)); self.std.copy_(z.std(0,unbiased=False).clamp_min(1e-5))
    def forward(self,z): return (z-self.mean)/self.std

class ActorCritic(nn.Module):
    def __init__(self,cfg):
        super().__init__(); p=cfg['policy']; h=p['hidden']; self.gain=p['gain_max']
        self.actor=nn.Sequential(nn.Linear(8,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,4))
        self.log_std=nn.Parameter(torch.zeros(4))
        self.critic=nn.Sequential(nn.Linear(8,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def actor_parameters(self): return list(self.actor.parameters())+[self.log_std]
    def critic_parameters(self): return list(self.critic.parameters())
    def distribution(self,z): return torch.distributions.Normal(self.actor(z),self.log_std.exp().expand(len(z),4))
    @torch.no_grad()
    def sample(self,z,deterministic=False):
        dist=self.distribution(z); u=dist.mean if deterministic else dist.sample(); return self.gain*torch.tanh(u),u
    def log_prob(self,z,u):
        # Jacobian log(1-tanh(u)^2) computed without cancellation near saturation.
        logjac=math.log(self.gain)+2*(math.log(2)-u-F.softplus(-2*u))
        return (self.distribution(z).log_prob(u)-logjac).sum(-1)
    def value(self,z): return self.critic(z).squeeze(-1)


def discounted_returns(reward,horizon,discount):
    r=reward.reshape(-1,horizon); out=torch.empty_like(r); g=torch.zeros_like(r[:,0])
    for t in range(horizon-1,-1,-1): g=r[:,t]+discount*g; out[:,t]=g
    return out.flatten()


def policy_losses(policy,z,u,reward,horizon,discount,td=False):
    v=policy.value(z)
    if td:
        vv=v.detach().reshape(-1,horizon); nextv=torch.cat([vv[:,1:],torch.zeros_like(vv[:,:1])],1).flatten()
        target=reward+discount*nextv; weight=1.
    else:
        target=discounted_returns(reward,horizon,discount)
        weight=(discount**torch.arange(horizon,device=z.device,dtype=z.dtype)).repeat(len(z)//horizon)
    advantage=target-v.detach(); actor_loss=-(weight*policy.log_prob(z,u)*advantage).mean()
    critic_loss=.5*(target-v).square().mean()
    return actor_loss,critic_loss


def gradients(policy,batch,cfg,td=False):
    p=cfg['policy']; a,v=policy_losses(policy,batch.z,batch.u,batch.reward,p['horizon'],p['discount'],td)
    ag=torch.autograd.grad(a,policy.actor_parameters()); vg=torch.autograd.grad(v,policy.critic_parameters())
    return [g.detach() for g in ag],[g.detach() for g in vg]


@torch.no_grad()
def apply_gradients(params,grads,lr,clip):
    norm=torch.sqrt(sum(g.square().sum() for g in grads)); scale=(clip/(norm+1e-12)).clamp(max=1.)
    for p,g in zip(params,grads): p.add_(g*scale,alpha=-lr)


def update(policy,batch,cfg,td=False):
    p=cfg['policy']; a,v=gradients(policy,batch,cfg,td)
    apply_gradients(policy.actor_parameters(),a,p['actor_lr'],p['grad_clip'])
    apply_gradients(policy.critic_parameters(),v,p['critic_lr'],p['grad_clip'])


def outer_gradient(policy,all_grad,cfg):
    p=cfg['policy']; ag=[torch.stack(g).mean(0) for g in zip(*(x[0] for x in all_grad))]; vg=[torch.stack(g).mean(0) for g in zip(*(x[1] for x in all_grad))]
    apply_gradients(policy.actor_parameters(),ag,p['outer_actor_lr'],p['grad_clip'])
    apply_gradients(policy.critic_parameters(),vg,p['outer_critic_lr'],p['grad_clip'])


@torch.no_grad()
def reptile_outer(policy,adapted,cfg):
    p=cfg['policy']
    for group,lr in [('actor_parameters',p['outer_actor_lr']),('critic_parameters',p['outer_critic_lr'])]:
        base=getattr(policy,group)(); other=[getattr(q,group)() for q in adapted]
        for b,targets in zip(base,zip(*other)): b.add_(torch.stack(targets).mean(0)-b,alpha=lr)
