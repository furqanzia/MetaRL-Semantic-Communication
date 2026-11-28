"""Unit-power block fading, exogenous task evolution and synthetic CSI errors."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen=True)
class Task:
    family: str
    snr_db: float
    rho: float=0.0
    k_db: float=0.0
    m: float=1.5
    csi_variance: float=0.0

@dataclass
class Trace:
    h: torch.Tensor
    noise: torch.Tensor
    hhat: torch.Tensor
    snrhat_db: torch.Tensor
    pilot_residual: torch.Tensor
    noise_variance: torch.Tensor
    def __getitem__(self, idx):
        return Trace(*(getattr(self,k)[idx] for k in self.__dataclass_fields__))
    @staticmethod
    def cat(traces):
        return Trace(*(torch.cat([getattr(t,k) for t in traces],0) for k in Trace.__dataclass_fields__))


def cn(rng, shape, variance=1.):
    return np.sqrt(variance/2)*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))


def sample_task(cfg, rng, phase='meta', family=None, snr=None, m=1.5, csi=None):
    ch=cfg['channel']; family=family or ('awgn' if phase=='warm' else rng.choice(['awgn','rayleigh','rician'] if phase=='joint' else ['rayleigh','rician']))
    snr=float(rng.uniform(*(ch['warm_snr_db'] if phase=='warm' else ch['train_snr_db']))) if snr is None else float(snr)
    return Task(str(family), snr, float(rng.uniform(*ch['rho'])),float(rng.uniform(*ch['rician_k_db'])),float(m),
        float(rng.uniform(*ch['train_csi_variance'])) if csi is None and phase!='warm' else float(csi or 0.))


def trace(task, trajectories, horizon, cfg, rng, device):
    shape=(trajectories,horizon); m=cfg['model']; n=trajectories*horizon
    if task.family=='awgn': h=np.ones(shape,dtype=np.complex128)
    elif task.family in ('rayleigh','rician'):
        g=np.empty(shape,dtype=np.complex128); g[:,0]=cn(rng,trajectories)
        for t in range(1,horizon): g[:,t]=task.rho*g[:,t-1]+np.sqrt(1-task.rho**2)*cn(rng,trajectories)
        if task.family=='rician':
            k=10**(task.k_db/10); phi=rng.uniform(0,2*np.pi,(trajectories,1))
            h=np.sqrt(k/(k+1))*np.exp(1j*phi)+np.sqrt(1/(k+1))*g
        else: h=g
    elif task.family=='nakagami':
        h=np.sqrt(rng.gamma(task.m,1/task.m,shape))*np.exp(1j*rng.uniform(0,2*np.pi,shape))
    else: raise ValueError(task.family)
    h=h.reshape(n); nv=10**(-task.snr_db/10)
    noise=cn(rng,(n,m['data_symbols']),nv)
    # Two unit-energy pilots; LS residual after removing their common mean.
    pilots=h[:,None]+cn(rng,(n,m['pilots']),nv)
    residual=np.mean(np.abs(pilots-pilots.mean(1,keepdims=True))**2,axis=1)
    hhat=h+cn(rng,n,task.csi_variance)
    snrhat=10*np.log10(np.maximum(np.abs(hhat)**2/nv,1e-10))
    def c(x): return torch.as_tensor(x,dtype=torch.complex64,device=device)
    def f(x): return torch.as_tensor(x,dtype=torch.float32,device=device)
    return Trace(c(h),c(noise),c(hhat),f(snrhat),f(residual),f(np.full(n,nv)))


def transmit(x, tr):
    return tr.h[:,None]*x+tr.noise
