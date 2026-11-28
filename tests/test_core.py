from pathlib import Path
import numpy as np
import torch
from semcom.config import load_config
from semcom.channels import Task,trace
from semcom.models import Residual,Transceiver,observable_state
from semcom.policy import ActorCritic,discounted_returns,policy_losses
from semcom.metrics import MINE,MINorm
from semcom.digital import AccumulatorLDPC,qam,qam_llr
from semcom.utils import count_parameters
from semcom.report import mean_ci

ROOT=Path(__file__).resolve().parents[1]
def config(name='smoke'): return load_config(ROOT/'configs'/f'{name}.yaml')

def test_residual_and_parameter_count():
    c=config('paper'); p=ActorCritic(c)
    assert sum(x.numel() for x in p.actor_parameters())==18184
    assert sum(x.numel() for x in p.critic_parameters())==17793
    assert count_parameters(p)==35977
    r=Residual(16,4); x=torch.randn(3,2,16); a=torch.tensor([0.,.3,-.4]); assert torch.equal(r(x,a)[0],x[0]); assert torch.allclose(r(x,a),x+a[:,None,None]*r.net(x))
    z=torch.randn(8,8); gains,u=p.sample(z); assert (gains.abs()<=.5).all(); assert torch.isfinite(p.log_prob(z,u)).all()
    assert 800*5*(3*4+4)*10==640000

def test_channel_and_power():
    c=config(); rng=np.random.default_rng(1)
    for family in ['awgn','rayleigh','rician','nakagami']:
        tr=trace(Task(family,3,.8,3,1.5,0),1000,10,c,rng,'cpu')
        assert abs(float(tr.h.abs().square().mean())-1)<.1
        assert torch.equal(tr.h,tr.hhat)
        assert tr.noise.shape==(10000,16)
    m=Transceiver(c,96); tokens=torch.tensor([[1,8,9,2]+[0]*10,[1,7,8,9,2]+[0]*9]); tr=trace(Task('rayleigh',3),2,1,c,rng,'cpu'); g=torch.rand(2,4)*.5
    m.eval(); f,x,mem=m.link(tokens,tr,g); assert torch.allclose(x.abs().square().mean(1),torch.ones(2),atol=1e-5)
    assert observable_state(tokens,f,tr,m.max_tokens).shape==(2,8)
    assert torch.isfinite(m.teacher(tokens,tr,g)[0]); generated=m.generate(mem,g); assert generated.shape[1]<=14
    assert torch.all(generated[:,0]==1)

def test_returns_and_mi():
    assert torch.allclose(discounted_returns(torch.tensor([1.,2.,3.,4.]),2,.5),torch.tensor([2.,2.,5.,4.]))
    mine=MINE(4,8); x=torch.randn(5,4,requires_grad=True); y=torch.randn(5,4,requires_grad=True); value=mine.dv(x,y); value.backward(); assert torch.isfinite(value); assert x.grad is not None
    n=MINorm(); n.observe(-1); n.observe(1); assert torch.allclose(n(torch.tensor(0.)),torch.tensor(.5)); assert n(torch.tensor(4.))==1

def test_ldpc_noiseless():
    rng=np.random.default_rng(4); A=(rng.random((48,48))<.15).astype(np.int8)
    for k in [16,32,48]:
        c=AccumulatorLDPC(k,64,A); u=rng.integers(0,2,k,dtype=np.int8); word=c.encode(u); assert not np.any((c.H@word)%2)
        y=qam(word); llr=qam_llr(y,1+0j,.001); est,ok=c.decode(llr,20); assert ok and np.array_equal(est,u)

def test_ci():
    assert mean_ci([1])['ci95'] is None
    assert mean_ci([1,2,3])['mean']==2
    assert mean_ci([1,2,3])['ci95']>0
