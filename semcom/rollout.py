from dataclasses import dataclass
import torch
from .channels import Trace,trace
from .models import observable_state,pooled_features

@dataclass
class Batch:
    tokens: torch.Tensor
    trace: Trace
    z: torch.Tensor
    u: torch.Tensor
    gains: torch.Tensor
    tx: torch.Tensor
    rx: torch.Tensor
    generated: torch.Tensor
    reward: torch.Tensor|None=None
    @staticmethod
    def cat(bs):
        # Generated lengths may differ. Pad to the longest length.
        from torch.nn.functional import pad
        n=max(b.generated.shape[1] for b in bs)
        out=[]
        for k in Batch.__dataclass_fields__:
            if k=='trace': out.append(Trace.cat([b.trace for b in bs]))
            elif k=='generated': out.append(torch.cat([pad(b.generated,(0,n-b.generated.shape[1])) for b in bs]))
            elif k=='reward' and bs[0].reward is None: out.append(None)
            else: out.append(torch.cat([getattr(b,k) for b in bs]))
        return Batch(*out)

@torch.no_grad()
def collect(model,policy,scaler,tokens,tr,cfg,deterministic=False):
    model.eval(); f=model.encode(tokens)
    z=scaler(observable_state(tokens,f,tr,model.max_tokens)) if policy is not None else torch.zeros(len(tokens),8,device=tokens.device)
    if policy is None: gains=model.zeros(len(tokens),tokens.device); u=gains.clone()
    else: gains,u=policy.sample(z,deterministic)
    f,_,mem=model.link(tokens,tr,gains,f); generated=model.generate(mem,gains); tx,rx=pooled_features(f,mem,tokens)
    return Batch(tokens,tr,z,u,gains,tx,rx,generated)

@torch.no_grad()
def assign_reward(batch,mine,norm,scorer,corpus,weights,calibrate=False):
    mi=mine.dv(batch.tx,batch.rx) if weights[1] or calibrate else torch.tensor(0.,device=batch.tx.device)
    if calibrate: norm.observe(mi)
    mi=norm(mi) if weights[1] else 0.
    batch.reward=scorer.reward(corpus.decode(batch.tokens),corpus.decode(batch.generated),mi,weights)
    return batch
