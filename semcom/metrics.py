"""DV estimator, frozen normalization and reference-dependent metrics."""
import math
import numpy as np
import torch
from torch import nn
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

class MINE(nn.Module):
    def __init__(self,d,hidden):
        super().__init__(); self.net=nn.Sequential(nn.Linear(2*d,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,x,y): return self.net(torch.cat([x,y],1)).squeeze(-1)
    def dv(self,x,y):
        if len(x)<2: raise ValueError('DV requires at least two paired features.')
        perm=torch.randperm(len(y),device=y.device); joint=self(x,y).mean(); marginal=self(x,y[perm]); return joint-torch.logsumexp(marginal,0)+math.log(len(y))

class MINorm:
    def __init__(self,lo=None,hi=None,eps=1e-8): self.lo=lo; self.hi=hi; self.eps=eps
    def observe(self,v):
        v=float(v); self.lo=v if self.lo is None else min(v,self.lo); self.hi=v if self.hi is None else max(v,self.hi)
    def __call__(self,v):
        if self.lo is None or self.hi is None: raise ValueError('MI normalization was not calibrated.')
        return ((v-self.lo)/(self.hi-self.lo+self.eps)).clamp(0.,1.)
    def state_dict(self): return dict(lo=self.lo,hi=self.hi,eps=self.eps)

class Scorer:
    def __init__(self,cfg,device):
        self.cfg=cfg; self.device=device; self.model=None; self.backend=cfg['reward']['metric_backend']
        if self.backend=='sbert':
            try: from sentence_transformers import SentenceTransformer
            except ImportError as e: raise RuntimeError('Install the semantic extra: pip install -e ".[semantic]"') from e
            self.model=SentenceTransformer(cfg['reward']['sentence_model'],device=str(device)); self.model.eval()
            if self.model.get_sentence_embedding_dimension()!=384: raise ValueError('Expected 384-dimensional sentence embeddings.')
        elif cfg['mode']!='smoke': raise ValueError('Token overlap is smoke-test only.')
    @staticmethod
    def bleu(ref,hyp,order):
        if not hyp.split() or not ref.split(): return 0.
        return sentence_bleu([ref.split()],hyp.split(),weights=tuple([1./order]*order),smoothing_function=SmoothingFunction().method1)
    def similarity(self,refs,hyps):
        if self.model is not None:
            with torch.no_grad():
                # Evaluate jointly in one encoder batch stream, on real text.
                x=self.model.encode(list(refs)+list(hyps),batch_size=self.cfg['reward']['embedding_batch'],normalize_embeddings=True,convert_to_tensor=True,show_progress_bar=False)
                sim=(x[:len(refs)]*x[len(refs):]).sum(1).clamp(-1,1).cpu().numpy()
            return sim
        # Explicitly non-paper fallback for offline integration tests.
        return np.asarray([len(set(a.split())&set(b.split()))/max(1,len(set(a.split())|set(b.split()))) for a,b in zip(refs,hyps)],dtype=float)
    def score(self,refs,hyps):
        return dict(bleu1=np.array([self.bleu(a,b,1) for a,b in zip(refs,hyps)]),
                    bleu4=np.array([self.bleu(a,b,4) for a,b in zip(refs,hyps)]),similarity=self.similarity(refs,hyps))
    def reward(self,refs,hyps,mi,weights):
        b=np.asarray([self.bleu(a,b,1) for a,b in zip(refs,hyps)]); q=self.similarity(refs,hyps) if weights[2] else np.zeros_like(b)
        return torch.as_tensor(weights[0]*b+weights[1]*float(mi)+weights[2]*q,device=self.device,dtype=torch.float32)
