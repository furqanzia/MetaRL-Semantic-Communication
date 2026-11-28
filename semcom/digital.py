"""Bandwidth-constrained Huffman / shortened accumulator-LDPC / Gray 16-QAM baseline.
The code construction is a documented reconstruction choice, not an original paper artifact.
"""
from __future__ import annotations
from collections import Counter
import heapq, itertools
import numpy as np
from scipy.special import logsumexp
from .data import PAD,BOS,EOS

class Huffman:
    def __init__(self,train,vocab):
        counts=Counter(int(x) for row in train for x in row if x not in (PAD,BOS))
        # Include every vocabulary token, even unseen after filtering, with pseudocount 1.
        seq=itertools.count(); heap=[(counts.get(i,0)+1,next(seq),i) for i in range(vocab) if i not in (PAD,BOS)]; heapq.heapify(heap)
        while len(heap)>1:
            a,_,x=heapq.heappop(heap); b,_,y=heapq.heappop(heap); heapq.heappush(heap,(a+b,next(seq),(x,y)))
        self.root=heap[0][2]; self.codes={}
        def visit(node,bits):
            if isinstance(node,int): self.codes[node]=bits or (0,)
            else: visit(node[0],bits+(0,)); visit(node[1],bits+(1,))
        visit(self.root,())
    def encode(self,row):
        return np.asarray([b for x in row if int(x) not in (PAD,BOS) for b in self.codes[int(x)]],dtype=np.int8)
    def decode(self,bits,max_tokens):
        node=self.root; out=[BOS]
        for b in bits:
            node=node[int(b)]
            if isinstance(node,int):
                out.append(node)
                if node==EOS: return out
                if len(out)>max_tokens+1: return None
                node=self.root
        return None

class AccumulatorLDPC:
    def __init__(self,k,n,A_mother):
        self.k=k; self.n=n; r=n-k; self.A=A_mother[:r,:k].astype(np.int8)
        B=np.eye(r,dtype=np.int8); B[np.arange(1,r),np.arange(r-1)]=1
        self.H=np.concatenate([self.A,B],axis=1); self.checks=[np.flatnonzero(row) for row in self.H]
    def encode(self,u):
        u=np.asarray(u,dtype=np.int8); assert len(u)==self.k
        p=np.bitwise_xor.accumulate((self.A@u)%2); return np.concatenate([u,p]).astype(np.int8)
    def decode(self,llr,iterations):
        llr=np.clip(np.asarray(llr,dtype=float),-40,40); hard=(llr<0).astype(np.int8)
        if not np.any((self.H@hard)%2): return hard[:self.k],True
        q=np.zeros_like(self.H,dtype=float); r=np.zeros_like(q)
        for j,ix in enumerate(self.checks): q[j,ix]=llr[ix]
        for _ in range(iterations):
            for j,ix in enumerate(self.checks):
                t=np.tanh(np.clip(q[j,ix],-40,40)/2)
                for z,v in enumerate(ix): r[j,v]=2*np.arctanh(np.clip(np.prod(np.delete(t,z)),-1+1e-12,1-1e-12))
            post=llr+r.sum(0); hard=(post<0).astype(np.int8)
            if not np.any((self.H@hard)%2): return hard[:self.k],True
            for j,ix in enumerate(self.checks): q[j,ix]=post[ix]-r[j,ix]
        return hard[:self.k],False

BITS=np.array([[int(c) for c in f'{i:04b}'] for i in range(16)],dtype=np.int8)
LEVEL=np.array([-3,-1,3,1],dtype=float) # binary 00,01,10,11 -> Gray-adjacent levels
CONST=(LEVEL[BITS[:,:2]@np.array([2,1])]+1j*LEVEL[BITS[:,2:]@np.array([2,1])])/np.sqrt(10)

def qam(bits): return CONST[np.asarray(bits).reshape(-1,4)@np.array([8,4,2,1])]

def qam_llr(y,hhat,nv):
    ll=-np.abs(y[:,None]-hhat*CONST[None,:])**2/max(float(nv),1e-12)
    return np.stack([logsumexp(ll[:,BITS[:,j]==0],axis=1)-logsumexp(ll[:,BITS[:,j]==1],axis=1) for j in range(4)],1).ravel()

class DigitalBaseline:
    def __init__(self,corpus,cfg):
        self.huffman=Huffman(corpus.arrays['train'],corpus.vocab_size); self.cfg=cfg; n=4*cfg['model']['data_symbols']; self.n=n
        ks=sorted(set(round(n*r) for r in cfg['evaluation']['ldpc_rates'])); max_k=max(ks); min_r=n-max_k; max_r=n-min(ks)
        rng=np.random.default_rng(cfg['evaluation']['ldpc_seed']); A=np.zeros((max_r,max_k),dtype=np.int8)
        # Common accumulator mother; shorten inactive information columns, retain parity prefix.
        for col in range(max_k):
            A[rng.choice(min_r,min(3,min_r),replace=False),col]=1
            if max_r>min_r: A[rng.choice(np.arange(min_r,max_r),min(2,max_r-min_r),replace=False),col]=1
        self.codes=[AccumulatorLDPC(k,n,A) for k in ks]
    def run(self,tokens,tr,seed=0):
        rows=tokens.detach().cpu().numpy(); hs=tr.h.cpu().numpy(); hh=tr.hhat.cpu().numpy(); noise=tr.noise.cpu().numpy(); nv=tr.noise_variance.cpu().numpy()
        decoded=[]; outages=[]; failures=[]; rng=np.random.default_rng(seed+self.cfg['evaluation']['ldpc_seed'])
        for row,h,hhat,err,var in zip(rows,hs,hh,noise,nv):
            mask=rng.integers(0,2,self.n,dtype=np.int8)  # Known scrambler; same mask at Tx/Rx.
            bits=self.huffman.encode(row); code=next((c for c in self.codes if len(bits)<=c.k),None)
            if code is None: decoded.append([BOS,EOS]); outages.append(True); failures.append(False); continue
            u=np.pad(bits,(0,code.k-len(bits))); word=code.encode(u); y=h*qam(word^mask)+err
            est,ok=code.decode(qam_llr(y,hhat,var)*(1-2*mask),self.cfg['evaluation']['ldpc_iterations']); hyp=self.huffman.decode(est,self.cfg['model']['max_tokens']) if ok else None
            decoded.append(hyp if hyp is not None else [BOS,EOS]); outages.append(False); failures.append(hyp is None)
        return decoded,np.asarray(outages),np.asarray(failures)
