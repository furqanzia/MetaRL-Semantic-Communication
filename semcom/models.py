"""Semantic transceivers and exact four-gain residual rule (paper Eq. 3)."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .data import PAD, BOS, EOS
from .channels import transmit

class Residual(nn.Module):
    def __init__(self, dim, bottleneck, enabled=True):
        super().__init__(); self.enabled=enabled
        self.net=nn.Sequential(nn.Linear(dim,bottleneck),nn.ReLU(),nn.Linear(bottleneck,dim)) if enabled else None
    def forward(self, h, gain):
        if not self.enabled: return h
        return h+gain.reshape((len(h),)+(1,)*(h.ndim-1))*self.net(h)

class Transceiver(nn.Module):
    def __init__(self, cfg, vocab, kind='transformer', adapters=True):
        super().__init__(); m=cfg['model']; d=m['d_model']; e=m['embedding_dim']; l=m['max_tokens']+2; c=m['data_symbols']; h=m['channel_hidden']
        self.kind=kind; self.vocab=vocab; self.length=l; self.max_tokens=m['max_tokens']; self.d=d; self.c=c
        self.embedding=nn.Embedding(vocab,e,padding_idx=PAD)
        self.in_proj=nn.Linear(e,d); self.out_proj=nn.Linear(d,e); self.out_bias=nn.Parameter(torch.zeros(vocab))
        self.position=nn.Parameter(torch.empty(1,l,d)); nn.init.normal_(self.position,std=.02)
        if kind=='transformer':
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,m['n_heads'],m['ff_dim'],m['dropout'],batch_first=True),m['layers'],enable_nested_tensor=False)
            self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,m['n_heads'],m['ff_dim'],m['dropout'],batch_first=True),m['layers'])
        elif kind=='lstm':
            q=m['lstm_hidden']; n=m['lstm_layers']; self.lstm_hidden=q; self.lstm_layers=n
            self.encoder=nn.LSTM(d,q,n,bidirectional=True,batch_first=True)
            self.enc_proj=nn.Linear(2*q,d)
            self.decoder=nn.LSTM(d+d,q,n,batch_first=True)
            self.dec_proj=nn.Linear(q,d)
        else: raise ValueError(kind)
        self.channel_encoder=nn.Sequential(nn.Linear(l*d,h),nn.ReLU(),nn.Linear(h,2*c))
        self.channel_decoder=nn.Sequential(nn.Linear(2*c,h),nn.ReLU(),nn.Linear(h,l*d))
        self.adapters=nn.ModuleList([Residual(x,m['adapter_dim'],adapters) for x in (d,2*c,d,d)])
        self.adapters_enabled=adapters
    def embed(self,tokens): return self.in_proj(self.embedding(tokens))+self.position[:,:tokens.shape[1]]
    def encode(self,tokens):
        mask=tokens.eq(PAD); x=self.embed(tokens)
        if self.kind=='transformer': x=self.encoder(x,src_key_padding_mask=mask)
        else:
            lengths=(~mask).sum(1).cpu(); packed=nn.utils.rnn.pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
            x,_=self.encoder(packed); x,_=nn.utils.rnn.pad_packed_sequence(x,batch_first=True,total_length=tokens.shape[1]); x=self.enc_proj(x)
        return x.masked_fill(mask[:,:,None],0)
    def encode_channel(self,f, tokens, gains):
        f=self.adapters[0](f,gains[:,0]).masked_fill(tokens.eq(PAD)[:,:,None],0)
        raw=self.adapters[1](self.channel_encoder(f.flatten(1)),gains[:,1]); re,im=raw.chunk(2,1)
        x=torch.complex(re,im); power=x.abs().square().mean(1,keepdim=True)
        return x/(power.clamp_min(1e-12).sqrt())
    def receive(self,y,gains):
        f=self.channel_decoder(torch.cat([y.real,y.imag],1)).reshape(len(y),self.length,self.d)
        return self.adapters[2](f,gains[:,2])
    def decode_logits(self,prefix,memory,gains):
        x=self.embed(prefix)
        if self.kind=='transformer':
            n=prefix.shape[1]; mask=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
            x=self.decoder(x,memory,tgt_mask=mask,tgt_key_padding_mask=prefix.eq(PAD))
        else:
            context=memory.mean(1,keepdim=True).expand(-1,x.shape[1],-1)
            x,_=self.decoder(torch.cat([x,context],-1)); x=self.dec_proj(x)
        x=self.adapters[3](x,gains[:,3]); return F.linear(self.out_proj(x),self.embedding.weight,self.out_bias)
    def link(self,tokens,tr,gains,f=None):
        f=self.encode(tokens) if f is None else f
        x=self.encode_channel(f,tokens,gains); memory=self.receive(transmit(x,tr),gains)
        return f,x,memory
    def teacher(self,tokens,tr,gains):
        f,x,memory=self.link(tokens,tr,gains)
        logits=self.decode_logits(tokens[:,:-1],memory,gains)
        ce=F.cross_entropy(logits.reshape(-1,self.vocab),tokens[:,1:].reshape(-1),ignore_index=PAD)
        return ce,f,memory
    @torch.no_grad()
    def generate(self,memory,gains):
        b=len(memory); prefix=torch.full((b,1),BOS,device=memory.device,dtype=torch.long); done=torch.zeros(b,dtype=torch.bool,device=memory.device)
        # At most max_tokens lexical pieces, then force EOS if not generated.
        for _ in range(self.max_tokens+1):
            logits=self.decode_logits(prefix,memory,gains)[:,-1].clone(); logits[:,PAD]=-torch.inf; logits[:,BOS]=-torch.inf
            nxt=logits.argmax(-1); nxt=torch.where(done,torch.full_like(nxt,PAD),nxt)
            if prefix.shape[1]==self.max_tokens+1: nxt=torch.where(done,nxt,torch.full_like(nxt,EOS))
            prefix=torch.cat([prefix,nxt[:,None]],1); done |= nxt.eq(EOS)
            if bool(done.all()): break
        return prefix
    def zeros(self,n,device): return torch.zeros(n,4,device=device)


def pooled_features(f,memory,tokens):
    mask=tokens.ne(PAD).unsqueeze(-1); tx=(f*mask).sum(1)/mask.sum(1).clamp_min(1)
    return tx,memory.mean(1)


def observable_state(tokens,f,tr,max_tokens):
    mask=tokens.ne(PAD).unsqueeze(-1); n=(mask.sum((1,2))*f.shape[-1]).clamp_min(1)
    energy=(f.square()*mask).sum((1,2))/n; absmean=(f.abs()*mask).sum((1,2))/n
    mean=(f*mask).sum((1,2))/n; variance=(energy-mean.square()).clamp_min(0)
    length=(tokens.ne(PAD).sum(1)-2).clamp_min(0)/max_tokens
    return torch.stack([tr.snrhat_db,tr.hhat.abs(),torch.angle(tr.hhat)/torch.pi,tr.pilot_residual,
        length,energy,absmean,variance.sqrt()],1)
