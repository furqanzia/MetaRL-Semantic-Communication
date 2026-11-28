"""Four training phases, matched policy baselines, supervised baselines and ablations."""
from __future__ import annotations
import copy, math, time
from pathlib import Path
import numpy as np
import torch
from .models import Transceiver, pooled_features, observable_state
from .policy import ActorCritic,StateScaler,update,gradients,outer_gradient,reptile_outer
from .metrics import MINE,MINorm,Scorer
from .rollout import Batch,collect,assign_reward
from .channels import Trace,trace,sample_task
from .utils import atomic_save,load_checkpoint,append_csv,write_json,environment,temporary_seed
from .config import digest

METHODS=['meta-rl','rl-nometa','reptile-rl','deepsc','transfer-semcom','neural-jscc','huffman-ldpc']
ABLATIONS=['no-meta','no-adapter','no-mi','no-sim','bleu-only','inner-1','inner-5']
POLICY_METHODS={'meta-rl','rl-nometa','reptile-rl',*ABLATIONS}

def weights_for(cfg,method):
    w=np.array(cfg['reward']['weights'],dtype=float)
    if method=='no-mi': w[1]=0
    if method=='no-sim': w[2]=0
    if method=='bleu-only': w[1:]=0
    return (w/w.sum()).tolist()


def build(cfg,corpus,device,method):
    kind='lstm' if method=='neural-jscc' else 'transformer'
    model=Transceiver(cfg,corpus.vocab_size,kind,method in POLICY_METHODS and method!='no-adapter').to(device)
    policy=ActorCritic(cfg).to(device) if method in POLICY_METHODS else None
    scaler=StateScaler().to(device); mine=MINE(cfg['model']['d_model'],cfg['mi']['hidden']).to(device)
    return model,policy,scaler,mine,MINorm(eps=cfg['mi']['epsilon'])


def checkpoint(path,model,policy,scaler,mine,norm,cfg,corpus,method,seed,phase,iteration=0,extra=None):
    atomic_save(path,dict(model=model.state_dict(),policy=policy.state_dict() if policy else None,
        scaler=scaler.state_dict(),mine=mine.state_dict(),mi_norm=norm.state_dict(),config=cfg,
        config_hash=digest(cfg),data_manifest=corpus.manifest,method=method,seed=seed,phase=phase,iteration=iteration,
        extra=extra or {}))


def restore(path,corpus,device):
    ck=load_checkpoint(path,device); cfg=ck['config']; method=ck['method']
    if ck['data_manifest']!=corpus.manifest: raise ValueError('Checkpoint and dataset manifest do not match.')
    model,policy,scaler,mine,_=build(cfg,corpus,device,method)
    model.load_state_dict(ck['model']); scaler.load_state_dict(ck['scaler']); mine.load_state_dict(ck['mine'])
    if policy: policy.load_state_dict(ck['policy'])
    norm=MINorm(**ck['mi_norm']); model.eval(); mine.eval()
    return ck,model,policy,scaler,mine,norm


def freeze(model,mode=True):
    model.requires_grad_(not mode); model.eval() if mode else model.train()


def random_trace(cfg,rng,device,n,phase):
    # Warm start: independent AWGN samples with independently drawn average SNR.
    return Trace.cat([trace(sample_task(cfg,rng,phase),1,1,cfg,rng,device) for _ in range(n)])


def warm_start(model,corpus,cfg,rng,device,steps,phase='warm',mine=None):
    t=cfg['training']
    # Warm-start backbone only: zero gains alone do not prevent AdamW weight decay.
    if phase=='warm': model.adapters.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=t['transceiver_lr'],weight_decay=t['weight_decay'])
    miopt=torch.optim.Adam(mine.parameters(),lr=cfg['mi']['lr']) if mine is not None else None
    for i in range(steps):
        tokens=corpus.batch('train',corpus.sample('train',t['supervised_batch'],rng),device)
        tr=random_trace(cfg,rng,device,len(tokens),phase); model.train(); gains=model.zeros(len(tokens),device)
        ce,f,mem=model.teacher(tokens,tr,gains); loss=ce
        if mine is not None:
            tx,rx=pooled_features(f,mem,tokens); mine.requires_grad_(True); miopt.zero_grad(); (-mine.dv(tx.detach(),rx.detach())).backward(); miopt.step()
            mine.requires_grad_(False); loss=ce-cfg['mi']['regularization']*mine.dv(tx,rx)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['policy']['grad_clip']); opt.step()
        if (i+1)%t['log_every']==0: print(f'{phase} {i+1}/{steps}: CE={ce.item():.5f}',flush=True)
    model.eval()
    if phase=='warm': model.adapters.requires_grad_(True)
    if mine is not None: mine.requires_grad_(True)


def init_mine(model,mine,corpus,cfg,rng,device):
    opt=torch.optim.Adam(mine.parameters(),lr=cfg['mi']['lr']); model.eval(); mine.train()
    for i in range(cfg['mi']['init_steps']):
        tokens=corpus.batch('train',corpus.sample('train',cfg['mi']['batch'],rng),device)
        tr=random_trace(cfg,rng,device,len(tokens),'warm')
        with torch.no_grad(): f,_,mem=model.link(tokens,tr,model.zeros(len(tokens),device)); tx,rx=pooled_features(f,mem,tokens)
        opt.zero_grad(); loss=-mine.dv(tx.detach(),rx.detach()); loss.backward(); opt.step()
        if (i+1)%cfg['training']['log_every']==0: print(f'MI init {i+1}: loss={loss.item():.5f}',flush=True)


@torch.no_grad()
def calibrate_state(model,scaler,corpus,cfg,rng,device):
    model.eval(); n=cfg['training']['state_calibration_samples']; bs=cfg['training']['supervised_batch']; zs=[]
    for start in range(0,n,bs):
        b=min(bs,n-start); tokens=corpus.batch('train',corpus.sample('train',b,rng,replace=True),device)
        tr=random_trace(cfg,rng,device,b,'joint'); zs.append(observable_state(tokens,model.encode(tokens),tr,model.max_tokens))
    scaler.fit(torch.cat(zs))


def joint_pretrain(model,policy,scaler,mine,norm,corpus,cfg,rng,device,scorer,weights):
    t=cfg['training']; horizon=cfg['policy']['horizon']; n=t['joint_trajectories']*horizon
    opt=torch.optim.AdamW(model.parameters(),lr=t['transceiver_lr'],weight_decay=t['weight_decay']); miopt=torch.optim.Adam(mine.parameters(),lr=cfg['mi']['lr'])
    for i in range(t['joint_steps']):
        ids=corpus.sample('train',n,rng); tokens=corpus.batch('train',ids,device)
        traces=[trace(sample_task(cfg,rng,'joint'),1,horizon,cfg,rng,device) for _ in range(t['joint_trajectories'])]
        tr=Trace.cat(traces); batch=collect(model,policy,scaler,tokens,tr,cfg)
        sub=torch.as_tensor(rng.choice(n,cfg['mi']['batch'],replace=False),device=device)
        mine.requires_grad_(True); miopt.zero_grad(); mi_loss=-mine.dv(batch.tx[sub],batch.rx[sub]); mi_loss.backward(); miopt.step()
        mine.requires_grad_(False); assign_reward(batch,mine,norm,scorer,corpus,weights,calibrate=True)
        model.train(); ce,f,mem=model.teacher(tokens,tr,batch.gains.detach()); tx,rx=pooled_features(f,mem,tokens)
        loss=ce-cfg['mi']['regularization']*mine.dv(tx[sub],rx[sub]); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['policy']['grad_clip']); opt.step(); update(policy,batch,cfg)
        if (i+1)%t['log_every']==0: print(f'joint {i+1}: CE={ce.item():.5f}, reward={batch.reward.mean().item():.5f}',flush=True)
    model.eval(); mine.eval()


def rollout_group(model,policy,scaler,mine,norm,corpus,cfg,task,ids,rng,device,scorer,weights,split='train'):
    h=cfg['policy']['horizon']; assert len(ids)%h==0
    tokens=corpus.batch(split,ids,device); tr=trace(task,len(ids)//h,h,cfg,rng,device)
    b=collect(model,policy,scaler,tokens,tr,cfg); return assign_reward(b,mine,norm,scorer,corpus,weights)


@torch.no_grad()
def validation_score(model,policy,scaler,corpus,cfg,device,scorer,seed):
    rng=np.random.default_rng(800000+seed); n=min(cfg['training']['validation_sentences'],len(corpus.arrays['validation'])); out=[]
    with temporary_seed(800000+seed,device):
        for family in ['rayleigh','rician']:
            for snr in cfg['evaluation']['id_snrs']:
                for _ in range(cfg['training']['validation_tasks']):
                    task=sample_task(cfg,rng,family=family,snr=snr,csi=cfg['evaluation']['nominal_csi_variance'])
                    ids=corpus.sample('validation',n,rng); tokens=corpus.batch('validation',ids,device)
                    h=cfg['policy']['horizon']; tr=trace(task,math.ceil(n/h),h,cfg,rng,device)[:n]
                    # Chunk to bound decoder memory.
                    for start in range(0,n,32):
                        sl=slice(start,start+32); b=collect(model,policy,scaler,tokens[sl],tr[sl],cfg,cfg['evaluation']['deterministic_policy'])
                        out.extend(scorer.score(corpus.decode(b.tokens),corpus.decode(b.generated))['bleu4'])
    return float(np.mean(out))


def meta_train(model,policy,scaler,mine,norm,corpus,cfg,rng,device,scorer,method,seed,out):
    t=cfg['training']; h=cfg['policy']['horizon']; inner=1 if method=='inner-1' else 5 if method=='inner-5' else t['inner_steps']
    ns=t['support_trajectories']*h; nq=t['query_trajectories']*h; total=inner*ns+nq; weights=weights_for(cfg,method)
    freeze(model); freeze(mine); interactions=0; mode='rl-nometa' if method in ('rl-nometa','no-meta') else method
    out=Path(out); log=out/'convergence.csv'
    if log.exists(): log.unlink()
    def record(i):
        v=validation_score(model,policy,scaler,corpus,cfg,device,scorer,seed)
        append_csv(log,[dict(mode=cfg['mode'],method=method,seed=seed,iteration=i,interactions=interactions,validation_bleu4=v)])
        print(f'{method} iteration {i}, {interactions} interactions, validation BLEU4 {v:.5f}',flush=True)
    record(0)
    for i in range(t['meta_iterations']):
        tasks=[sample_task(cfg,rng) for _ in range(t['tasks'])]; ids=[corpus.sample('train',total,rng) for _ in tasks]
        if mode=='rl-nometa':
            # Four pooled rounds at default inner=3; no task-specific parameter reset/update.
            for k in range(inner+1):
                bs=[rollout_group(model,policy,scaler,mine,norm,corpus,cfg,task,
                     ix[k*ns:(k+1)*ns] if k<inner else ix[inner*ns:],rng,device,scorer,weights) for task,ix in zip(tasks,ids)]
                update(policy,Batch.cat(bs),cfg)
        else:
            gs=[]; adapted=[]
            for task,ix in zip(tasks,ids):
                local=copy.deepcopy(policy)
                for k in range(inner):
                    b=rollout_group(model,local,scaler,mine,norm,corpus,cfg,task,ix[k*ns:(k+1)*ns],rng,device,scorer,weights)
                    update(local,b,cfg)
                q=rollout_group(model,local,scaler,mine,norm,corpus,cfg,task,ix[inner*ns:],rng,device,scorer,weights)
                if mode=='reptile-rl': adapted.append(local) # query collected, not used for gradient
                else: gs.append(gradients(local,q,cfg))
            if mode=='reptile-rl': reptile_outer(policy,adapted,cfg)
            else: outer_gradient(policy,gs,cfg)
        interactions+=len(tasks)*total
        if (i+1)%t['validation_every']==0 or i+1==t['meta_iterations']: record(i+1)
        if (i+1)%t['checkpoint_every']==0 or i+1==t['meta_iterations']:
            checkpoint(out/'model.pt',model,policy,scaler,mine,norm,cfg,corpus,method,seed,'meta',i+1,dict(interactions=interactions,inner_steps=inner))


def run_training(cfg,corpus,device,method,seed,out,phase='all',initial=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(seed)
    if method=='huffman-ldpc': raise ValueError('Digital baseline is trained from the corpus at evaluation; no neural checkpoint.')
    write_json(out/'run.json',dict(mode=cfg['mode'],method=method,seed=seed,config=cfg,config_hash=digest(cfg),data_manifest=corpus.manifest,environment=environment(device)))
    if initial:
        ck,model,policy,scaler,mine,norm=restore(initial,corpus,device)
        if ck['config_hash']!=digest(cfg) or ck['seed']!=seed: raise ValueError('Initial checkpoint config/seed mismatch.')
        if method in POLICY_METHODS and ck['method'] not in POLICY_METHODS: raise ValueError('Need policy checkpoint.')
        if model.adapters_enabled!=(method in POLICY_METHODS and method!='no-adapter'): raise ValueError('Adapter architecture mismatch.')
        if phase=='meta' and ck['phase']!='joint': raise ValueError('Meta stage requires joint checkpoint.')
    else: model,policy,scaler,mine,norm=build(cfg,corpus,device,method)
    t=cfg['training']
    if method not in POLICY_METHODS:
        if phase!='all' or initial: raise ValueError('Supervised baselines support --phase all only.')
        if method=='transfer-semcom':
            warm_start(model,corpus,cfg,rng,device,t['warm_steps']); warm_start(model,corpus,cfg,rng,device,t['joint_steps'],'joint')
        else: warm_start(model,corpus,cfg,rng,device,t['fixed_baseline_steps'],'joint',mine if method=='deepsc' else None)
        checkpoint(out/'model.pt',model,policy,scaler,mine,norm,cfg,corpus,method,seed,'supervised'); return
    if phase=='meta' and not initial: raise ValueError('--phase meta requires --initial joint checkpoint.')
    if phase in ('all','warm','joint'):
        if phase=='joint' and (not initial or ck['phase']!='warm'): raise ValueError('--phase joint requires warm checkpoint.')
        if phase in ('all','warm'):
            if initial: raise ValueError('Warm/all must start without --initial.')
            warm_start(model,corpus,cfg,rng,device,t['warm_steps']); checkpoint(out/'warm.pt',model,policy,scaler,mine,norm,cfg,corpus,method,seed,'warm')
        if phase=='warm': return
        init_mine(model,mine,corpus,cfg,rng,device); calibrate_state(model,scaler,corpus,cfg,rng,device)
        scorer=Scorer(cfg,device); joint_pretrain(model,policy,scaler,mine,norm,corpus,cfg,rng,device,scorer,weights_for(cfg,method))
        checkpoint(out/'joint.pt',model,policy,scaler,mine,norm,cfg,corpus,method,seed,'joint')
        if phase=='joint': return
    else: scorer=Scorer(cfg,device)
    # Fresh deterministic phase-3 seed makes the same joint checkpoint comparable across methods.
    rng=np.random.default_rng(seed+300000); torch.manual_seed(seed+300000)
    if torch.device(device).type=='cuda': torch.cuda.manual_seed_all(seed+300000)
    meta_train(model,policy,scaler,mine,norm,corpus,cfg,rng,device,scorer,method,seed,out)
