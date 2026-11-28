"""Held-out test protocols, feedback adaptation and measured complexity."""
from __future__ import annotations
import copy, math, time, json
from pathlib import Path
import numpy as np
import torch
from .channels import sample_task,trace
from .rollout import collect,assign_reward
from .training import restore,weights_for,freeze,POLICY_METHODS
from .policy import update
from .metrics import Scorer
from .digital import DigitalBaseline
from .utils import append_csv,write_json,environment,count_parameters,sync,temporary_seed
from .config import digest


def evaluate_predictions(corpus,scorer,tokens,generated,outages=None,failures=None):
    refs=corpus.decode(tokens); hyps=corpus.decode(generated); scores=scorer.score(refs,hyps)
    if outages is None: outages=np.zeros(len(refs),dtype=bool)
    if failures is None: failures=np.zeros(len(refs),dtype=bool)
    for key in scores: scores[key][outages|failures]=0.
    return scores,refs,hyps,outages,failures


def infer(model,policy,scaler,digital,tokens,tr,cfg,scorer,corpus,digital_seed=0):
    if digital is not None:
        gen,out,fail=digital.run(tokens,tr,digital_seed); return evaluate_predictions(corpus,scorer,tokens,gen,out,fail)
    # No reference scoring/reward is executed inside collect; metrics run offline after reception.
    b=collect(model,policy,scaler,tokens,tr,cfg,cfg['evaluation']['deterministic_policy'])
    return evaluate_predictions(corpus,scorer,tokens,b.generated)


def conditions(cfg,regime):
    e=cfg['evaluation']
    if regime=='snr':
        return [(f,s,None,e['nominal_csi_variance'],0) for f in ('rayleigh','rician') for s in e['snrs']]
    if regime=='ood':
        return [('nakagami',s,m,e['nominal_csi_variance'],0) for m in e['ood_m'] for s in e['id_snrs']]
    if regime=='csi':
        return [(f,e['csi_snr'],None,v,0) for f in ('rayleigh','rician') for v in e['csi_variances']]
    if regime=='adapt':
        return [('nakagami',s,m,e['nominal_csi_variance'],max(e['online_updates'])) for m in e['ood_m'] for s in e['id_snrs']]
    raise ValueError(regime)


def transfer_update(model,tokens,tr,opt,cfg):
    model.train(); ce,_,_=model.teacher(tokens,tr,model.zeros(len(tokens),tokens.device)); opt.zero_grad(); ce.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['policy']['grad_clip']); opt.step(); model.eval()


def online_step(model,policy,scaler,mine,norm,tokens,tr,cfg,scorer,corpus,method,opt=None):
    if policy is not None:
        b=collect(model,policy,scaler,tokens,tr,cfg)
        assign_reward(b,mine,norm,scorer,corpus,weights_for(cfg,method)); update(policy,b,cfg,td=True)
    else: transfer_update(model,tokens,tr,opt,cfg)


def run_evaluation(cfg,corpus,device,method,seed,checkpoint_path,out,regimes,save_predictions=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if method=='huffman-ldpc':
        digital=DigitalBaseline(corpus,cfg); model=policy=scaler=mine=norm=None
    else:
        if not checkpoint_path: raise ValueError('Neural evaluation requires a trained checkpoint.')
        ck,model,policy,scaler,mine,norm=restore(checkpoint_path,corpus,device)
        if ck['config_hash']!=digest(cfg) or ck['method']!=method or ck['seed']!=seed: raise ValueError('Checkpoint method/config/seed mismatch.')
        if ck['phase'] not in ('meta','supervised'): raise ValueError('Evaluate a completed training checkpoint.')
        digital=None; freeze(model); freeze(mine)
    scorer=Scorer(cfg,device); h=cfg['policy']['horizon']; e=cfg['evaluation']; bfb=h*e['feedback_trajectories']; nq=e['sentences_per_task']
    write_json(out/'evaluation.json',dict(config=cfg,config_hash=digest(cfg),mode=cfg['mode'],method=method,seed=seed,environment=environment(device),data_manifest=corpus.manifest,checkpoint=str(checkpoint_path) if checkpoint_path else None))
    for regime in regimes:
        if regime=='adapt' and policy is None and method!='transfer-semcom': continue
        target=out/f'{regime}.csv'; raw=out/f'{regime}_predictions.jsonl'; target.unlink(missing_ok=True); raw.unlink(missing_ok=True)
        rows=[]
        # OOD and adaptation share their task/query draw at N_on=0, including support reservation.
        base={'snr':1000000,'ood':2000000,'adapt':2000000,'csi':3000000}[regime]+seed*10000
        for ci,(family,snr,m,csi,nupdates) in enumerate(conditions(cfg,regime)):
            for ti in range(e['tasks_per_condition']):
                taskseed=base+ci*100+ti; rng=np.random.default_rng(taskseed)
                task=sample_task(cfg,rng,family=family,snr=snr,m=m or 1.5,csi=csi)
                reserve=max(e['online_updates'])*bfb if regime in ('ood','adapt') else 0
                ids=corpus.sample('test',reserve+nq,rng); qids=ids[reserve:]; query=corpus.batch('test',qids,device)
                qtrace=trace(task,math.ceil(nq/h),h,cfg,rng,device)[:nq]
                if regime=='adapt':
                    local_policy=copy.deepcopy(policy) if policy is not None else None
                    local_model=model if policy is not None else copy.deepcopy(model).requires_grad_(True)
                    opt=torch.optim.AdamW(local_model.parameters(),lr=cfg['training']['transceiver_lr'],weight_decay=cfg['training']['weight_decay']) if policy is None else None
                    support=[(corpus.batch('test',ids[k*bfb:(k+1)*bfb],device),trace(task,e['feedback_trajectories'],h,cfg,rng,device)) for k in range(nupdates)]
                    checkpoints=set(e['online_updates'])
                else: local_policy=policy; local_model=model; opt=None; support=[]; checkpoints={0}
                for k in range(nupdates+1):
                    if k:
                        with temporary_seed(taskseed+5000+k,device): online_step(local_model,local_policy,scaler,mine,norm,*support[k-1],cfg,scorer,corpus,method,opt)
                    if k not in checkpoints: continue
                    accum={key:[] for key in ('bleu1','bleu4','similarity')}; allout=[]; allfail=[]
                    with temporary_seed(taskseed+4000,device):
                        for start in range(0,nq,32):
                            sl=slice(start,start+32)
                            scores,refs,hyps,outage,fail=infer(local_model,local_policy,scaler,digital,query[sl],qtrace[sl],cfg,scorer,corpus,taskseed+start)
                            for key,val in scores.items(): accum[key].extend(val.tolist())
                            allout.extend(outage.tolist()); allfail.extend(fail.tolist())
                            if save_predictions:
                                with raw.open('a',encoding='utf-8') as f:
                                    for j,(ref,hyp) in enumerate(zip(refs,hyps)):
                                        f.write(json.dumps(dict(mode=cfg['mode'],method=method,seed=seed,regime=regime,family=family,snr_db=snr,m=m,csi_variance=csi,task=ti,updates=k,sentence_id=int(qids[start+j]),reference=ref,hypothesis=hyp,bleu4=float(scores['bleu4'][j]),similarity=float(scores['similarity'][j]),outage=bool(outage[j]),decode_failure=bool(fail[j])),ensure_ascii=False)+'\n')
                    rows.append(dict(mode=cfg['mode'],method=method,seed=seed,regime=regime,family=family,snr_db=snr,m='' if m is None else m,csi_variance=csi,task=ti,task_seed=taskseed,rho=task.rho,k_db=task.k_db,updates=k,feedback_sentences=k*bfb,n=nq,bleu1=float(np.mean(accum['bleu1'])),bleu4=float(np.mean(accum['bleu4'])),similarity=float(np.mean(accum['similarity'])),outage_rate=float(np.mean(allout)),decode_failure_rate=float(np.mean(allfail))))
                append_csv(target,rows); rows=[]
        print(f'{method}/{seed}: {regime} complete -> {target}',flush=True)


def benchmark(cfg,corpus,device,method,seed,checkpoint_path,out):
    if method=='huffman-ldpc': raise ValueError('Table V covers neural methods only.')
    ck,model,policy,scaler,mine,norm=restore(checkpoint_path,corpus,device)
    if ck['config_hash']!=digest(cfg) or ck['method']!=method or ck['seed']!=seed: raise ValueError('Checkpoint method/config/seed mismatch.')
    freeze(model); freeze(mine); rng=np.random.default_rng(seed+900000); e=cfg['evaluation']; h=cfg['policy']['horizon']; bfb=h*e['feedback_trajectories']
    task=sample_task(cfg,rng,family='rayleigh',snr=3,csi=0); ix=corpus.sample('test',1+bfb*max(e['online_updates']),rng); toks=corpus.batch('test',ix[:1],device); tr=trace(task,1,1,cfg,rng,device)
    def fn(): return collect(model,policy,scaler,toks,tr,cfg,e['deterministic_policy'])
    for _ in range(e['timing_warmup']): fn()
    times=[]
    for _ in range(e['timing_repeats']):
        sync(device); start=time.perf_counter(); fn(); sync(device); times.append((time.perf_counter()-start)*1000)
    # Profiler FLOPs are partial operator counts; report limitations rather than pretend exact coverage.
    flops=None; note='Profiler counts only supported operators (not an exact architecture-wide FLOP count).'
    try:
        acts=[torch.profiler.ProfilerActivity.CPU]
        if torch.device(device).type=='cuda': acts.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=acts,with_flops=True) as prof: fn(); sync(device)
        flops=int(sum(x.flops or 0 for x in prof.key_averages()))
    except Exception as exc: note+=f' Profiling failed: {type(exc).__name__}.'
    base=dict(mode=cfg['mode'],method=method,seed=seed,model_params=count_parameters(model),policy_params=count_parameters(policy) if policy else 0,mine_params=count_parameters(mine),online_params=count_parameters(policy) if policy else count_parameters(model) if method=='transfer-semcom' else 0,profiler_supported_flops=flops,flops_note=note,inference_ms=float(np.mean(times)),inference_repeats=len(times),environment=environment(device),adaptation_ms={},update_only_ms={})
    if policy is not None or method=='transfer-semcom':
        scorer=Scorer(cfg,device); support=[(corpus.batch('test',ix[1+k*bfb:1+(k+1)*bfb],device),trace(task,e['feedback_trajectories'],h,cfg,rng,device)) for k in range(max(e['online_updates']))]
        for n in [v for v in e['online_updates'] if v]:
            elapsed=[]; updates=[]
            for rep in range(e['adaptation_timing_repeats']+1):
                local_policy=copy.deepcopy(policy) if policy is not None else None; local_model=model if policy is not None else copy.deepcopy(model).requires_grad_(True)
                opt=torch.optim.AdamW(local_model.parameters(),lr=cfg['training']['transceiver_lr']) if policy is None else None
                full=only=0.
                for tokens,tt in support[:n]:
                    sync(device); start=time.perf_counter()
                    if local_policy is not None:
                        b=collect(local_model,local_policy,scaler,tokens,tt,cfg); assign_reward(b,mine,norm,scorer,corpus,weights_for(cfg,method)); sync(device); middle=time.perf_counter(); update(local_policy,b,cfg,td=True)
                    else: middle=start; transfer_update(local_model,tokens,tt,opt,cfg)
                    sync(device); end=time.perf_counter(); full+=(end-start)*1000; only+=(end-middle)*1000
                if rep: elapsed.append(full); updates.append(only)
            base['adaptation_ms'][str(n)]=float(np.mean(elapsed)); base['update_only_ms'][str(n)]=float(np.mean(updates))
    base['timing_scope']='Full adaptation includes reconstruction, reward and gradients for policy methods; excludes external feedback acquisition/signaling. Update-only excludes reward/reconstruction.'
    write_json(Path(out)/'complexity.json',base); return base
