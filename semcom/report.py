"""Aggregate measured CSVs only. Never populate publication plots with manuscript numbers."""
from __future__ import annotations
import csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
from .utils import write_json

LABELS={'meta-rl':'Proposed Meta-RL','rl-nometa':'RL-NoMeta','reptile-rl':'Reptile-RL','deepsc':'DeepSC','transfer-semcom':'Transfer-SemCom','neural-jscc':'Neural JSCC','huffman-ldpc':'Huffman–LDPC','no-meta':'No-Meta','no-adapter':'No-Adapter','no-mi':'No-MI','no-sim':'No-Sim','bleu-only':'BLEU-only','inner-1':'Inner = 1','inner-5':'Inner = 5'}
ORDER=['meta-rl','rl-nometa','reptile-rl','transfer-semcom','neural-jscc','deepsc','huffman-ldpc']
COLORS=['#101010','#d62728','#149c89','#e5a824','#1f77b4','#9467bd','#777777']
MARKERS=['o','s','^','v','P','D','X']

def mean_ci(values):
    x=np.asarray(values,dtype=float); n=len(x); mean=float(x.mean()); ci=float(t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n)) if n>1 else None
    return dict(mean=mean,ci95=ci,n_seeds=n)

def read_rows(root,filename):
    out=[]
    for p in sorted(Path(root).rglob(filename)):
        with p.open() as f: out.extend(csv.DictReader(f))
    return out

def aggregate(rows,keys,metric,filter_fn=lambda r:True):
    # Average within each independent seed first; then compute across-seed confidence intervals.
    seedgroups=defaultdict(list)
    seen=set()
    for r in rows:
        if not filter_fn(r): continue
        identity=tuple(r.get(k,'') for k in ('mode','method','seed','regime','family','snr_db','m','csi_variance','task','updates','iteration'))
        if identity in seen: raise ValueError(f'Duplicate result row: {identity}')
        seen.add(identity); key=tuple(r[k] for k in keys); seedgroups[key+(r['seed'],)].append(float(r[metric]))
    groups=defaultdict(list)
    for key,v in seedgroups.items(): groups[key[:-1]].append(float(np.mean(v)))
    return {key:mean_ci(v) for key,v in groups.items()}

def table_csv(path,rows):
    if not rows: return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def report(root,out,mode='research',early_interactions=120000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    # Refuse to mix incompatible modes/configurations/datasets.
    manifests=[]
    for p in Path(root).rglob('evaluation.json'):
        d=json.loads(p.read_text())
        if d['mode']==mode: manifests.append(d)
    if not manifests: raise ValueError(f'No {mode} evaluation manifests found.')
    if len({d['config_hash'] for d in manifests})!=1 or len({d['data_manifest']['tokenizer_sha256'] for d in manifests})!=1 or len({json.dumps(d['data_manifest'],sort_keys=True) for d in manifests})!=1:
        raise ValueError('Do not mix configurations or datasets in one report.')
    def load(name): return [r for r in read_rows(root,name) if r['mode']==mode]
    snr,ood,csi,adapt,conv=(load(x) for x in ('snr.csv','ood.csv','csi.csv','adapt.csv','convergence.csv'))
    if not snr: raise ValueError('No SNR measurements available.')
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42,'ps.fonttype':42})
    def finish(fig,name):
        if mode=='smoke': fig.suptitle('SMOKE TEST — NOT PAPER RESULTS',color='firebrick',fontsize=10)
        fig.tight_layout(rect=[0,0,1,.91]); fig.savefig(out/f'{name}.pdf',bbox_inches='tight'); fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    def line(ax,agg,method,xidx,filter_fn=lambda k:True):
        vals=sorted([(float(k[xidx]),v) for k,v in agg.items() if k[0]==method and filter_fn(k)])
        if not vals:return
        i=ORDER.index(method); x,y,err=zip(*[(a,b['mean'],b['ci95'] if b['ci95'] is not None else 0) for a,b in vals]); have_ci=all(v['ci95'] is not None for _,v in vals)
        ax.errorbar(x,y,yerr=err if have_ci else None,color=COLORS[i],marker=MARKERS[i],linewidth=2 if i==0 else 1.3,markersize=4,capsize=2,label=LABELS[method])
    for metric,fig_name,ylab in [('bleu4','fig2_bleu_snr','BLEU-4'),('similarity','fig3_similarity_snr','Semantic similarity')]:
        agg=aggregate(snr,['method','family','snr_db'],metric); fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=True)
        for ax,f in zip(axes,['rayleigh','rician']):
            for method in ORDER: line(ax,agg,method,2,lambda k:k[1]==f)
            ax.set(title=f.capitalize()+' fading',xlabel='Average SNR (dB)',ylabel=ylab)
        handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=4,fontsize=8); finish(fig,fig_name)
    for dataset,xkey,name,xlabel in [(adapt,'updates','fig4_online_adaptation','Online updates'),(csi,'csi_variance','fig5_csi_robustness',r'CSI error variance $\sigma_e^2$')]:
        if not dataset: continue
        fig,axes=plt.subplots(1,2,figsize=(8,3.6))
        for ax,metric,ylab in zip(axes,['bleu4','similarity'],['BLEU-4','Semantic similarity']):
            agg=aggregate(dataset,['method',xkey],metric)
            for method in ORDER[:4]: line(ax,agg,method,1)
            ax.set(xlabel=xlabel,ylabel=ylab)
        handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=4,fontsize=8); finish(fig,name)
    if conv:
        fig,ax=plt.subplots(figsize=(6,3.6)); agg=aggregate(conv,['method','interactions'],'validation_bleu4',lambda r:int(r['interactions'])<=early_interactions)
        for method in ORDER[:3]: line(ax,agg,method,1)
        ax.set(xlabel='Cumulative sentence-level interactions',ylabel='Validation BLEU-4'); ax.legend(); finish(fig,'fig6_early_convergence')
        fig,ax=plt.subplots(figsize=(6,3.6)); agg=aggregate(conv,['method','interactions'],'validation_bleu4')
        for method in ORDER[:3]: line(ax,agg,method,1)
        ax.set(xlabel='Cumulative sentence-level interactions',ylabel='Validation BLEU-4'); ax.legend(); finish(fig,'fig6_full_convergence')
    eval_cfg=manifests[0]['config']['evaluation']; ids=set(eval_cfg['id_snrs'])
    tables=[]
    for regime,ds,metric,pred in [('ID',snr,'bleu4',lambda r:float(r['snr_db']) in ids),('SNR-shift',snr,'bleu4',lambda r:float(r['snr_db']) not in ids),('OOD',ood,'bleu4',lambda r:True),('OOD',ood,'similarity',lambda r:True)]:
        for (method,),stats in aggregate(ds,['method'],metric,pred).items(): tables.append(dict(mode=mode,method=method,regime=regime,metric=metric,**stats))
    table_csv(out/'table3_generalization.csv',[r for r in tables if r['method'] in ORDER]); table_csv(out/'table4_ablations.csv',[r for r in tables if r['method'] in ['meta-rl','rl-nometa','no-meta','no-adapter','no-mi','no-sim','bleu-only','inner-1','inner-5'] and r['regime']!='SNR-shift'])
    digital=[r for r in snr+ood if r['method']=='huffman-ldpc']; table_csv(out/'digital_outages.csv',digital)
    complexity=[]
    for p in sorted(Path(root).rglob('complexity.json')):
        c=json.loads(p.read_text())
        if c['mode']!=mode: continue
        complexity.append(dict(method=c['method'],seed=c['seed'],model_params=c['model_params'],policy_params=c['policy_params'],deployed_model_plus_policy=c['model_params']+c['policy_params'],mine_params=c['mine_params'],online_params=c['online_params'],profiler_supported_flops=c['profiler_supported_flops'],inference_ms=c['inference_ms'],adapt_1_ms=c['adaptation_ms'].get('1'),adapt_3_ms=c['adaptation_ms'].get('3'),adapt_5_ms=c['adaptation_ms'].get('5'),device=c['environment']['device'],gpu=c['environment']['gpu']))
    table_csv(out/'table5_complexity_per_seed.csv',complexity)
    expected=set(map(str,manifests[0]['config']['seeds'])); present=defaultdict(set)
    for r in snr: present[r['method']].add(r['seed'])
    missing={k:sorted(expected-present.get(k,set())) for k in ORDER if expected-present.get(k,set())}
    write_json(out/'report_manifest.json',dict(mode=mode,config_hash=manifests[0]['config_hash'],expected_seeds=sorted(expected),missing_snr_seeds_by_method=missing,warning='Only computed results included; absent conditions/seeds are not imputed. Smoke reports are not scientific results.'))
    print(f'Report saved to {out}; missing SNR seeds by method: {missing}',flush=True)
