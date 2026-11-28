from __future__ import annotations
import argparse,json
from pathlib import Path
from .config import load_config
from .utils import device_for,seed_all
from .data import prepare,make_smoke_corpus,Corpus
from .training import METHODS,ABLATIONS,run_training
from .evaluation import run_evaluation,benchmark
from .report import report


def main(argv=None):
    p=argparse.ArgumentParser(prog='semcom'); sub=p.add_subparsers(dest='cmd',required=True)
    def config_args(q): q.add_argument('--config',default='configs/paper.yaml')
    q=sub.add_parser('prepare'); config_args(q); q.add_argument('--input',required=True); q.add_argument('--output',required=True); q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('make-smoke-data'); q.add_argument('--output',required=True)
    for name in ('train','evaluate','benchmark'):
        q=sub.add_parser(name); config_args(q); q.add_argument('--data',required=True); q.add_argument('--method',choices=METHODS+ABLATIONS,required=True); q.add_argument('--seed',type=int,default=42); q.add_argument('--device',default='auto'); q.add_argument('--out',required=True)
        if name=='train': q.add_argument('--phase',choices=['all','warm','joint','meta'],default='all'); q.add_argument('--initial')
        else: q.add_argument('--checkpoint')
        if name=='evaluate': q.add_argument('--regimes',nargs='+',choices=['snr','ood','csi','adapt'],default=['snr','ood','csi','adapt']); q.add_argument('--save-predictions',action='store_true')
    q=sub.add_parser('report'); q.add_argument('--runs',required=True); q.add_argument('--out',required=True); q.add_argument('--mode',choices=['research','smoke'],default='research'); q.add_argument('--early-interactions',type=int,default=120000)
    a=p.parse_args(argv)
    if a.cmd=='make-smoke-data': make_smoke_corpus(a.output); return
    if a.cmd=='report': report(a.runs,a.out,a.mode,a.early_interactions); return
    cfg=load_config(a.config)
    if a.cmd=='prepare': print(json.dumps(prepare(a.input,a.output,cfg,a.seed),indent=2)); return
    device=device_for(a.device); seed_all(a.seed,cfg['training']['torch_threads']); corpus=Corpus(a.data,cfg)
    if a.cmd=='train': run_training(cfg,corpus,device,a.method,a.seed,a.out,a.phase,a.initial)
    elif a.cmd=='evaluate': run_evaluation(cfg,corpus,device,a.method,a.seed,a.checkpoint,a.out,a.regimes,a.save_predictions)
    else: print(json.dumps(benchmark(cfg,corpus,device,a.method,a.seed,a.checkpoint,a.out),indent=2))

if __name__=='__main__': main()
