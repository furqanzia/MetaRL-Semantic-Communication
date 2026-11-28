"""Run selected experiments, with explicit seeds and actual-result-only reporting."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semcom.cli import main
from semcom.config import load_config
from semcom.training import METHODS,ABLATIONS


def run():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/paper.yaml'); p.add_argument('--data',required=True); p.add_argument('--out',default='runs/paper'); p.add_argument('--device',default='auto'); p.add_argument('--seeds',nargs='+',type=int); p.add_argument('--methods',nargs='+',choices=METHODS+ABLATIONS,default=METHODS); p.add_argument('--ablations',action='store_true'); p.add_argument('--benchmark',action='store_true'); p.add_argument('--save-predictions',action='store_true'); p.add_argument('--skip-training',action='store_true',help='Use existing, completed checkpoints; verified on evaluation.'); a=p.parse_args()
    cfg=load_config(a.config); root=Path(a.out); methods=list(dict.fromkeys(a.methods+(ABLATIONS if a.ablations else [])))
    # No-Meta aliases the matched RL-NoMeta algorithm. Run independently only when requested.
    seeds=a.seeds or cfg['seeds']
    for seed in seeds:
        common=['--config',a.config,'--data',a.data,'--seed',str(seed),'--device',a.device]
        meta_dir=root/'meta-rl'/str(seed)
        if not a.skip_training:
            if 'meta-rl' in methods:
                main(['train',*common,'--method','meta-rl','--out',str(meta_dir)])
            elif any(m in methods for m in ('rl-nometa','reptile-rl','no-meta','inner-1','inner-5')):
                main(['train',*common,'--method','meta-rl','--phase','warm','--out',str(meta_dir)])
                main(['train',*common,'--method','meta-rl','--phase','joint','--initial',str(meta_dir/'warm.pt'),'--out',str(meta_dir)])
            for m in methods:
                if m in ('meta-rl','huffman-ldpc'):continue
                out=root/m/str(seed); args=['train',*common,'--method',m,'--out',str(out)]
                if m in ('rl-nometa','reptile-rl','no-meta','inner-1','inner-5'): args+=['--phase','meta','--initial',str(meta_dir/'joint.pt')]
                main(args)
        for m in methods:
            out=root/m/str(seed); args=['evaluate',*common,'--method',m,'--out',str(out)]
            if m!='huffman-ldpc': args+=['--checkpoint',str(out/'model.pt')]
            if m in ABLATIONS: args+=['--regimes','snr','ood']
            elif m not in ('meta-rl','rl-nometa','reptile-rl','transfer-semcom'): args+=['--regimes','snr','ood']
            if a.save_predictions: args+=['--save-predictions']
            main(args)
            if a.benchmark and m in METHODS and m!='huffman-ldpc': main(['benchmark',*common,'--method',m,'--checkpoint',str(out/'model.pt'),'--out',str(out)])
    main(['report','--runs',str(root),'--out',str(root/'report'),'--mode',cfg['mode']])
if __name__=='__main__': run()
