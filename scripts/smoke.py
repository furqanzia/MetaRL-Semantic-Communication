"""Complete offline integration check, all methods, in one Python process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semcom.cli import main

def run(root):
    root=Path(root); c='configs/smoke.yaml'; data=str(root/'data')
    main(['make-smoke-data','--output',str(root/'corpus.txt')]); main(['prepare','--config',c,'--input',str(root/'corpus.txt'),'--output',data])
    common=['--config',c,'--data',data,'--seed','42','--device','cpu']
    methods=['meta-rl','rl-nometa','reptile-rl','deepsc','transfer-semcom','neural-jscc','huffman-ldpc']
    for m in methods[:-1]:
        args=['train',*common,'--method',m,'--out',str(root/m/'42')]
        if m in ('rl-nometa','reptile-rl'): args+=['--phase','meta','--initial',str(root/'meta-rl/42/joint.pt')]
        main(args)
    for m in methods:
        args=['evaluate',*common,'--method',m,'--out',str(root/m/'42')]
        if m!='huffman-ldpc': args+=['--checkpoint',str(root/m/'42/model.pt')]
        main(args)
    main(['benchmark',*common,'--method','meta-rl','--checkpoint',str(root/'meta-rl/42/model.pt'),'--out',str(root/'meta-rl/42')])
    main(['report','--runs',str(root),'--out',str(root/'report'),'--mode','smoke'])
if __name__=='__main__': run(sys.argv[1] if len(sys.argv)>1 else 'runs/smoke')
