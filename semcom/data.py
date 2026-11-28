"""Fit a training-only BPE tokenizer and save disjoint encoded splits."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import numpy as np
import torch
import sentencepiece as spm
from .utils import write_json
PAD, BOS, EOS, UNK = 0, 1, 2, 3


def normalize(s):
    return re.sub(r'\s+', ' ', s.strip())


def make_smoke_corpus(path, n=400):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    subjects = ['a cat','a dog','the man','the child','a bird','the woman','a student','a teacher']
    verbs = ['sees','finds','likes','holds','moves','reads','draws','hears']
    objects = ['the book','a ball','the tree','a cup','a red bag','a small box','the song','a picture']
    texts = [f'{s} {v} {o}' for s in subjects for v in verbs for o in objects]
    path.write_text('\n'.join(texts[:n])+'\n')


def prepare(input_path, output, cfg, seed=42):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    input_path = Path(input_path)
    # Text lines are deduplicated before splitting; reject blank lines.
    with input_path.open(encoding='utf-8') as f:
        lines = list(dict.fromkeys(s for line in f if (s := normalize(line))))
    if len(lines) < 30: raise ValueError('Need at least 30 distinct sentences.')
    rng = np.random.default_rng(seed); rng.shuffle(lines)
    a, b = int(.8*len(lines)), int(.9*len(lines))
    splits = {'train':lines[:a], 'validation':lines[a:b], 'test':lines[b:]}
    train_text = output/'tokenizer_train.txt'
    train_text.write_text('\n'.join(splits['train'])+'\n', encoding='utf-8')
    m=cfg['model']; prefix=output/'bpe'
    spm.SentencePieceTrainer.train(input=str(train_text), model_prefix=str(prefix),
        vocab_size=m['vocab_size'], model_type='bpe', pad_id=PAD, bos_id=BOS,
        eos_id=EOS, unk_id=UNK, character_coverage=1.0, hard_vocab_limit=False,
        shuffle_input_sentence=False, num_threads=1, minloglevel=2)
    tok=spm.SentencePieceProcessor(model_file=str(prefix)+'.model')
    if cfg['mode']=='research' and tok.vocab_size()!=m['vocab_size']:
        raise ValueError('Tokenizer failed to reach configured 30k vocabulary; use full corpus.')
    counts={}; hashes={}
    for name, texts in splits.items():
        ids=[]; kept=[]
        for s in texts:
            seq=tok.encode(s, out_type=int)
            if m['min_tokens']<=len(seq)<=m['max_tokens']:
                row=[BOS]+seq+[EOS]; row += [PAD]*(m['max_tokens']+2-len(row))
                ids.append(row); kept.append(s)
        if not ids: raise ValueError(f'Empty {name} split after tokenization.')
        arr=np.asarray(ids,dtype=np.int64); np.save(output/f'{name}.npy',arr)
        counts[name]=len(arr); hashes[name]=hashlib.sha256('\n'.join(kept).encode()).hexdigest()
    train_text.unlink()
    # Hash the original input without holding a second copy in RAM.
    h=hashlib.sha256()
    with input_path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    manifest=dict(mode=cfg['mode'], input_sha256=h.hexdigest(), split_seed=seed,
                  split_before_bpe_length_filter=[0.8,0.1,0.1], counts=counts,
                  text_split_sha256=hashes, vocab_size=tok.vocab_size(),
                  min_tokens=m['min_tokens'],max_tokens=m['max_tokens'],
                  tokenizer_sha256=hashlib.sha256((output/'bpe.model').read_bytes()).hexdigest())
    write_json(output/'manifest.json',manifest)
    return manifest


class Corpus:
    def __init__(self, directory, cfg):
        p=Path(directory); self.manifest=json.loads((p/'manifest.json').read_text())
        if self.manifest['mode'] != cfg['mode']: raise ValueError('Data/config mode mismatch.')
        if self.manifest['max_tokens'] != cfg['model']['max_tokens'] or self.manifest['min_tokens'] != cfg['model']['min_tokens']:
            raise ValueError('Data/config sequence length mismatch.')
        self.tokenizer=spm.SentencePieceProcessor(model_file=str(p/'bpe.model'))
        self.vocab_size=self.tokenizer.vocab_size()
        if cfg['mode']=='research' and self.vocab_size != cfg['model']['vocab_size']:
            raise ValueError('Data/config vocabulary mismatch.')
        self.arrays={k:np.load(p/f'{k}.npy',mmap_mode='r') for k in ('train','validation','test')}
    def sample(self, split, n, rng, replace=False):
        if not replace and n>len(self.arrays[split]): raise ValueError(f'{split}: need {n} distinct sentences.')
        return rng.choice(len(self.arrays[split]),size=n,replace=replace)
    def batch(self, split, indices, device):
        return torch.as_tensor(np.array(self.arrays[split][indices]),dtype=torch.long,device=device)
    def decode(self, rows):
        if torch.is_tensor(rows): rows=rows.detach().cpu().tolist()
        out=[]
        for row in rows:
            ids=[]
            for j in row:
                if j==EOS: break
                if j not in (PAD,BOS): ids.append(int(j))
            out.append(self.tokenizer.decode(ids))
        return out
