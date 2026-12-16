"""Recompute all eICU frozen embeddings with a differently batched replay."""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).absolute().parent))

from frozen import open_frozen
from workspace import checked, rows, packets, dump, vitals
import numpy as np
import torch

BASE=Path('gcs_1213')
TOLERANCE=1e-5

def batches(samples,limit,width):
    start=0
    while start<len(samples):
        end=start+1
        max_length=1+len(samples[start][1][0])
        while end<len(samples) and end-start<limit:
            length=max(max_length,1+len(samples[end][1][0]))
            if (end-start+1)*length>width:break
            max_length=length
            end+=1
        yield samples[start:end]
        start=end

def score(api,model,samples,limit,width):
    result={}
    for batch in batches(samples,limit,width):
        for r in api.predict(model,batch,mortality=False):
            k=r['window_id']
            if k in result:raise ValueError('Duplicate window during inference')
            vector=np.asarray(r['embedding'],np.float32)
            if vector.shape!=(128,) or not np.isfinite(vector).all():
                raise ValueError('Invalid patient vector')
            result[k]=vector
    return result

def compare_input(a,b):
    assert a[0]==b[0] and a[1][2]==b[1][2]
    for x,y in zip(a[1][:2],b[1][:2],strict=True):
        np.testing.assert_array_equal(x,y)

def encoder_run(model_id):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    api,model,contract=open_frozen(model_id)
    periodic=set(vitals().values())
    report={}
    for h in (12,24):
        samples={}
        second={}
        aliases={}
        counts={}
        for mode in ('formal','nursing_only'):
            d=BASE/mode
            for p,q in zip(packets(d/f'{h}h_raw.jsonl'),packets(d/f'{h}h_shared.jsonl'),strict=True):
                w=p['window_id']
                x=api.prepare_window(p,contract,require_id=True,thin_concepts=periodic)
                y=api.prepare_window(q,contract,require_id=True)
                compare_input(x,y)
                assert y[1][2]==h and len(y[1][0])==len(q['events'])
                assert np.isfinite(y[1][1]).all()
                counts[w]=len(q['events'])
                if mode=='formal':
                    identifier=w
                else:
                    original=samples[w]
                    same=np.array_equal(x[1][0],original[1][0]) and np.array_equal(x[1][1],original[1][1])
                    identifier=w if same else mode+'/'+w
                aliases[mode,w]=identifier
                samples[identifier]=(identifier,x[1])
                second[identifier]=(identifier,y[1])
        all_samples=sorted(samples.values(),key=lambda a:(len(a[1][0]),a[0]))
        first=score(api,model,all_samples,16,2048)
        repeated=score(api,model,sorted(second.values(),key=lambda a:(len(a[1][0]),a[0]),reverse=True),11,1870)
        worst=max(float(np.max(np.abs(first[k]-repeated[k]))) for k in first)
        assert worst<=TOLERANCE,worst
        print(model_id,h,'replay',len(first),worst,flush=True)
        for mode in ('formal','nursing_only'):
            d=BASE/mode
            baseline=list(rows(d/f'{h}h_baseline.csv'))
            keys=[r['window_id'] for r in baseline]
            vectors=np.asarray([first[aliases[mode,k]] for k in keys],np.float32)
            lens=np.asarray([len(samples[aliases[mode,k]][1][0]) for k in keys])
            old=np.load(checked(f'features/eicu_{h}h_{model_id}.npz'),allow_pickle=False)
            old_vectors=dict(zip(old['window_id'],old['embedding'],strict=True))
            assert old_vectors.keys()==set(keys)
            changed=sum(float(np.max(np.abs(v-old_vectors[k])))>TOLERANCE for k,v in zip(keys,vectors,strict=True))
            stem=d/f'{h}h_{model_id}'
            for path in (stem.with_suffix('.csv'),stem.with_suffix('.npz')):
                if path.is_symlink() or path.is_junction():raise ValueError('Invalid output link')
            np.savez(stem.with_suffix('.npz'),window_id=np.array(keys),embedding=vectors,visible_events=lens,landmark_h=h)
            with stem.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
                writer=csv.writer(f,lineterminator='\n')
                writer.writerow([*baseline[0],*[f'{model_id}_emb_{i:03d}' for i in range(1,129)]])
                for r,v in zip(baseline,vectors,strict=True):
                    writer.writerow([*r.values(),*[format(float(i),'.9g') for i in v]])
            report[mode+str(h)]=dict(n=len(keys),inputs=135,embedding_dims=128,
                max_replay_abs=worst,changed_vector_vs_prior_above_1e_5=changed,empty=int(np.count_nonzero(lens==0)))
    dump(BASE/f'{model_id}_inference.json',report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('encoder',choices=('M1','M2','M3'))
    encoder_run(parser.parse_args().encoder)
