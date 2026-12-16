"""Offline reproducibility checks for the locked TBI predictions. Research use only.

Inputs are CLEANED landmark windows. Eligibility, source adjudication, time
conversion, canonical units and duplicate/conflict handling precede this API.
The CLI accepts one JSON object. It never opens a database or a network socket.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / 'spec'
STUDY = ROOT / 'sources/study'
ORDER = json.loads((STUDY / 'feature_order.json').read_bytes())
LABELS = json.loads((SPEC / 'concepts.json').read_bytes())
SHARED = {k for k, row in LABELS.items() if row['group'] != 'expanded'}
PERIODIC = {k for k in SHARED if LABELS[k]['group']=='vital' and 'respiratory_rate' not in k}
M3_SHA = json.loads((SPEC/'encoder_sha256.json').read_bytes())['Graph Transformer']
BASE = ORDER['M3'][:7]
sys.path.insert(0, str(ROOT/'sources/eicu_cohort'))
from m0_122 import group_concepts, summarize

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def number(x):
    return type(x) in (float,int) and math.isfinite(x)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def parameters(zip_path):
    manifest = json.loads((SPEC/'parameter_hashes.json').read_bytes())
    with ZipFile(zip_path) as z:
        for name, sha in manifest.items():
            require(z.namelist().count(name)==1 and digest(z.read(name))==sha,
                    'Supplementary Data 1 identity check failed: '+name)
        return json.loads(z.read('model_parameters.json'))

def encoder(path):
    """Run only repository source. Never extract or execute software in the supplied ZIP."""
    import torch
    path = Path(path)
    if path.suffix.lower()=='.zip':
        with ZipFile(path) as z:
            require(z.namelist().count('encoder.pt')==1, 'Expected one encoder.pt')
            raw = z.read('encoder.pt')
    else:
        raw = path.read_bytes()
    require(digest(raw) == M3_SHA, 'Not the locked M3 checkpoint')
    sys.path.insert(0,str(ROOT/'encoders/M3'))
    import inference
    require(Path(inference.__file__).resolve()==ROOT/'encoders/M3/inference.py','Unexpected module')
    torch.set_num_threads(1)
    model, contract = inference.load_inference_model(io.BytesIO(raw), device='cpu')
    require(contract['embedding_width']==128 and set(LABELS)<=set(contract['vocabulary']),
            'Inconsistent encoder contract')
    def embed(packet):
        prepared = inference.prepare_window(packet,contract)
        result = inference.predict(model,[prepared],mortality=False)[0]
        v = result['embedding']
        require(len(v)==128 and all(map(number,v)), 'Invalid M3 features')
        require(result['visible_events']==len(packet['events']), 'Encoder lost or duplicated input')
        return v
    return embed

def features(packet, expanded=False):
    h = packet['landmark_h']
    require(type(h)==int and h in (12,24) and (not expanded or h==24), 'Invalid landmark or version')
    require(number(packet['age']) and packet['age']>=18, 'Expected adult age in years')
    require(type(packet['sex'])==int and packet['sex'] in (-1,0,1), 'Sex must be -1, 0 or 1')
    require(isinstance(packet['events'],list), 'Expected a list of events')
    events, unique = [], set()
    for e in packet['events']:
        c,t,r,x = (e[k] for k in ('concept','occurred_s','recorded_s','value'))
        require(c in (LABELS if expanded else SHARED), 'Unexpected concept or input version')
        require(number(t) and number(r) and 0<=t<=r<=h*3600, 'Invalid dual clocks')
        require(e.get('unit',LABELS[c]['unit'])==LABELS[c]['unit'], 'Pass measurements in canonical units')
        if c in SHARED or LABELS[c]['unit']:
            require(number(x),'Expected a finite value')
        else:
            require(x is None,'Event flags use null values')
        if c.startswith('obs:gcs_'):
            limit={'gcs_motor':6,'gcs_eye':4,'gcs_verbal':5}[c.split(':')[1]]
            require(x==int(x) and 1<=x<=limit,'Invalid GCS score')
        key=(c,t,r)
        require(key not in unique,'Resolve duplicates and conflicting versions before scoring')
        unique.add(key)
        events.append(e)
    # Early, recent and whole-window gaps were filled BEFORE this interface.
    # The final union of nursing and triggered exams is required.
    events.sort(key=lambda e:(e['concept'],e['occurred_s'],e['recorded_s']))
    shared = [e for e in events if e['concept'] in SHARED]
    row = summarize(shared,group_concepts(SHARED),packet['age'],packet['sex'],h,True,True)
    require(set(row)==set(ORDER['M0']) and len(row)==129, 'M0 schema mismatch')
    groups = {}
    encoded = []
    for e in events:
        source = e.get('source')
        require(isinstance(source,str) and source.strip(), 'Specify event source')
        if source=='data_float_h':
            require(type(e.get('code'))==int, 'Supply numeric SICdb DataID in code')
        periodic = ((source=='vitalPeriodic' and e['concept'] in PERIODIC)
                    or (source=='data_float_h' and e['code'] not in (725,704,705,706)))
        if periodic:
            groups.setdefault(e['concept'],[]).append(e)
        else:
            encoded.append(e)
    for seq in groups.values():
        i=0
        while i<len(seq):
            encoded.append(seq[i])
            j=i+1
            while j<len(seq) and seq[j]['occurred_s']<=seq[i]['occurred_s']+3600:
                j+=1
            i=max(i+1,j-1)
    encoded.sort(key=lambda e:(e['occurred_s'],e['recorded_s'],e['concept']))
    return row,{'landmark_h':h,'events':encoded}


def probability(model, values, expected):
    cols=model['columns']
    require(cols==expected and len(values)==len(cols)==len(model['coefficient']), 'Model column mismatch')
    unscaled=set(model['kept_unscaled'])
    means, scales, medians = (model['training_'+s] for s in ('mean','sd','median'))
    require(len(cols)-len(unscaled)==len(means)==len(scales)==len(medians), 'Invalid preprocessing arrays')
    j=0
    terms=[]
    for name,x,b in zip(cols,values,model['coefficient'],strict=True):
        if name in unscaled:
            require(number(x) and x in ((-1,0,1) if name=='sex' else (0,1)), 'Invalid indicator')
        else:
            if x is None:
                require(not name.startswith('M3_emb_'), 'An embedding cannot be imputed')
                x=medians[j]
            require(number(x) and scales[j]>0, 'Invalid predictor or scale')
            x=(x-means[j])/scales[j]
            j+=1
        terms.append(b*x)
    lp=math.fsum(terms)+model['risk_intercept']
    cal=model['calibration']
    z=cal['intercept']+cal['slope']*lp
    require(number(z),'Nonfinite calibrated logit')
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

def group(p,cuts):
    require(number(p) and 0<=p<=1 and len(cuts)==3 and 0<=cuts[0]<=cuts[1]<=cuts[2]<=1,
            'Invalid probability or cutoffs')
    return 1+sum(p>c for c in cuts)

def risk(packet, archive, embed=None, expanded=False):
    row,seq=features(packet,expanded)
    h=seq['landmark_h']
    block=archive[str(h)]
    models=block['models']
    m0=probability(models['M0/shared'],[row[c] for c in ORDER['M0']],ORDER['M0'])
    out={'landmark_h':h,'M0/shared':m0}
    if embed is None:
        require(not expanded,'Expanded scoring requires the M3 checkpoint')
        return out
    v=embed(seq)
    require(len(v)==128 and all(map(number,v)), 'Expected all 128 finite features')
    values=[row[c] for c in BASE]+list(v)
    name='M3/expanded' if expanded else 'M3/shared'
    out[name]=probability(models[name],values,ORDER['M3'])
    out['encoder_events']=len(seq['events'])
    if not expanded:
        out['M3_shared_Q']=group(out[name],block['M3_shared_Q'])
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window',type=Path,help='Clean full window JSON, before encoder subsampling')
    parser.add_argument('--parameters',required=True,type=Path,help='Supplementary Data 1 ZIP')
    parser.add_argument('--checkpoint',type=Path,help='Authorized M3 ZIP or encoder.pt. Omit for M0 only.')
    parser.add_argument('--expanded',action='store_true',help='24 h M3 comparator, no Q groups')
    args=parser.parse_args()
    case=json.loads(args.window.read_bytes())
    print(json.dumps(risk(case,parameters(args.parameters),
                          encoder(args.checkpoint) if args.checkpoint else None,args.expanded),
                     indent=2,allow_nan=False))

