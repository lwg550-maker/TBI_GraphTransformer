"""Shared fail-fast loader for frozen encoder inference."""
import csv
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).absolute().parent.parent))
from workspace import ROOT, checked, sha

VERSIONS = {'M1':'Transformer.zip','M2':'GNN.zip','M3':'Graph Transformer.zip'}
DICT = Path('gcs_1213/contracts/M3/event_dictionary.corrected.csv')
DICT_RECEIPT = DICT.with_suffix('.json')
STATS=('numeric_count','training_mean','training_sd')

def csv_rows(payload):
    reader=csv.DictReader(io.StringIO(payload))
    return reader.fieldnames,list(reader)

def expected_dictionary(raw_csv, contract):
    fields, table=csv_rows(raw_csv)
    tokens=contract['vocabulary']
    if len(tokens)!=100 or len(table)!=len(tokens) or len(set(tokens))!=len(tokens):
        raise ValueError('Frozen dictionary vocabulary size and uniqueness')
    scaling=contract['scaling']
    if len(scaling)!=45 or not set(scaling)<=set(tokens):
        raise ValueError('Frozen scaling vocabulary')
    for i,(token,row) in enumerate(zip(tokens,table,strict=True)):
        if row['concept']!=token or row['id']!=str(i+contract['concept_offset']):
            raise ValueError('Frozen original dictionary identity: '+token)
        if token in scaling:
            count,mean,sd=scaling[token]
            if type(count)!=int or count<1 or not math.isfinite(mean) or not math.isfinite(sd) or sd<=0:
                raise ValueError('Invalid frozen scales: '+token)
            row.update(zip(STATS,(str(count),repr(mean),repr(sd)),strict=True))
        else:
            row.update((s,'') for s in STATS)
    return fields,table

def verify_dictionary(payload, expected):
    fields, rows=csv_rows(payload)
    if fields!=expected[0] or len(rows)!=len(expected[1]):
        raise ValueError('Corrected dictionary layout')
    for r,e in zip(rows,expected[1],strict=True):
        for field in fields:
            if r[field]!=e[field]:
                raise ValueError(f"Corrected dictionary {e['concept']} {field}")

def verify_contract(contract, config, scaling):
    if json.loads(json.dumps(contract))!=config['contract']:
        raise ValueError('encoder.pt contract disagrees with run/run.json')
    if json.loads(json.dumps(contract['scaling']))!=scaling['scale']:
        raise ValueError('encoder.pt scales disagree with references/scaling.json')
    if contract['embedding_width']!=128:
        raise ValueError('Encoder width')

def matches(payload, expected, label):
    if hashlib.sha256(payload).hexdigest()!=expected:
        raise ValueError('Hash mismatch: '+label)

def open_frozen(model_id, export_dictionary=False):
    bundle = ROOT/'encoders'/model_id
    info=json.loads(checked('encoders/verification.json').read_bytes())[model_id]
    package=checked(VERSIONS[model_id])
    if sha(package)!=info['sha256']:
        raise ValueError('Archive hash mismatch')
    essential={'encoder.pt','release.json','run/run.json','references/scaling.json',
               'references/periodic/manifest.json'}
    with ZipFile(package) as z:
        for name in sorted(essential | {n for n in z.namelist() if n.endswith('.py')}):
            installed=checked(bundle/name).read_bytes()
            matches(installed,hashlib.sha256(z.read(name)).hexdigest(),name)
            if name in info['files']:
                matches(installed,info['files'][name],name)
        release=json.loads(z.read('release.json'))
        matches(z.read('encoder.pt'),release['encoder_sha256'],'release encoder.pt')
        matches(z.read('references/scaling.json'),release['scaling_sha256'],'release scaling.json')
        config=json.loads(z.read('run/run.json'))
        scaling=json.loads(z.read('references/scaling.json'))
        original=z.read('assets/event_dictionary.csv').decode('utf-8-sig') if model_id=='M3' else None
    sys.path.insert(0,str(bundle))
    api=importlib.import_module('inference')
    if Path(api.__file__).absolute()!=bundle/'inference.py':
        raise ValueError('Load one frozen package per process')
    model,contract=api.load_inference_model(bundle/'encoder.pt',device='cpu',mortality=False)
    verify_contract(contract,config,scaling)
    if model_id=='M3':
        expected=expected_dictionary(original,contract)
        if export_dictionary:
            for path in (DICT,DICT_RECEIPT,DICT.parent,DICT.parent.parent):
                if path.is_symlink() or path.is_junction():
                    raise ValueError('Dictionary path must stay inside workspace')
            DICT.parent.mkdir(parents=True,exist_ok=True)
            with DICT.open('w',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=expected[0],lineterminator='\n')
                writer.writeheader()
                writer.writerows(expected[1])
            DICT_RECEIPT.write_text(json.dumps({'zip_sha256':info['sha256'],
                'encoder_sha256':release['encoder_sha256'],'dictionary_sha256':sha(DICT)},indent=2)+'\n',encoding='utf8')
        receipt=json.loads(checked(DICT_RECEIPT).read_bytes())
        if receipt['zip_sha256']!=info['sha256'] or receipt['encoder_sha256']!=release['encoder_sha256']:
            raise ValueError('Dictionary belongs to a different freeze')
        payload=checked(DICT).read_bytes()
        matches(payload,receipt['dictionary_sha256'],'corrected dictionary')
        verify_dictionary(payload.decode('utf8'),expected)
    return api,model,contract

if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    open_frozen('M3',export_dictionary=True)
    print(checked(DICT),sha(DICT))
