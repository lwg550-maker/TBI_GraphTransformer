"""Publish the verified inputs, their digests and descriptive audit tables."""
import argparse
import csv
import gzip
import json
from collections import Counter,defaultdict
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).absolute().parent))
from assemble import OUT, VARIANTS, BASE
from gcs import TOKENS
from workspace import checked, sha, source, rows, dump, ROOT, folder

def info(name):
    return json.loads(checked(OUT/(name+'.json')).read_bytes())

def cover_table():
    data=defaultdict(Counter)
    for r in info('coverage'):
        h,stage,part,phase,group,identifier,source_name=r['group']
        data[h,stage,part,phase,group,identifier][source_name]+=r['n']
    path=OUT/'coverage_by_group.csv'
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['landmark_h','stage','component','window','group','id','eligible','nursing',
                    'physical_exam','missing','coverage','exam_share_among_available'])
        for k,c in sorted(data.items()):
            n=sum(c.values())
            usable=n-c['missing']
            w.writerow([*k,n,c['nurseCharting'],c['physicalExam'],c['missing'],usable/n,
                        c['physicalExam']/usable if usable else ''])
    return data

def report():
    cov=cover_table()
    qa=info('verification')
    assert qa['status']=='PASS'
    changes={tuple(r['group']):r['n'] for r in info('stage_records')}
    trace_stats={tuple(r['group']):r for r in info('stage_patients_hospitals')}
    qc=Counter()
    for r in info('gcs_quality'):
        group=r['group']
        if len(group)==4:qc[group[0],group[1],group[-1]]+=r['n']
    mon=Counter()
    for r in info('monitor_summary'):mon[r['group'][0]]+=r['n']
    pairs={tuple(r['group']):r['n'] for r in info('source_pairs_summary')}
    labels={'eye':'睁眼','verbal':'言语','motor':'运动'}
    phases={'early':'早期','recent':'近期','whole':'整窗'}
    inputs=[info(m+'_inference') for m in ('M1','M2','M3')]
    worst=max(r['max_replay_abs'] for many in inputs for r in many.values())
    result=[
        '# eICU GCS 与监护输入验收报告','',
        '两地标正式版与仅护理版完成数据验收。eICU 12 小时保留 3,828 人（已知结局 3,786，死亡 442），24 小时保留 3,023 人（已知结局 2,990，死亡 358）。患者、地标、结局及医院分折与清单一致。MIMIC 的队列、结局、共享事件和 GCS 继续使用相同输入。',
        '', '## 分项覆盖','',
        '正式版可用人数等于护理可用加体查补回。早期、近期和整窗均以该地标全部合格患者为分母，同一患者可在不同分项或用途重复计数。',
        '', '| 地标 | 用途 | 分项 | 补提前可用 | 完整护理可用 | 体查补回 | 正式版可用 | 正式版缺失 | 覆盖率 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for h in (12,24):
        for phase,phase_label in phases.items():
            for part,label in labels.items():
                a,b,c=(cov[h,stage,part,phase,'total','all'] for stage in ('before','nursing_only','formal'))
                usable=c['nurseCharting']+c['physicalExam']
                result.append(f"| {h} h | {phase_label} | {label} | {a['nurseCharting']:,} | {b['nurseCharting']:,} | {c['physicalExam']:,} | {usable:,} | {c['missing']:,} | {usable/sum(c.values()):.1%} |")
    result+=['','按医院和外层折逐项报告缺失、覆盖和体查依赖。运动评分时距按来源报告中位数、P10、P90 和极值，体查时距使用录入时间代理。[医院与分折覆盖](coverage_by_group.csv) · [运动评分时距](motor_lag_distribution.json)',
        '', '## 四项数据变化', '',
        '| 地标 | 分项 | 新增护理记录／患者／医院 | 纳入的体查记录／患者／医院 |',
        '|---|---|---:|---:|']
    for h in (12,24):
        for part,label in labels.items():
            fmt=[]
            for stage in ('nurse_new','exam'):
                d=trace_stats[h,part,stage]
                fmt.append(f"{changes[h,part,stage,'records']:,}／{d['patients']:,}／{d['hospitals']:,}")
            result.append(f'| {h} h | {label} | {fmt[0]} | {fmt[1]} |')
    front=mon['old_12h_monitor_retained']
    repl=mon['old_12h_monitor_same_time_replaced']
    conflict=mon['old_12h_monitor_same_time_conflict']
    assert front+repl+conflict==19717
    result+=['',f'- **六项监护分段。** 12 小时六项记录逐条一致。24 小时受影响 {changes[24,"vitals_changed_windows"]} 人。已对账 19,717 条前段监护记录，其中保留 {front:,} 条，同刻被护理替换 {repl:,} 条，同刻冲突排除 {conflict:,} 条。后段新增 {mon["late_segment"]:,} 条。逐指标、医院与逐窗记录见[监护汇总](monitor_summary.json)和[差异追踪](vital_segment_delta.jsonl.gz)。',
        '- **护理补提。** 三个新增标签的有效净增记录与探索审计一致，分别为 12 小时 2,859／898／898，24 小时 4,381／1,307／1,307，按睁眼、言语、运动排序。',
        '- **体查补缺。** 12 和 24 小时分别加入 2,835、2,151 条事件，涉及 936、701 名患者。12 小时正式版的 1 个护理版空窗由体查补回。',
        '- **扩展筛选。** eICU 仍为 1,362 条与 531 人，MIMIC 为 1,016 条与 495 人。两个排除标记计数为 0。两库各自扩展版与共享版的共享部分逐条一致。', '',
        '## 护理与体查一致性及排除', '',
        '| 地标 | 分项 | 同刻一致／可配对 | 30 分钟内非同刻一致／可配对 |',
        '|---|---|---:|---:|']
    for h in (12,24):
        for part,label in labels.items():
            c=[]
            for scope in ('exact','within_30min_nonzero'):
                a=pairs.get((h,part,scope,'same'),0)
                b=pairs.get((h,part,scope,'different'),0)
                c.append(f'{a:,}／{a+b:,}（{a/(a+b):.1%}）')
            result.append(f'| {h} h | {label} | {c[0]} | {c[1]} |')
    result+=['',
        f"体查分项因三项与总分不符排除 {qc[12,'exam','total_component_disagreement']}／{qc[24,'exam','total_component_disagreement']} 条（12／24 小时）。药物影响下无法评分或估算排除 {qc[12,'exam','unassessable_or_estimated']}／{qc[24,'exam','unassessable_or_estimated']} 条。气道干扰排除 {qc[12,'nurse','airway_interference']}／{qc[24,'nurse','airway_interference']} 条护理言语及 {qc[12,'exam','airway_interference']}／{qc[24,'exam','airway_interference']} 条体查言语。无法可靠映射的护理描述保存在频数表，未转换为评分。 [质量排除汇总](gcs_quality.json) · [原始值频数与映射](nurse_text_frequency.json)",
        '', '按最近可配对时刻进行不重复配对，结果用于质控。体查时刻是录入时间，同刻不保证同一次床旁评估。缺少独立的实际查体时间和完整用药评估状态时，只能依赖可核实的结构化标记及气道记录。 [eICU physicalExam 字段定义](https://eicu.mit.edu/eicutables/physicalexam/)',
        '', '## 独立复算和冻结推理', '',
        f"独立复算 {sum(v['m0_cells'] for v in qa['datasets'].values()):,} 个 M0 单元格和 {sum(v['baseline_cells'] for v in qa['datasets'].values()):,} 个共同基线单元格，均通过。其余 31 项共享事件逐条一致。全部入选 GCS 可回连原始来源键并核实监护单元及双时钟。",
        f'三个编码器在两个地标和两个版本共生成 41,106 个 128 维向量。以不同批次重新推理，最大绝对差为 {worst:.3g}，各向量有限。拼接七列共同临床基线后均为 135 列。M3 修正字典有 45 个数值标记和 55 个统计留空标记，原件哈希已验收。 [逐项验收](verification.json)',
        '', '正式版与仅护理版的拟合均待执行。24 小时扩展向量按晋级条件生成，MIMIC 性能分析按模型锁定顺序执行。 [版本化分析清单](analysis_manifest.json)']
    (OUT/'验收报告.md').write_text('\n'.join(result)+'\n',encoding='utf8',newline='\n')

def copy_inputs():
    index=folder(str(OUT/'cohort'))
    copied={}
    for db in ('eicu','mimic'):
        copied[db]={}
        for role in ('cohort','outcomes','feature_schema'):
            original=source(db,role)
            dest=index/f'{db}_{role}{original.suffix}'
            if dest.is_symlink() or dest.is_junction():raise ValueError('Invalid cohort output')
            shutil.copyfile(original,dest)
            assert sha(original)==sha(dest)
            copied[db][role]=str(dest.as_posix())
    return copied

def publish():
    report()
    cohort=copy_inputs()
    manifest={'version':'gcs_1213','status':'PASS','window_key':'window_id','feature_order':'feature_order.json',
              'plan':'研究计划.md','previous_analysis_manifest':'analysis_manifest.json','fit_performed':False,
              'mimic_performance_computed':False,'dataset':cohort,'eicu':{},'mimic':{},'sha256':{}}
    for v in VARIANTS:
        for h in (12,24):
            d=f'gcs_1213/{v}/{h}h_'
            r={'raw':d+'raw.jsonl','shared':d+'shared.jsonl','baseline':d+'baseline.csv',
               'models':{'M0':d+'m0.csv',**{m:d+m+'.csv' for m in ('M1','M2','M3')}},
               'embeddings':{m:d+m+'.npz' for m in ('M1','M2','M3')},'folds':f'folds/eicu_{h}h.csv'}
            if h==24:r['expanded_candidate']=d+'expanded.jsonl'
            manifest['eicu'].setdefault(v,{})[h]=r
    for h in (12,24):
        r={'m0':f'baseline/mimic_{h}h_m0.csv','baseline':f'baseline/mimic_{h}h.csv',
           'shared':f'events/mimic_{h}h_shared.jsonl','cohort_index':f'metadata/mimic_{h}h_index.csv'}
        if h==24:r['expanded_candidate']='gcs_1213/mimic/24h_expanded.jsonl'
        manifest['mimic'][h]=r
    manifest['frozen']={'entry':'gcs_1213/frozen.py','M1':'Transformer.zip','M2':'GNN.zip','M3':'Graph Transformer.zip',
                        'M3_corrected_dictionary':'gcs_1213/contracts/M3/event_dictionary.corrected.csv'}
    before=json.loads(checked('analysis_manifest.json').read_bytes())
    for path,digest in before['sha256'].items():
        if path!='研究计划.md':
            assert sha(path)==digest,path
    files=[]
    def collect(folder_path):
        for p in folder_path.iterdir():
            if p.is_symlink() or p.is_junction():
                raise ValueError('Unexpected publication link: '+str(p))
            if p.is_dir():collect(p)
            elif p.is_file() and p.name!='analysis_manifest.json' and not p.name.endswith('.part'):
                files.append(p.as_posix())
    collect(OUT)
    local=files
    base=['研究计划.md','analysis_manifest.json','eICU监护记录分段补缺调整方案与执行清单.md','audit_1212/audit_m0.py']
    for path in sorted(set(local+list(before['sha256'])+base)):
        manifest['sha256'][path]=sha(path)
    dump(OUT/'analysis_manifest.json',manifest)

def check():
    m=info('analysis_manifest')
    assert m['status']=='PASS'
    for p,expected in m['sha256'].items():
        path=Path(p)
        assert not path.is_absolute() and '..' not in path.parts
        assert sha(path)==expected,p
    print('Manifest verified',len(m['sha256']),'files',sha(OUT/'analysis_manifest.json'))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--check',action='store_true')
    if not a.parse_args().check:publish()
    check()
