"""Audit frozen rows and export reviewer-facing uncertainty/error diagnostics."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t, ttest_rel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / 'outputs' / 'reports'
WEB = HERE / 'outputs/webqsp_b24'
CWQ = HERE / 'outputs/cwq_b24'
OUT = HERE / 'outputs/reviewer_diagnostics'
METRICS = ('answer_hit', 'answer_recall', 'proof_edge_recall', 'proof_complete')
INPUTS = {}

def read(path):
    raw = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    ids = [r['id'] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert all(np.isfinite(r[k]) and 0 <= r[k] <= 1 for k in METRICS)
        assert r['proof_complete'] <= r['answer_hit']
        assert r['proof_complete'] <= (r['reachable_answer_fraction'] > 0)
        assert len(r['selected_edge_indices']) == r['selected_edges'] <= 24
        assert len(r['selected_triples']) == r['selected_edges']
    return rows

def collect(paths, reference=None):
    rows = [read(p) for p in paths]
    ids = [r['id'] for r in rows[0]]
    assert all([r['id'] for r in run] == ids for run in rows)
    if reference is not None:
        assert ids == [r['id'] for r in reference[0]]
    return rows

def array(runs, metric):
    return np.array([[r[metric] for r in run] for run in runs], dtype=float)

def paired(left, right, metric):
    a, b = array(left, metric), array(right, metric)
    assert a.shape == b.shape
    d = (b-a).mean(axis=1)
    half = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return {'delta': float(d.mean()), 'run_ci95': [float(d.mean()-half), float(d.mean()+half)],
            'p': float(ttest_rel(b.mean(axis=1), a.mean(axis=1)).pvalue)}

def stage(runs):
    result = []
    for run in runs:
        r = np.array([x['reachable_answer_fraction']>0 for x in run])
        a = np.array([bool(x['answer_hit']) for x in run])
        c = np.array([bool(x['proof_complete']) for x in run])
        masks = [~r, r & ~a, r & a & ~c, c]
        assert np.all(sum(m.astype(int) for m in masks)==1)
        result.append([m.mean() for m in masks])
    data = np.array(result)
    return {'n':len(runs[0]),'means':data.mean(0).tolist(), 'std':data.std(0,ddof=1).tolist(),
            'labels':['No bounded witness','Reachable, unexposed','Exposed, incomplete','Witness complete']}

def meanstd(runs, metric):
    means = array(runs,metric).mean(1)
    return float(means.mean()),float(means.std(ddof=1))

def fmt(runs, metric):
    mean, sd = meanstd(runs,metric)
    return f'{100*mean:.2f}$\\pm${100*sd:.2f}'

def plot_error_decomposition(results):
    """Render the frozen stage proportions at IEEE single-column width."""
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False}):
        fig,ax=plt.subplots(figsize=(3.5,2.65))
        fig.subplots_adjust(left=.29,right=.98,bottom=.18,top=.73)
        positions=np.arange(3)
        left=np.zeros(3)
        for i,(label,color) in enumerate(zip(results['stages']['web_base']['labels'],
                                           ['#B7BDC6','#CE7781','#E6B65C','#367F8D'])):
            vals=np.array([results['stages'][k]['means'][i]*100
                           for k in ('web_base','web_narrow','cwq_narrow')])
            ax.barh(positions,vals,left=left,color=color,label=label,height=.55)
            for y,v,l in zip(positions,vals,left):
                if v>=8:
                    ax.text(l+v/2,y,f'{v:.1f}',ha='center',va='center',fontsize=7,
                            color='white' if i==3 else '#172D43')
            left+=vals
        ax.set(yticks=positions,
               yticklabels=['WebQSP\nBinary-path GNN','WebQSP\nNARROW-KG','CWQ\nNARROW-KG'],
               xlabel='Questions (%)',xlim=(0,100),xticks=[0,20,40,60,80,100])
        ax.tick_params(axis='y',labelsize=7,length=0,pad=5)
        ax.tick_params(axis='x',labelsize=7)
        ax.invert_yaxis()
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,.98),
                   frameon=False,fontsize=6.8,columnspacing=.9,handlelength=1.1,handletextpad=.4)
        for extension in ('pdf','svg','png'):
            destination = PAPER/'figures' if extension == 'pdf' else ROOT/'outputs/reports/assets'
            destination.mkdir(parents=True, exist_ok=True)
            fig.savefig(destination/f'retrieval_error_decomposition.{extension}',dpi=240,
                        bbox_inches='tight',pad_inches=.035)
        plt.close(fig)

def main():
    webdirs = sorted(WEB.glob('seed_*'))
    cwqdirs = sorted(CWQ.glob('seed_*'))
    full = collect([d/'narrow_kg_retrieval.jsonl' for d in webdirs])
    base = collect([d/'binarypath_gnn_retrieval.jsonl' for d in webdirs],full)
    cwq = collect([d/'narrow_kg_retrieval.jsonl' for d in cwqdirs])
    assert len(full)==5 and len(cwq)==3
    inference = {}
    for name in ('no_semantic_anchor','learned_gate_fusion','no_relation_coverage','no_overlap_penalty','score_ordered_selection'):
        inference[name] = collect([WEB/'additional_analysis'/d.name/f'ablation_{name}.jsonl' for d in webdirs],full)
    trained = {}
    cleanroot = HERE/'outputs/review_revision'
    for name in ('binary_supervision','uniform_posterior','no_counterfactual','no_coverage_auxiliary'):
        variantroot = HERE/'outputs/review_binary_control' if name == 'binary_supervision' else cleanroot
        paths = [variantroot/name/d.name/'retrieval.jsonl' for d in webdirs]
        if all(p.exists() for p in paths):
            trained[name] = collect(paths,full)
    results = {'stages':{'web_base':stage(base),'web_narrow':stage(full),'cwq_narrow':stage(cwq)},
               'paired':{k:paired(base,full,k) for k in METRICS},
               'ablations':{name:{k:paired(rows,full,k) for k in METRICS} for name,rows in {**trained,**inference}.items()},
               'completed_clean_variants':list(trained)}
    ordered = sorted(METRICS,key=lambda k:results['paired'][k]['p'])
    previous=0.
    for i,k in enumerate(ordered):
        previous=max(previous,min(1,(len(ordered)-i)*results['paired'][k]['p']))
        results['paired'][k]['holm_p']=previous
    metadata={}
    with (ROOT/'scripts/data/webqsp/test.json').open(encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            metadata[str(row['id'])]={'answers':len({str(a['kb_id']) for a in row['answers']}),
                                      'edges':len(row['subgraph']['tuples'])}
    ids=[r['id'] for r in full[0]]
    median=float(np.median([metadata[i]['edges'] for i in ids]))
    strata={
      'Single answer':np.array([metadata[i]['answers']==1 for i in ids]),
      'Multiple answers':np.array([metadata[i]['answers']>1 for i in ids]),
      'Smaller context':np.array([metadata[i]['edges']<=median for i in ids]),
      'Larger context':np.array([metadata[i]['edges']>median for i in ids])}
    results['context_edge_median']=median
    results['strata']={}
    for name,mask in strata.items():
        assert mask.sum()>0
        results['strata'][name]={'n':int(mask.sum())}
        for metric in ('answer_hit','proof_complete'):
            difference=(array(full,metric)-array(base,metric))[:,mask].mean(1)
            results['strata'][name][metric]={'base':float(array(base,metric)[:,mask].mean()),'narrow':float(array(full,metric)[:,mask].mean()),'delta':float(difference.mean())}
    OUT.mkdir(parents=True,exist_ok=True)
    (PAPER/'sections').mkdir(parents=True,exist_ok=True)
    (OUT/'diagnostics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    lines=['% Generated by analyze_revision.py; frozen observed results only.']
    for name,values in results['stages'].items():
        tag=''.join(x.title() for x in name.split('_'))
        for i,value in enumerate(values['means']):
            lines.append(f'\\newcommand{{\\Rev{tag}Stage{["One","Two","Three","Four"][i]}}}{{{100*value:.2f}}}')
    for k,v in results['paired'].items():
        tag=''.join(x.title() for x in k.split('_'))
        lines.append(f'\\newcommand{{\\Rev{tag}HolmP}}{{{v["holm_p"]:.4g}}}')
    (PAPER/'sections/generated_review_numbers.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    labels={'uniform_posterior':'Uniform path weights','no_counterfactual':'Without bridge target','no_coverage_auxiliary':'Without coverage loss','binary_supervision':'Binary targets, same architecture',
            'no_semantic_anchor':'Without semantic anchor','learned_gate_fusion':'Training gate at inference','no_relation_coverage':'Without relation coverage',
            'no_overlap_penalty':'Without overlap penalty','score_ordered_selection':'Score-ordered paths'}
    rows=[r'Full \method{} & '+fmt(full,'answer_hit')+' & '+fmt(full,'proof_complete')+r'\\']
    for group,content in [('Retrained objectives',trained),('Inference changes',inference)]:
        rows += [r'\midrule',r'\multicolumn{3}{l}{\emph{'+group+r'}}\\']
        for name,run in content.items():
            rows.append(labels[name]+' & '+fmt(run,'answer_hit')+' & '+fmt(run,'proof_complete')+r'\\')
    (PAPER/'sections/generated_review_ablation_rows.tex').write_text('\\newcommand{\\ReviewAblationRows}{%\n'+'\n'.join(rows)+'\n}\n',encoding='utf-8')
    cirows=[]
    ci_labels={'binary_supervision':'Binary supervision','uniform_posterior':'Uniform path weights',
               'no_counterfactual':'No bridge target','no_coverage_auxiliary':'No coverage auxiliary',
               'no_semantic_anchor':'No semantic anchor','learned_gate_fusion':'Training gate',
               'no_relation_coverage':'No relation coverage','no_overlap_penalty':'No overlap penalty',
               'score_ordered_selection':'Score-ordered paths'}
    for name in {**trained,**inference}:
        cells=[ci_labels[name]]
        for metric in ('answer_hit','proof_complete'):
            v=results['ablations'][name][metric]
            cells.append(f'{100*v["delta"]:+.2f} [{100*v["run_ci95"][0]:+.2f}, {100*v["run_ci95"][1]:+.2f}]')
        cirows.append(' & '.join(cells)+r'\\')
    (PAPER/'sections/generated_review_ablation_ci_rows.tex').write_text('\\newcommand{\\ReviewAblationCIRows}{%\n'+'\n'.join(cirows)+'\n}\n',encoding='utf-8')
    strata_rows=[]
    for name,row in results['strata'].items():
        cells=[name,str(row['n'])]
        for metric in ('answer_hit','proof_complete'):
            v=row[metric]
            cells += [f'{100*v["base"]:.2f}',f'{100*v["narrow"]:.2f}',f'{100*v["delta"]:+.2f}']
        strata_rows.append(' & '.join(cells)+r'\\')
    (PAPER/'sections/generated_review_strata_rows.tex').write_text('\\newcommand{\\ReviewStrataRows}{%\n'+'\n'.join(strata_rows)+'\n}\n',encoding='utf-8')
    plot_error_decomposition(results)
    (OUT/'audit.json').write_text(json.dumps({'input_files':INPUTS,'ids_checked':{'webqsp':len(full[0]),'cwq':len(cwq[0])},
       'stage_partition':'exhaustive and mutually exclusive','bounded_metrics':True,'paired_ids':True,'completed_clean_variants':list(trained)},indent=2),encoding='utf-8')
    print(json.dumps({'stages':results['stages'],'strata':results['strata'],'completed_clean_variants':list(trained)},indent=2))

if __name__=='__main__': main()
