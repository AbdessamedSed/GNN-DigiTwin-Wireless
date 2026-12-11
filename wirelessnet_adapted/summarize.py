"""Combine completed scenarios and compute pooled (not averaged) flow metrics."""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
from evaluate_models_seedaware import compute_metrics

MODELS=('AFQL-GNN','WirelessNet-B1-adapted')
FIELDS=('epochs','loss','lr','weight_decay','patience','hidden_dim','torch','device')


def summarize(root):
    root=Path(root); rows=[]; pooled={name:[] for name in MODELS}; config=None; grouped=[]
    for p in sorted(root.glob('*/throughput/comparison.json')):
        proto=p.with_name('protocol.json')
        if not proto.is_file(): continue
        protocol=json.loads(proto.read_text()); rs=json.loads(p.read_text())
        if len(rs)!=2 or {r['model'] for r in rs}!=set(MODELS): raise ValueError(f'Incomplete comparison: {p}')
        signature=tuple(protocol[k] for k in FIELDS)+(rs[0]['seed'],rs[0]['subsample'],str(Path(protocol['reference']).parent.parent.parent.resolve()))
        if config is None: config=signature
        elif config!=signature: raise RuntimeError('Mixed training protocols or split regimes in one output directory; use separate directories')
        reference_true=None; reference_folders=None; reference_indices=None
        for name in MODELS:
            with np.load(p.with_name(name+'.npz'),allow_pickle=False) as archive:
                y=archive['true']; yh=archive['pred']; folders=archive['config_folder']; indices=archive['test_graph_index']
            if y.shape!=yh.shape or not np.isfinite(yh).all() or not np.isfinite(y).all(): raise ValueError(f'Invalid predictions {p}')
            if len(folders)!=len(y) or len(indices)!=len(y): raise ValueError(f'Unequal metadata lengths {p}')
            if reference_true is not None and (not np.array_equal(reference_true,y) or not np.array_equal(reference_folders,folders) or not np.array_equal(reference_indices,indices)): raise ValueError(f'Unequal paired test samples {p}')
            reference_true=y; reference_folders=folders; reference_indices=indices
            # Group by actual simulation folder name (not by normalized scheduler code).
            for field,pattern in [('scheduler',r'-S=(.*?)-Q='),('power',r'-P=(.*?)-S='),('queue_size',r'-Q=(.*)$')]:
                vals={f:(m.group(1) if (m:=re.search(pattern,f)) else 'UNKNOWN') for f in np.unique(folders)}
                labels=np.asarray([vals[f] for f in folders]); sc=rs[0]['scenario']
                for value in np.unique(labels):
                    mask=labels==value; metric=compute_metrics(yh[mask],y[mask])
                    grouped.append({'scenario':sc,'model':name,'group':field,'value':str(value),'n_flows':int(mask.sum()),'MAE_kbps':float(metric['MAE'])/1000,'RMSE_kbps':float(metric['RMSE'])/1000,'MAPE_percent':float(metric['MAPE (%)']),'R2':float(metric['R²']),'Acc20_percent':float(np.mean(np.abs(yh[mask]-y[mask])/(np.abs(y[mask])+1e-6)<.20)*100)})
            next(r for r in rs if r['model']==name)['Acc20_percent']=float(np.mean(np.abs(yh-y)/(np.abs(y)+1e-6)<.20)*100)
            pooled[name].append((y,yh))
        rows.extend(rs)
    if not rows: raise RuntimeError(f'No completed scenarios in {root}')
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    aggregate=[]
    for name,pairs in pooled.items():
        y=np.concatenate([x[0] for x in pairs]); yh=np.concatenate([x[1] for x in pairs]); m=compute_metrics(yh,y)
        aggregate.append({'model':name,'n_scenarios':len(pairs),'n_flows':len(y),'MAE_bps':float(m['MAE']),'RMSE_bps':float(m['RMSE']),'MAE_kbps':float(m['MAE'])/1000,'RMSE_kbps':float(m['RMSE'])/1000,'MAPE_percent':float(m['MAPE (%)']),'R2':float(m['R²']),'Acc20_percent':float(np.mean(np.abs(yh-y)/(np.abs(y)+1e-6)<.20)*100)})
    (root/'pooled_metrics.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    if grouped:
        with (root/'comparison_by_config.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(grouped[0])); w.writeheader(); w.writerows(grouped)
    print(f'Saved {root}/comparison.csv, comparison_by_config.csv and pooled_metrics.json ({len(rows)//2} completed scenarios)')
    return rows,aggregate

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',required=True,type=Path); a=p.parse_args(); summarize(a.output)
