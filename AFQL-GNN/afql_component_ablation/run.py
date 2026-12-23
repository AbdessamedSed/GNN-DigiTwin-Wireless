"""WirelessNet-only runner on the local, verified public dataset (SC01--SC07).
No reference model or historical checkpoint is loaded. Run from project root.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from wireless_gnn import dataset as ds
from wirelessnet_full.graph_builder import build_graph
from .model import AFQLAblation

SCENARIOS = {f'SC{i:02d}': (55 if i == 4 else 64) for i in range(1,8)}


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def tracked(root, ref):
    result = {}
    for entry in git(root, 'ls-tree', '-r', '-z', ref).split(b'\0'):
        if not entry:
            continue
        meta, name = entry.split(b'\t', 1)
        path = name.decode()
        if re.fullmatch(r'SC0[1-7]/data/[^/]+/data\.json', path):
            mode, kind, oid = meta.decode().split()
            if kind != 'blob' or mode not in ('100644','100755'):
                raise ValueError(f'Unexpected tracked object: {path}')
            result[path] = oid
    return result


def sha_file(path, algorithm='sha256', prefix=b''):
    h = hashlib.new(algorithm); h.update(prefix)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset(root, project, scenario):
    source_commit = git(root,'rev-parse','HEAD').decode().strip()
    public_commit = git(project,'rev-parse','origin/main').decode().strip()
    public = tracked(project,public_commit)
    local = tracked(root,source_commit)
    if public != local:
        raise RuntimeError('Local and cached origin/main data.json trees differ. Stop; do not download automatically.')
    manifest = []
    for sc in SCENARIOS:
        paths = sorted(p for p in public if p.startswith(sc+'/'))
        if len(paths)!=SCENARIOS[sc]:
            raise RuntimeError(f'{sc}: tracked file count {len(paths)} != {SCENARIOS[sc]}')
        actual = sorted(str(p.relative_to(root)) for p in (root/sc/'data').glob('*/data.json'))
        if actual != paths:
            raise RuntimeError(f'{sc}: missing or extra local data files')
        if scenario != 'all' and sc != scenario:
            continue
        for rel in tqdm(paths,desc=f'Verify {sc}',unit='file'):
            path = root/rel
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Not a regular data file: {rel}')
            oid = public[rel]
            size = int(git(project,'cat-file','-s',oid))
            if size < 1024:
                blob = git(project,'cat-file','blob',oid)
            else:
                blob = b''
            if blob.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
                match = re.search(rb'^oid sha256:([a-f0-9]{64})$',blob,re.M)
                length = re.search(rb'^size (\d+)$',blob,re.M)
                if not match or not length or path.stat().st_size != int(length[1]):
                    raise RuntimeError(f'LFS size/pointer mismatch: {rel}')
                digest = sha_file(path)
                if digest != match[1].decode():
                    raise RuntimeError(f'LFS content mismatch: {rel}')
            else:
                if path.stat().st_size != size or sha_file(path,'sha1',f'blob {size}\0'.encode()) != oid:
                    raise RuntimeError(f'Git blob mismatch: {rel}')
                digest = sha_file(path)
            manifest.append({'scenario':sc,'path':rel,'bytes':path.stat().st_size,'sha256':digest,'git_blob':oid})
    print(f'DATA VERIFIED: {len(manifest)} files; source={source_commit}; public={public_commit}',flush=True)
    return {'source_commit':source_commit,'public_commit':public_commit,'files':manifest}


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def load_strict(data_paths, scenario_id='', verbose=True):
    graphs=[]; nraw=0
    for path in tqdm(data_paths,desc=f'Load {scenario_id}',unit='file'):
        with open(path,encoding='utf-8') as f:
            snapshots=json.load(f)
        if not isinstance(snapshots,list) or not snapshots:
            raise ValueError(f'Expected nonempty snapshot list: {path}')
        nraw+=len(snapshots)
        for i,snapshot in enumerate(snapshots):
            try:
                g=build_graph(snapshot)
                if g is None: continue
                for k in ('flow_feat','queue_feat','link_feat','target_delay','target_throughput'):
                    if not np.isfinite(g[k]).all(): raise ValueError(f'Nonfinite {k}')
                if np.any(g['target_throughput']<0): raise ValueError('Negative throughput')
                g['scenario']=scenario_id; g['config_folder']=Path(path).parent.name
                g['source_snapshot_index']=i
                graphs.append(g)
            except Exception as e:
                raise RuntimeError(f'{path}, snapshot {i}: {e}') from e
    print(f'{scenario_id}: {len(graphs)}/{nraw} valid snapshots')
    return graphs


def merge(graphs,norm):
    keys=('flow_feat','queue_feat','link_feat','flow_to_queue','queue_to_link','queue_to_bs','bs_feat','comm_weight','int_src','int_dst','int_weight','target_throughput')
    out={k:[] for k in keys}; qoff=loff=boff=0; sizes=[]
    mean=np.concatenate([norm.queue_mean[2:5],norm.link_mean[4:6]])
    std=np.concatenate([norm.queue_std[2:5],norm.link_std[4:6]])
    for g in graphs:
        sizes.append(len(g['target_throughput']))
        for k in ('flow_feat','queue_feat','link_feat','target_throughput','comm_weight','int_weight'):
            out[k].append(g[k])
        out['bs_feat'].append((g['bs_raw']-mean)/std)
        for k,off in [('flow_to_queue',qoff),('queue_to_link',loff),('queue_to_bs',boff),('int_src',boff),('int_dst',qoff)]:
            out[k].append(np.asarray(g[k],dtype=np.int64)+off)
        qoff+=len(g['queue_feat']); loff+=len(g['link_feat']); boff+=len(g['bs_raw'])
    merged={k:np.concatenate(v) for k,v in out.items()}
    # Drop total, MAC and RLC delay after legacy normalization. No delay reaches forward.
    merged['flow_feat']=merged['flow_feat'][:,[0,1,5,6]].copy()
    merged['link_sizes']=[len(g['link_feat']) for g in graphs]
    if any(len(g['queue_feat'])!=len(g['link_feat']) or len(np.unique(g['queue_to_link']))!=len(g['link_feat']) for g in graphs): raise ValueError('Expected one-to-one queue/link mapping')
    return merged,sizes


def epoch(model,loader,norm,device,loss_type,optimizer=None,scaler=None):
    training=optimizer is not None; model.train(training)
    total=0.; count=0
    mean=torch.as_tensor(norm.tput_mean,device=device,dtype=torch.float32)
    std=torch.as_tensor(norm.tput_std,device=device,dtype=torch.float32)
    with torch.set_grad_enabled(training):
        for graphs in loader:
            g,sizes=merge(graphs,norm)
            y=torch.as_tensor(g['target_throughput'],device=device,dtype=torch.float32)
            if training: optimizer.zero_grad()
            with torch.amp.autocast(device.type,enabled=False):
                pred,_=model(g)
            p=pred.float()*std+mean
            err=(p-y).abs()
            if loss_type=='mape': err=err/(y.abs()+1e-6)
            weights=torch.repeat_interleave(torch.tensor([1/n for n in sizes],device=device),torch.tensor(sizes,device=device),output_size=sum(sizes))
            loss=(err*weights).sum()/len(sizes)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); optimizer.step()
            total+=loss.item()*len(sizes); count+=len(sizes)
    if not count: raise ValueError('Empty split')
    return total/count


def metrics(y,p):
    y=np.asarray(y,dtype=np.float64); p=np.asarray(p,dtype=np.float64)
    if y.shape!=p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid prediction arrays')
    err=p-y; rel=np.abs(err)/(np.abs(y)+1e-6)
    return {'n_flows':len(y),'MAE_kbps':float(np.abs(err).mean()/1000),
            'RMSE_kbps':float(np.sqrt(np.mean(err**2))/1000),
            'MAPE_percent':float(rel.mean()*100),
            'R2':float(1-np.sum(err**2)/(np.sum((y-y.mean())**2)+1e-6)),
            'Acc10_percent':float(np.mean(rel<=.10)*100)}


def evaluate(model,data,norm,device,indices):
    model.eval(); ys=[]; ps=[]; folders=[]; ids=[]; snapshots=[]
    with torch.no_grad():
        for graphs in DataLoader(data,batch_size=32,shuffle=False,collate_fn=ds.collate_fn):
            g,sizes=merge(graphs,norm); p,_=model(g)
            p=torch.clamp(p.float()*float(norm.tput_std)+float(norm.tput_mean),min=0).cpu().numpy()
            ys.append(g['target_throughput']); ps.append(p)
            for graph,n in zip(graphs,sizes):
                folders.extend([graph['config_folder']]*n)
                snapshots.extend([graph['source_snapshot_index']]*n)
            ids.extend(sizes)
    if len(ids)!=len(indices): raise RuntimeError('Index length mismatch')
    return dict(true=np.concatenate(ys),pred=np.concatenate(ps),config_folder=np.asarray(folders,dtype=str),test_graph_index=np.repeat(indices,ids),source_snapshot_index=np.asarray(snapshots))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train_one(a,sc,manifest):
    dest=a.output/sc/'throughput'
    if dest.exists(): raise FileExistsError(f'{dest} already exists; preserve it and use a new output directory')
    dest.mkdir(parents=True)
    files=[f for f in manifest['files'] if f['scenario']==sc]
    protocol={'scenario':sc,'model':a.architecture,'dataset_commit':manifest['public_commit'],'source_commit':manifest['source_commit'],'data_files':files,'seed':a.seed,'subsample':a.subsample,'train_ratio':.7,'val_ratio':.15,'filter_outliers':False,'precision':'FP32','delay_inputs':False,'flow_columns':[0,1,5,6],'cohort':'legacy eligibility retained for matched ablation','iterations':4 if a.architecture=='AFQL-Lite-no-delay' else 1,'edge_proxy':'P_tx / max(distance_m,1)^2, normalized across all cells; all non-serving cells potential interferers','hidden_dim':a.hidden_dim,'batch_size':32,'loss':a.loss,'lr':a.lr,'epochs':a.epochs,'patience':a.patience,'weight_decay':1e-4,'torch':torch.__version__,'device':a.device,'checkpoint_selection':'minimum validation training loss','evaluation':'clamped physical bps, pooled flows','source_code_sha256':{str(p):sha_file(p) for p in [Path('wireless_gnn/dataset.py'),Path('wireless_gnn/graph_builder.py'),Path(__file__),Path(__file__).with_name('model.py'),Path('wirelessnet_full/graph_builder.py'),Path('wirelessnet_adapted/graph_builder.py')]}}
    protocol['ablation_variant'] = a.variant
    protocol['baseline_config'] = 'L08'
    protocol['source_code_sha256']['ablation_k4/model.py'] = sha_file(Path('ablation_k4/model.py'))
    write_json(dest/'protocol.json',protocol)
    paths=[str(a.dataset_root/f['path']) for f in files]
    old=ds.load_scenario_snapshots; ds.load_scenario_snapshots=load_strict
    try:
        train,val,test,norm=ds.build_scenario_datasets(paths,scenario_id=sc,target='throughput',seed=a.seed,subsample_ratio=a.subsample,split_dir=str(dest))
    finally: ds.load_scenario_snapshots=old
    if not all(map(len,(train,val,test))): raise ValueError('Empty split')
    meta=json.loads((dest/'split.json').read_text())
    ref=a.reference_grid/sc/'throughput'
    oldmeta=json.loads((ref/'split.json').read_text()); oldproto=json.loads((ref/'protocol.json').read_text())
    for key in ('train_idx','val_idx','test_idx','data_paths','n_total_graphs','filtered_train_idx'):
        if meta[key]!=oldmeta[key]: raise RuntimeError(f'{sc}: split mismatch {key}')
    if files!=oldproto['data_files']: raise RuntimeError(f'{sc}: manifest mismatch')
    print('MATCHED GRID SPLIT AND MANIFEST',sc,flush=True)
    seed_all(a.seed); device=torch.device(a.device)
    model=AFQLAblation(hidden_dim=a.hidden_dim,iterations=4,variant=a.variant).to(device)
    print('TRAINABLE PARAMETERS',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5)
    scaler=None
    trainloader=DataLoader(train,batch_size=32,shuffle=True,collate_fn=ds.collate_fn)
    valloader=DataLoader(val,batch_size=32,shuffle=False,collate_fn=ds.collate_fn)
    best=float('inf'); stale=0; history=[]
    for ep in range(1,a.epochs+1):
        t=time.monotonic(); tr=epoch(model,trainloader,norm,device,a.loss,opt,scaler); va=epoch(model,valloader,norm,device,a.loss)
        sched.step(va)
        if va<best:
            best=va; stale=0
            torch.save({'model':model.state_dict(),'normalizer':norm.get_state(),'hidden_dim':a.hidden_dim,'epoch':ep,'val_loss':va},dest/'best.pt')
        else: stale+=1
        row={'epoch':ep,'train_loss':tr,'val_loss':va,'lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-t}
        history.append(row); write_json(dest/'history.json',history); print(sc,json.dumps(row),flush=True)
        if stale>=a.patience: break
    ckpt=torch.load(dest/'best.pt',map_location=device,weights_only=False); model.load_state_dict(ckpt['model'])
    vm=evaluate(model,val,norm,device,meta['val_idx']); write_json(dest/'validation_metrics.json',metrics(vm['true'],vm['pred']))
    pred=evaluate(model,test,norm,device,meta['test_idx'])
    with np.load(ref/'predictions.npz',allow_pickle=False) as expected:
        for key in ('true','config_folder','source_snapshot_index','test_graph_index'):
            if not np.array_equal(pred[key],expected[key]):
                raise RuntimeError(f'{sc}: ablation test cohort mismatch: {key}')
    print('MATCHED L08 TEST COHORT',sc,flush=True)
    np.savez_compressed(dest/'predictions.npz',**pred)
    row={'scenario':sc,'model':a.architecture,'seed':a.seed,'subsample':a.subsample,'n_graphs':len(test),'parameters':sum(p.numel() for p in model.parameters()),**metrics(pred['true'],pred['pred'])}
    row['ablation_variant']=a.variant
    write_json(dest/'test_metrics.json',row); print('TEST',json.dumps(row),flush=True)


def summarize(root):
    rows=[]; ys=[]; ps=[]; groups=[]; signature=None
    for path in sorted(root.glob('SC*/throughput/test_metrics.json')):
        row=json.loads(path.read_text()); proto=json.loads(path.with_name('protocol.json').read_text())
        sig=tuple(proto[k] for k in ('model','dataset_commit','seed','subsample','hidden_dim','batch_size','loss','lr','epochs','patience','weight_decay'))
        if signature is not None and signature!=sig: raise RuntimeError('Mixed protocols')
        signature=sig; rows.append(row)
        with np.load(path.with_name('predictions.npz'),allow_pickle=False) as d:
            y=d['true']; p=d['pred']; folders=d['config_folder']; ys.append(y); ps.append(p)
            for field,pattern in [('scheduler',r'-S=(.*?)-Q='),('power',r'-P=(.*?)-S='),('queue_size',r'-Q=(.*)$')]:
                labels=np.asarray([(m.group(1) if (m:=re.search(pattern,f)) else 'UNKNOWN') for f in folders])
                for label in np.unique(labels):
                    mask=labels==label; groups.append({'scenario':row['scenario'],'group':field,'value':str(label),**metrics(y[mask],p[mask])})
    for name,records in [('ablation_results.csv',rows),('ablation_results_by_config.csv',groups)]:
        if records:
            with (root/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    if rows: write_json(root/'pooled_metrics.json',{'model':rows[0]['model'],'n_scenarios':len(rows),**metrics(np.concatenate(ys),np.concatenate(ps))})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=['A00','A01','A02','A03','A04'], required=True)
    p.add_argument('--architecture',choices=['WirelessNet-no-delay','AFQL-Lite-no-delay'],required=True)
    p.add_argument('--reference-grid',type=Path,default=Path('runs_wirelessnet_full/grid_all'))
    p.add_argument('--dataset-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scenario',choices=['all',*SCENARIOS],default='all'); p.add_argument('--subsample',type=float,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--hidden-dim',type=int,default=64); p.add_argument('--loss',choices=['mae','mape'],default='mape'); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--epochs',type=int,default=120); p.add_argument('--patience',type=int,default=15); p.add_argument('--verify-only',action='store_true'); p.add_argument('--skip-completed',action='store_true')
    a=p.parse_args(); a.dataset_root=a.dataset_root.resolve(); a.output=a.output.resolve()
    if not 0<a.subsample<=1: p.error('subsample must be in (0,1]')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    manifest=verify_dataset(a.dataset_root,Path.cwd(),a.scenario)
    a.output.mkdir(parents=True,exist_ok=True)
    name='dataset_manifest_'+a.scenario+'.json'; write_json(a.output/name,manifest)
    if a.verify_only: return
    for sc in SCENARIOS if a.scenario=='all' else [a.scenario]:
        dest=a.output/sc/'throughput'
        if a.skip_completed and (dest/'test_metrics.json').is_file():
            proto=json.loads((dest/'protocol.json').read_text())
            expected={'model':a.architecture,'dataset_commit':manifest['public_commit'],'seed':a.seed,'subsample':a.subsample,'hidden_dim':a.hidden_dim,'loss':a.loss,'lr':a.lr,'epochs':a.epochs,'patience':a.patience,'data_files':[f for f in manifest['files'] if f['scenario']==sc]}
            expected['ablation_variant']=a.variant
            if any(proto[k]!=v for k,v in expected.items()): raise RuntimeError(f'{sc}: existing protocol mismatch')
            print('SKIP completed',sc); continue
        train_one(a,sc,manifest); summarize(a.output)
    summarize(a.output)

if __name__=='__main__': main()
