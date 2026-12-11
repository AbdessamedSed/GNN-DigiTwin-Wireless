"""Run from the AFQL project root: python -m wirelessnet_adapted.run ..."""
import argparse, hashlib, json, random, shutil, tempfile
from pathlib import Path
import numpy as np
import torch
from wireless_gnn import dataset as ds
import train_scenarios as trainer
from evaluate_models_seedaware import compute_metrics, load_model_from_checkpoint
from .graph_builder import build_graph
from .model import WirelessNetB1
from .summarize import summarize, FIELDS


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def check_source():
    manifest=json.loads(Path(__file__).with_name('reference_manifest.json').read_text())
    for path, digest in manifest['source_sha256'].items():
        if not Path(path).is_file() or sha256_file(path)!=digest:
            raise RuntimeError(f'AFQL source changed or missing: {path}. Run from the uploaded server version, do not overwrite code automatically.')
    return manifest


def validate_split(meta):
    n=meta['n_total_graphs']; sets=[set(meta[k]) for k in ('train_idx','val_idx','test_idx')]
    assert meta['target']=='throughput'
    assert all(len(s)==len(meta[k]) for s,k in zip(sets,('train_idx','val_idx','test_idx')))
    assert not any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    assert len(meta['subset_idx'])==len(set(meta['subset_idx']))
    assert set.union(*sets)==set(meta['subset_idx'])
    assert all(0<=i<n for i in meta['subset_idx'])
    assert set(meta['filtered_train_idx'] if meta.get('filtered_train_idx') is not None else meta['train_idx'])<=sets[0]
    assert len(sets[0]) and len(sets[1]) and len(sets[2])
    assert meta.get('filtered_train_idx') is None or len(meta['filtered_train_idx'])>0


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True, type=Path, help='AFQL checkpoint root with split.json and best.pt')
    p.add_argument('--output', required=True, type=Path, help='New output directory, never AFQL reference')
    p.add_argument('--scenario', default='SC01', help='SC01 or all saved reference splits')
    p.add_argument('--epochs', type=int, help='Use the historical AFQL training budget')
    p.add_argument('--loss', choices=['mae','mape'], help='Use the historical AFQL loss')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    p.add_argument('--hidden-dim', type=int, default=64)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--skip-completed', action='store_true', help='Reuse only completed scenarios with identical protocol and input hashes')
    p.add_argument('--validation-only', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    a=p.parse_args()
    if sum((a.audit_only,a.validation_only,a.evaluate_only))>1: p.error('Choose one mode')
    if not a.audit_only and (a.epochs is None or a.epochs<1 or a.loss is None): p.error('--epochs and --loss are required for training; use the reference AFQL protocol')
    manifest=check_source()
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable; refusing silent CPU fallback')
    if a.output.resolve()==a.reference.resolve() or a.reference.resolve() in a.output.resolve().parents: p.error('Output must be outside reference directory')
    splits=sorted(a.reference.glob('*/throughput/split.json')) if a.scenario.lower()=='all' else [a.reference/a.scenario.upper()/'throughput/split.json']
    if not splits: p.error('No saved reference splits')
    orig_loader=ds.load_scenario_snapshots; orig_build=ds.build_graph
    orig_process=trainer.process_graph; orig_epoch=trainer.run_epoch
    audits=[]; completed=0
    for split in splits:
        meta=json.loads(split.read_text()); validate_split(meta); sc=split.parent.parent.name
        key=f'{a.reference.name}/{sc}/throughput/split.json'
        expected=manifest['reference_splits'].get(key)
        if expected and sha256_file(split)!=expected['sha256']: raise RuntimeError(f'{key}: historical split file changed')
        if not expected: print(f'WARNING: {key} not in uploaded archive; using current server split and checkpoint')
        paths=meta['data_paths']
        if len(set(paths))!=len(paths) or not all(Path(x).is_file() for x in paths): raise RuntimeError('Missing or duplicated saved data paths: run from original AFQL project root')
        dest=a.output/sc/'throughput'
        ref_path=split.resolve()
        try: ref_path=ref_path.relative_to(Path.cwd())
        except ValueError: pass
        desired={'reference':str(ref_path),'split_sha256':sha256_file(split),'epochs':a.epochs,'loss':a.loss,'lr':a.lr,'weight_decay':a.weight_decay,'patience':a.patience,'hidden_dim':a.hidden_dim,'torch':torch.__version__,'device':a.device}
        if not a.audit_only:
            # Never mix unlike training protocols in one result directory.
            for previous in a.output.glob('*/throughput/protocol.json'):
                old=json.loads(previous.read_text())
                if any(old[k]!=desired[k] for k in FIELDS) or Path(old['reference']).resolve().parent.parent.parent!=a.reference.resolve():
                    raise RuntimeError('Output already contains a different experiment; choose a different --output')
            if dest.exists() and not a.evaluate_only:
                if not a.skip_completed or not all((dest/k).is_file() for k in ('protocol.json','comparison.json','audit.json','best.pt','AFQL-GNN.npz','WirelessNet-B1-adapted.npz')):
                    raise FileExistsError(f'{dest} exists; use --skip-completed for complete runs, or a fresh output directory for incomplete ones')
                old=json.loads((dest/'protocol.json').read_text()); audit=json.loads((dest/'audit.json').read_text())
                if any(old[k]!=v for k,v in desired.items()) or sha256_file(dest/'split.json')!=desired['split_sha256'] or sha256_file(split.parent/'best.pt')!=audit['reference_checkpoint_sha256'] or audit['data_files']!=[{'path':x,'sha256':sha256_file(x)} for x in paths]:
                    raise RuntimeError('Completed scenario does not match the current protocol/data/checkpoint')
                print(f'SKIP {sc}: completed matching experiment'); completed+=1; continue
        ref_model, arch, ref_ckpt=load_model_from_checkpoint(str(split.parent/'best.pt'),torch.device(a.device))
        if ref_ckpt.get('target')!='throughput' or 'normalizer' not in ref_ckpt: raise RuntimeError('Reference checkpoint lacks target/normalizer')
        def strict_loader(data_paths,scenario_id='',verbose=True):
            if list(data_paths)!=paths: raise RuntimeError('Saved data file order changed')
            graphs=orig_loader(data_paths,scenario_id,verbose)
            if len(graphs)!=meta['n_total_graphs']: raise RuntimeError('Graph count changed; refusing split regeneration')
            return graphs
        errors=[]
        def checked_process(*args,**kwargs):
            try:
                out=orig_process(*args,**kwargs)
                if not torch.isfinite(out[0]): raise FloatingPointError('Nonfinite loss')
                return out
            except Exception as exc:
                errors.append(str(exc)); raise
        def strict_epoch(*args,**kwargs):
            errors.clear()
            out=orig_epoch(*args,**kwargs)
            if errors: raise RuntimeError(f'Original training loop skipped {len(errors)} graphs: {errors[:3]}')
            return out
        # Original run_epoch catches exceptions: preflight all graphs before training;
        # unexpected per-graph exceptions during the original loop remain visible in logs.
        ds.build_graph=build_graph; ds.load_scenario_snapshots=strict_loader
        try:
            if not a.audit_only:
                if a.evaluate_only:
                    if not (dest/'validation_protocol.json').is_file() or json.loads((dest/'validation_protocol.json').read_text())!=desired: raise RuntimeError('Validation protocol mismatch')
                    if sha256_file(dest/'split.json')!=desired['split_sha256']: raise RuntimeError('Split mismatch')
                else:
                    dest.mkdir(parents=True); shutil.copyfile(split,dest/'split.json')
                split_dir=dest
            else:
                # Avoid writing to the original split directory even on unexpected mismatch.
                tmp=tempfile.TemporaryDirectory(); split_dir=Path(tmp.name); shutil.copyfile(split,split_dir/'split.json')
            # Fit/check once using the same actual function; train_scenario is then handed these exact datasets.
            built=ds.build_scenario_datasets(paths,scenario_id=sc,target='throughput',seed=meta['seed'],subsample_ratio=meta['subsample_ratio'],split_dir=str(split_dir))
            train,val,test,norm=built
            for k,v in norm.get_state().items():
                if not np.array_equal(np.asarray(v),np.asarray(ref_ckpt['normalizer'][k])):
                    raise RuntimeError(f'{sc}: reference normalization differs at {k}; investigate before comparing')
            if (split_dir/'split.json').read_bytes()!=split.read_bytes(): raise RuntimeError('Split changed unexpectedly')
            for dataset in (train,val,test):
                for g in dataset:
                    if not all(np.isfinite(g[k]).all() for k in ('flow_feat','queue_feat','link_feat','target_throughput')): raise ValueError('Nonfinite graph')
            audit={'scenario':sc,'n_train':len(train),'n_val':len(val),'n_test':len(test),'split_sha256':sha256_file(split),'reference_checkpoint_sha256':sha256_file(split.parent/'best.pt'),'data_files':[{'path':x,'sha256':sha256_file(x)} for x in paths],'normalizer_exact_match':True,'reference_arch':arch}
            audits.append(audit)
            print(f'AUDIT OK {sc}: {len(train)}/{len(val)}/{len(test)}; same split and normalization')
            if a.audit_only:
                a.output.mkdir(parents=True,exist_ok=True)
                (a.output/'audit.json').write_text(json.dumps(audits,indent=2)+'\n')
                tmp.cleanup(); del built,train,val,test,norm,ref_model,ref_ckpt; continue
            if a.evaluate_only and json.loads((dest/'audit.json').read_text())!=audit: raise RuntimeError('Data or reference checkpoint changed since validation')
            (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
            seed_all(meta['seed'])
            original_builder=trainer.build_scenario_datasets
            def reuse(**kw):
                if list(kw['data_paths'])!=paths or kw['scenario_id']!=sc: raise RuntimeError('Training protocol mismatch')
                return (train,val,val,norm) if a.validation_only else built
            trainer.build_scenario_datasets=reuse
            trainer.process_graph=checked_process; trainer.run_epoch=strict_epoch
            try:
                if a.validation_only: print("GRID MODE: trainer final TEST label refers to validation, not held-out test")
                if not a.evaluate_only: result=trainer.train_scenario(sc,'throughput',paths,'.',hidden_dim=a.hidden_dim,epochs=a.epochs,lr=a.lr,weight_decay=a.weight_decay,patience=a.patience,device_str=a.device,checkpoint_dir=str(a.output),seed=meta['seed'],subsample_ratio=meta['subsample_ratio'],model_class=WirelessNetB1,loss_type=a.loss)
            finally:
                trainer.build_scenario_datasets=original_builder; trainer.process_graph=orig_process; trainer.run_epoch=orig_epoch
            if not a.evaluate_only: (dest/'history.json').write_text(json.dumps(result['history'],indent=2)+'\n')
            # Explicitly load best checkpoint, never last epoch.
            best=torch.load(dest/'best.pt',map_location=a.device,weights_only=False)
            model=WirelessNetB1(hidden_dim=best['hidden_dim']).to(a.device); model.load_state_dict(best['model']); model.eval()
            if a.validation_only:
                with torch.no_grad():
                    y=np.concatenate([g['target_throughput'] for g in val])
                    yh=np.concatenate([trainer.predict(model,g,norm,torch.device(a.device))['throughput_pred'] for g in val])
                met=compute_metrics(yh,y)
                report={'MAE_kbps':float(met['MAE'])/1000,'MAPE_percent':float(met['MAPE (%)']),'Acc20_percent':float(np.mean(np.abs(yh-y)/(np.abs(y)+1e-6)<.20)*100),'R2':float(met['R²']),'parameters':sum(p.numel() for p in model.parameters()),'checkpoint_sha256':sha256_file(dest/'best.pt')}
                (dest/'validation_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
                (dest/'validation_protocol.json').write_text(json.dumps(desired,indent=2)+'\n')
                print('VALIDATION ONLY',json.dumps(report)); continue
            if a.evaluate_only and sha256_file(dest/'best.pt')!=json.loads((dest/'validation_metrics.json').read_text())['checkpoint_sha256']: raise RuntimeError('Selected checkpoint changed')
            ref_model.eval(); preds={'AFQL-GNN':[], 'WirelessNet-B1-adapted':[]}; truths=[]; folders=[]; test_indices=[]
            if len(meta['test_idx'])!=len(test): raise RuntimeError('Test index count mismatch')
            with torch.no_grad():
                for index,g in zip(meta['test_idx'],test):
                    truths.append(g['target_throughput'])
                    folders.extend([g['config_folder']]*len(g['target_throughput']))
                    test_indices.extend([index]*len(g['target_throughput']))
                    for name,m in [('AFQL-GNN',ref_model),('WirelessNet-B1-adapted',model)]:
                        r=trainer.predict(m,g,norm,torch.device(a.device)); preds[name].append(r['throughput_pred'])
            y=np.concatenate(truths); rows=[]
            for name,m in [('AFQL-GNN',ref_model),('WirelessNet-B1-adapted',model)]:
                yh=np.concatenate(preds[name]); assert yh.shape==y.shape and np.isfinite(yh).all()
                met=compute_metrics(yh,y); row={'scenario':sc,'model':name,'seed':meta['seed'],'subsample':meta['subsample_ratio'],'n_graphs':len(test),'n_flows':len(y),'MAE_bps':float(met['MAE']),'RMSE_bps':float(met['RMSE']),'MAE_kbps':float(met['MAE'])/1000,'RMSE_kbps':float(met['RMSE'])/1000,'MAPE_percent':float(met['MAPE (%)']),'R2':float(met['R²']),'Acc20_percent':float(np.mean(np.abs(yh-y)/(np.abs(y)+1e-6)<.20)*100),'parameters':sum(p.numel() for p in m.parameters())}
                rows.append(row); print(json.dumps(row)); np.savez_compressed(dest/(name+'.npz'),true=y,pred=yh,config_folder=np.asarray(folders,dtype=str),test_graph_index=np.asarray(test_indices,dtype=np.int64))
            (dest/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
            (dest/'protocol.json').write_text(json.dumps({**desired,'reference_arch':arch},indent=2)+'\n')
            completed+=1
            summarize(a.output)
            del built,train,val,test,norm,ref_model,ref_ckpt,best,model
            if not a.evaluate_only: del result
        finally:
            ds.build_graph=orig_build; ds.load_scenario_snapshots=orig_loader
    if completed and not a.audit_only:
        summarize(a.output)

if __name__=='__main__': main()
