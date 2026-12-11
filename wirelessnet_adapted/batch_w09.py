"""W09: real disjoint graph batching, original B.1 weights and AFQL data.
Run validation only first. No AFQL retraining. One Adam step per batch.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import train_scenarios as trainer
from . import run
from .model import WirelessNetB1
from .graph_builder import build_graph


def merge(graphs):
    if not graphs:
        raise ValueError('Empty batch')
    out = {k: [] for k in ('flow_feat','queue_feat','link_feat','flow_to_queue','queue_to_link','queue_to_bs','bs_first_queue','target_throughput')}
    qoff = loff = boff = 0
    sizes = []
    for g in graphs:
        nf,nq,nl = (len(g[k]) for k in ('flow_feat','queue_feat','link_feat'))
        nb = len(g['bs_first_queue'])
        if nf < 1 or len(g['target_throughput']) != nf:
            raise ValueError('Invalid flow count')
        sizes.append(nf)
        for k in ('flow_feat','queue_feat','link_feat','target_throughput'):
            out[k].append(g[k])
        for k,off in [('flow_to_queue',qoff),('queue_to_link',loff),('queue_to_bs',boff),('bs_first_queue',qoff)]:
            out[k].append(np.asarray(g[k],dtype=np.int64)+off)
        qoff += nq; loff += nl; boff += nb
    return {k:np.concatenate(v,axis=0) for k,v in out.items()},sizes


def batch_loss(model, graphs, device, norm, loss_type):
    g,sizes=merge(graphs)
    pred,_=model(g)
    y=torch.as_tensor(g['target_throughput'],device=device,dtype=torch.float32)
    p=pred.float()*torch.as_tensor(norm.tput_std,device=device,dtype=torch.float32)+torch.as_tensor(norm.tput_mean,device=device,dtype=torch.float32)
    # Preserve the original equal-per-graph weighting, not equal-per-flow weighting.
    ae=(p-y).abs()
    err=ae if loss_type=='mae' else ae/(y.abs()+1e-6)
    weights=torch.repeat_interleave(torch.tensor([1/n for n in sizes],device=device,dtype=torch.float32),torch.tensor(sizes,device=device),output_size=sum(sizes))
    return (err*weights).sum()/len(sizes),(ae*weights).sum()/len(sizes)


original_epoch=trainer.run_epoch

def batched_epoch(model,loader,device,normalizer,optimizer=None,desc='',scaler=None,target='throughput',loss_type='mape'):
    if optimizer is None:
        return original_epoch(model,loader,device,normalizer,optimizer,desc,scaler,target,loss_type)
    if target!='throughput' or not isinstance(model,WirelessNetB1):
        raise ValueError('W09 supports WirelessNet DL only')
    model.train(); total=mae_total=0.; n=0
    for graphs in tqdm(loader,desc=desc,leave=False,unit='batch'):
        optimizer.zero_grad()
        with torch.amp.autocast(device.type,enabled=device.type=='cuda'):
            loss,mae=batch_loss(model,graphs,device,normalizer,loss_type)
        if not torch.isfinite(loss) or not torch.isfinite(mae):
            raise FloatingPointError('Nonfinite batch loss')
        if scaler is not None and device.type=='cuda':
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); optimizer.step()
        total+=loss.item()*len(graphs); mae_total+=mae.item()*len(graphs); n+=len(graphs)
    if not n: raise ValueError('Empty training epoch')
    return total/n,total/n,mae_total/n


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--scenario',default='SC01')
    p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--skip-completed',action='store_true')
    a=p.parse_args()
    # Fixed independent experiment root; no historical results overwritten.
    root=Path('runs_wirelessnet/W09_batch32')
    root.mkdir(parents=True,exist_ok=True)
    tag=root/'batch_protocol.json'
    spec={'experiment':'W09','training_graphs_per_forward':32,'optimizer_steps_per_batch':1,'validation_forward_graphs':1,'loss_weighting':'equal per graph','hidden_dim':64,'loss':'mape','lr':0.001,'epochs':120,'patience':15}
    if tag.exists() and json.loads(tag.read_text())!=spec: raise RuntimeError('W09 protocol mismatch')
    if not tag.exists(): tag.write_text(json.dumps(spec,indent=2)+'\n')
    trainer.run_epoch=batched_epoch
    sys.argv=['run','--reference','checkpoints_journal_afql_v3_seed42','--scenario',a.scenario,'--device',a.device,'--hidden-dim','64','--epochs','120','--loss','mape','--lr','0.001','--patience','15','--output',str(root),'--evaluate-only' if a.evaluate_only else '--validation-only']
    if a.skip_completed: sys.argv.append('--skip-completed')
    try: run.main()
    finally: trainer.run_epoch=original_epoch

if __name__=='__main__': main()
