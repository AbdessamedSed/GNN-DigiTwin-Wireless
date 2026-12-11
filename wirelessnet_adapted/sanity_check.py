"""Check real sample parity and synthetic multicell / UL / singleton handling."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from wireless_gnn.graph_builder import build_graph as afql
from wireless_gnn.dataset import FeatureNormalizer
from .graph_builder import build_graph
from .model import WirelessNetB1
from .run import check_source


def parity(snapshot):
    ref=afql(snapshot); g=build_graph(snapshot)
    if ref is None:
        assert g is None
        return None
    for k in ref:
        assert np.array_equal(ref[k],g[k]), f'changed AFQL field: {k}'
    # This replacement occurs in the original dataset loader for throughput.
    g['flow_feat'][:,2]=g['target_delay']
    return g


def main():
    p=argparse.ArgumentParser(); p.add_argument('--sample',required=True,type=Path); p.add_argument('--device',default='cpu',choices=['cpu','cuda']); a=p.parse_args()
    check_source(); torch.manual_seed(42)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    snapshots=json.loads(a.sample.read_text()); graphs=[]; example=None
    for s in snapshots:
        g=parity(s)
        if g is not None:
            graphs.append(g)
            if example is None and g['n_flows']>=3: example=s
    assert graphs and example is not None
    norm=FeatureNormalizer()
    for g in graphs[:max(1,int(len(graphs)*.7))]: norm.accumulate(g)
    norm.fit(); model=WirelessNetB1().to(a.device)
    g=norm.normalize(graphs[0]); model.train(); pred,_=model(g)
    assert pred.shape==g['target_throughput'].shape
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt=torch.optim.Adam(model.parameters(),lr=1e-3); opt.step(); opt.zero_grad()
    # Create a second gNB and reassign alternate active DL UEs, retain UL flows.
    mixed=copy.deepcopy(example)
    base=next(n for n in mixed['nodes'] if n['id'].startswith('gnb'))
    clone=copy.deepcopy(base); clone['id']='gnb_test'; clone['tx_power']='0.5W'; clone['x']+=100
    mixed['nodes'].append(clone)
    dl=[f for f in mixed['flows'] if f.get('dst','').startswith('ue') and (f.get('delay',0)>0 or f.get('throughput',0)>0)]
    ids={f['dst'].replace('[','').replace(']','') for f in dl[::2]}
    for n in mixed['nodes']:
        if n['id'] in ids: n['serving_gnb']='gnb_test'
    multi=parity(mixed); assert len(multi['bs_first_queue'])>=2
    model.eval()
    with torch.no_grad():
        before=model(norm.normalize(multi))[0]; assert torch.isfinite(before).all()
        # Alter only the second cell's throughput feature; other cell output unchanged in eval mode.
        altered=copy.deepcopy(mixed); next(n for n in altered['nodes'] if n['id']=='gnb_test')['cell_thr_dl']+=50000
        after=model(norm.normalize(parity(altered)))[0]
        keep=torch.tensor([f['dst'].replace('[','').replace(']','') not in ids for f in dl],device=a.device)
        assert torch.allclose(before[keep],after[keep],rtol=0,atol=1e-6)
        perm=copy.deepcopy(mixed); perm['flows'].reverse(); rev=model(norm.normalize(parity(perm)))[0]
        assert torch.allclose(before.flip(0),rev,rtol=1e-5,atol=1e-5)
    single=copy.deepcopy(example); single['flows']=[dl[0]]+[f for f in single['flows'] if f.get('type')=='UL']
    sg=norm.normalize(parity(single)); model.train(); pred,_=model(sg); assert pred.shape==(1,)
    pred.square().mean().backward(); assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print(f'PASS: {len(snapshots)} snapshots; {len(graphs)} valid AFQL-identical graphs; forward/backward/Adam; synthetic multicell isolation, flow order, UL exclusion, singleton BatchNorm; device={a.device}; parameters={sum(p.numel() for p in model.parameters())}')

if __name__=='__main__': main()
