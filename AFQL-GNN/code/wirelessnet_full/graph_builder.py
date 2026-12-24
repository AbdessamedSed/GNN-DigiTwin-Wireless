"""All non-serving cells are potential interferers; relative geometry proxy, not RSRP."""
import numpy as np
from wirelessnet_adapted.graph_builder import build_graph as base_builder
from wireless_gnn.graph_builder import _flow_ue_index, _parse_tx_power_watts, _encode_scheduler


def build_graph(snapshot):
    g = base_builder(snapshot)
    if g is None: return None
    nodes = {n['id']: n for n in snapshot['nodes']}
    bs_ids = sorted(k for k in nodes if k.startswith('gnb'))
    ids = sorted({_flow_ue_index(f['dst']) for f in snapshot['flows'] if (f.get('delay',0)>0 or f.get('throughput',0)>0) and f.get('dst','').startswith('ue')})
    ue = [nodes[f'ue{i}'] for i in ids]
    bs = [nodes[k] for k in bs_ids]
    serving = np.array([bs_ids.index(n['serving_gnb']) for n in ue],dtype=np.int64)
    def positions(ns):
        x = np.asarray([[n['x'],n['y'],n.get('z',0.)] for n in ns],dtype=np.float64)
        if not np.isfinite(x).all(): raise ValueError('Nonfinite position')
        return x
    power = np.asarray([_parse_tx_power_watts(n['tx_power']) for n in bs],dtype=np.float64)
    if not np.isfinite(power).all() or np.any(power<=0): raise ValueError('Invalid BS transmit power')
    count = np.bincount(serving,minlength=len(bs))
    raw = np.asarray([[p,c,_encode_scheduler(n.get('scheduling_discipline','')),float(n['cell_thr_dl']),float(n['cell_thr_ul'])] for n,p,c in zip(bs,power,count)],dtype=np.float32)
    if not np.isfinite(raw).all(): raise ValueError('Nonfinite BS features')
    q,l=g['queue_feat'],g['link_feat']; ql=g['queue_to_link']
    expected=np.concatenate([q[:,2:5],l[ql,4:6]],axis=1)
    if not np.allclose(raw[serving],expected): raise ValueError('BS features disagree with original graph')
    distance=np.maximum(np.linalg.norm(positions(ue)[:,None,:]-positions(bs)[None,:,:],axis=-1),1.)
    proxy=power[None,:]/distance**2
    weights=proxy/proxy.sum(axis=1,keepdims=True)
    rows=np.arange(len(ue)); dst,src=np.where(np.arange(len(bs))[None,:]!=serving[:,None])
    g.update(bs_raw=raw, queue_to_bs=serving, comm_weight=weights[rows,serving].astype(np.float32), int_src=src.astype(np.int64),int_dst=dst.astype(np.int64),int_weight=weights[dst,src].astype(np.float32))
    return g
