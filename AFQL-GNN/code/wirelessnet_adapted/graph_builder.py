"""Reuse AFQL preprocessing verbatim, append only serving-cell topology."""
import numpy as np
from wireless_gnn.graph_builder import build_graph as afql_build_graph, _flow_ue_index

def build_graph(snapshot):
    g = afql_build_graph(snapshot)
    if g is None:
        return None
    active = [f for f in snapshot['flows'] if (f.get('delay',0)>0 or f.get('throughput',0)>0) and f.get('dst','').startswith('ue')]
    ids = sorted({_flow_ue_index(f['dst']) for f in active})
    nodes = {n['id']:n for n in snapshot['nodes']}
    bs_ids = {k for k in nodes if k.startswith('gnb')}
    if len(ids) != g['n_queues'] or len(active) != g['n_flows']:
        raise ValueError('AFQL queue/flow order mismatch')
    if len(ids) != len(active):
        raise ValueError('Multiple eligible DL flows per UE: cannot use original UE readout without adaptation')
    mapping = {}; first=[]; assignment=[]
    for i, uid in enumerate(ids):
        bs = nodes.get(f'ue{uid}',{}).get('serving_gnb')
        if bs not in bs_ids:
            raise ValueError(f'Invalid serving_gnb for ue{uid}: {bs!r}; do not silently invent topology')
        if bs not in mapping:
            mapping[bs]=len(mapping); first.append(i)
        assignment.append(mapping[bs])
    ql=g['queue_to_link']; fq=g['flow_to_queue']
    if not np.array_equal(g['link_to_queue'][ql], np.arange(len(ids))):
        raise ValueError('Invalid AFQL queue/link mapping')
    if not np.array_equal(fq, np.array([ids.index(_flow_ue_index(f['dst'])) for f in active])):
        raise ValueError('Invalid AFQL flow order')
    q=g['queue_feat']; l=g['link_feat']; first=np.asarray(first,dtype=np.int64); assignment=np.asarray(assignment,dtype=np.int64)
    if not np.array_equal(q[:,2:5], q[first[assignment],2:5]) or not np.array_equal(l[ql,4:6],l[ql[first[assignment]],4:6]):
        raise ValueError('Cell features inconsistent for a shared gNB')
    g.update(bs_first_queue=first, queue_to_bs=assignment)
    return g
