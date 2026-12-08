import json
from pathlib import Path
import numpy as np
import torch
from .artifacts import ROOT,sha256,write_json,write_csv,write_npz


def initialize(self,cfg,device,output):
    self.cfg,self.device=cfg,device
    cache=ROOT/'data/speed/cache'/cfg.dataset
    proof=json.loads(cache.with_suffix('.json').read_text(encoding='utf-8'))
    for key in ('source_file','graph_file'):
        proof[key]=str(ROOT/proof[key])
    assert sha256(cache.with_suffix('.npz'))==proof['cache_sha256']
    assert sha256(Path(proof['source_file']))==proof['source_sha256']
    assert sha256(Path(proof['graph_file']))==proof['graph_sha256']
    with np.load(cache.with_suffix('.npz')) as a:
        self.raw=a['raw'];self.timestamps=a['timestamps'];self.edges_np=a['edges'];self.sensor_ids=a['sensor_ids']
    raw=self.raw;stamps=self.timestamps;self.nodes=raw.shape[1]
    assert np.all(np.diff(stamps)==np.timedelta64(5,'m'))
    self.slots_np=((stamps-stamps.astype('datetime64[D]')).astype('timedelta64[m]').astype(np.int64)//5)
    n=len(raw);a=int(.6*n);b=a+int(.2*n)
    self.bounds=dict(train=(0,a),val=(a,b),test=(b,n))
    self.mean_np=np.nanmean(raw[:a],axis=0);self.std_np=np.nanstd(raw[:a],axis=0).clip(1e-5)
    self.mean,self.std=[torch.as_tensor(v,device=device) for v in (self.mean_np,self.std_np)]
    self.tensor=torch.as_tensor(raw,device=device);self.slots=torch.as_tensor(self.slots_np,device=device)
    bad=(~np.isfinite(raw).all(1)).astype(np.int64);prefix=np.r_[0,bad.cumsum()]
    self.origins={};excluded={}
    for name,(lo,hi) in self.bounds.items():
        candidates=np.arange(cfg.train_start if name=='train' else max(lo,cfg.history),hi-cfg.eligibility+1,cfg.train_stride if name=='train' else 1,dtype=np.int64)
        valid=(prefix[candidates+cfg.eligibility]-prefix[candidates-cfg.history])==0
        self.origins[name]=candidates[valid];excluded[name]=int((~valid).sum())
        assert len(self.origins[name])>0
    self.selection=self.origins['val'][::cfg.selection_stride]
    self.edges=torch.as_tensor(self.edges_np,device=device)
    degree=np.bincount(self.edges_np[:,1],minlength=self.nodes)
    self.degree=torch.as_tensor(degree.clip(1),device=device)
    self.edge_file=Path(proof['graph_file'])
    self.manifest=dict(dataset=cfg.dataset,data_file=proof['source_file'],data_hash=proof['source_sha256'],shape=list(raw.shape),
        nodes=self.nodes,units=proof['units'],interval_minutes=5,feature='speed',normalization='training-only node nanmean/std; no imputed targets',
        cache_file=str(cache.with_suffix('.npz')),cache_hash=proof['cache_sha256'],timestamp_provenance='original HDF clock labels; regular 5-minute grid; no timezone conversion',
        missing_policy='clock gaps retained as NaN; exclude every window whose complete history or eligibility span crosses a gap; no interpolation',excluded_windows=excluded,
        inserted_missing_rows=proof['inserted_missing_rows'],missing_timestamps=proof['missing_timestamps'],
        splits={k:dict(start=lo,end_exclusive=hi,first=str(stamps[lo]),last=str(stamps[hi-1])) for k,(lo,hi) in self.bounds.items()},
        window_counts={k:len(v) for k,v in self.origins.items()},selection_windows=len(self.selection),
        graph_file=proof['graph_file'],graph_hash=proof['graph_sha256'],graph_policy=proof['graph_policy'],graph_mapping_check=proof['mapping'],
        directed_candidate_edges=len(self.edges_np),isolated_nodes=int((degree==0).sum()))
    self.case_origin=int(next((t for t in self.origins['val'] if self.slots_np[t-1]==94),self.origins['val'][0]))
    target=int(np.flatnonzero(degree>=2)[0]);self.case_edge=int(np.flatnonzero(self.edges_np[:,1]==target)[0])
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'data_audit.json',self.manifest)
    write_csv(output/'node_mapping.csv',[dict(node_index=i,sensor_id=int(v)) for i,v in enumerate(self.sensor_ids)])
    write_csv(output/'physical_edges.csv',[dict(edge_id=i,source=int(s),target=int(t)) for i,(s,t) in enumerate(self.edges_np)])
    write_npz(output/'normalization.npz',mean=self.mean_np,std=self.std_np)
