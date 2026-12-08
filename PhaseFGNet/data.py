import json
from pathlib import Path
import numpy as np
import torch
from .artifacts import ROOT, sha256, write_json, write_csv, write_npz


class TrafficData:
    def __init__(self, cfg, device, output):
        if cfg.dataset in ('METR-LA','PEMS-BAY'):
            from .speed_data import initialize
            initialize(self,cfg,device,output)
            return
        self.cfg, self.device = cfg, device
        dataset = cfg.dataset
        basename = {'PEMS03':'PEMS03.npz','PEMS04':'pems04.npz','PEMS07':'PEMS07.npz','PEMS08':'pems08.npz'}[dataset]
        source = ROOT / 'data/PeMs' / dataset / basename
        digest = sha256(source)
        with np.load(source, allow_pickle=False) as archive:
            raw = archive['data'][..., 0].astype(np.float32)
        self.sensor_ids = np.arange(raw.shape[1])
        if dataset == 'PEMS03':
            packed = ROOT / 'data/packed/PEMS03_clock'
            proof_file = packed/'provenance.json'
            proof = json.loads(proof_file.read_text(encoding='utf-8'))
            assert proof['npz_sha256'] == digest
            id_file = ROOT/'data/PeMs/PEMS03/PEMS03.txt'
            csv_file = ROOT/'data/PeMs/PEMS03/PEMS03_data.csv'
            assert sha256(id_file)==proof['sensor_ids_sha256'] and sha256(csv_file)==proof['csv_sha256']
            self.sensor_ids = np.loadtxt(id_file,dtype=np.int64)
            header = np.array(csv_file.open(encoding='utf-8').readline().strip().split(','),dtype=np.int64)
            np.testing.assert_array_equal(header,self.sensor_ids)
            np.testing.assert_array_equal(np.loadtxt(csv_file,delimiter=',',skiprows=1,dtype=np.float32),raw)
            assert len(set(self.sensor_ids.tolist()))==raw.shape[1]
            assert sha256(packed/'timestamps.npy')==proof['timestamp_sha256']
            clock_provenance='reconstructed published 5-minute row clock; original row timestamps unavailable; no timezone/DST conversion'
        else:
            packed = ROOT / 'data/packed' / dataset.replace('PEMS','PeMS')
            proof_file = packed/'manifest.json'
            proof = json.loads(proof_file.read_text(encoding='utf-8'))
            assert proof['local_npz_sha256'] == digest
            assert proof['node_order_verified'] and proof['all_atomic_rows_verified']
            linked = np.load(packed/'flow.npy', mmap_mode='r')
            np.testing.assert_array_equal(raw, linked.astype(np.float32))
            clock_provenance='all packed atomic flow rows matched to raw NPZ; published timestamp labels, no timezone/DST conversion'
        stamps = np.load(packed/'timestamps.npy').astype('datetime64[m]')
        assert len(stamps) == len(raw) and np.all(np.diff(stamps) == np.timedelta64(5, 'm'))
        assert np.isfinite(raw).all() and (raw >= 0).all()
        self.raw, self.timestamps = raw, stamps
        self.nodes = raw.shape[1]
        self.slots_np = ((stamps-stamps.astype('datetime64[D]')).astype('timedelta64[m]').astype(np.int64)//5)
        self.bounds = dict(train=(0, int(.6*len(raw))), val=(int(.6*len(raw)), int(.6*len(raw))+int(.2*len(raw))),
                           test=(int(.6*len(raw))+int(.2*len(raw)), len(raw)))
        train = raw[:self.bounds['train'][1]]
        self.mean_np, self.std_np = train.mean(0), train.std(0).clip(1e-5)
        self.mean, self.std = [torch.as_tensor(v, device=device) for v in (self.mean_np, self.std_np)]
        self.tensor = torch.as_tensor(raw, device=device)
        self.slots = torch.as_tensor(self.slots_np, device=device)
        self.origins = {name: np.arange(cfg.train_start if name=='train' else lo,
            hi-cfg.eligibility+1, cfg.train_stride if name=='train' else 1, dtype=np.int64)
            for name, (lo, hi) in self.bounds.items()}
        self.selection = self.origins['val'][::cfg.selection_stride]
        assert all(len(v)>0 for v in self.origins.values()) and cfg.history<=cfg.train_start
        assert cfg.reference_end<=cfg.train_start and cfg.eligibility>=cfg.horizon
        
        edge_name = {'PEMS03':'PEMS03.csv','PEMS07':'PEMS07.csv'}.get(dataset,'distance.csv')
        self.edge_file = ROOT / 'data/PeMs' / dataset / edge_name
        rows = np.genfromtxt(self.edge_file, delimiter=',', skip_header=1)
        original = rows[:, :2].astype(np.int64)
        assert np.array_equal(original, rows[:, :2])
        if dataset=='PEMS03':
            mapping={int(node):i for i,node in enumerate(self.sensor_ids)}
            original=np.array([[mapping[int(a)],mapping[int(b)]] for a,b in original],dtype=np.int64)
        assert original.min()>=0 and original.max()<self.nodes
        pairs = sorted({(int(a),int(b)) for a,b in original if a!=b} |
                       {(int(b),int(a)) for a,b in original if a!=b})
        self.edges_np = np.asarray(pairs, dtype=np.int64)
        graph = np.zeros((self.nodes, self.nodes), dtype=bool)
        graph[self.edges_np[:,0], self.edges_np[:,1]] = True
        if dataset!='PEMS03':
            np.testing.assert_array_equal(graph, np.load(packed/'adjacency.npy') != 0)
        self.edges = torch.as_tensor(self.edges_np, device=device)
        self.degree = torch.bincount(self.edges[:,1], minlength=self.nodes).clamp_min(1)
        self.manifest = dict(dataset=dataset, data_file=str(source), data_hash=digest, shape=list(raw.shape),
            timestamp_file=str(packed/'timestamps.npy'), timestamp_hash=sha256(packed/'timestamps.npy'),
            verification_manifest_hash=sha256(proof_file), timestamp_provenance=clock_provenance, interval_minutes=5,
            nodes=self.nodes, node_ids='PEMS03.txt sensor IDs matched to CSV headers' if dataset=='PEMS03' else 'benchmark row indices; external detector IDs not supplied',
            units='vehicles per 5 minutes', feature=0, normalization='train-only node mean/std float32; RevIN population variance',
            splits={k:dict(start=a,end_exclusive=b,first=str(stamps[a]),last=str(stamps[b-1])) for k,(a,b) in self.bounds.items()},
            window_counts={k:len(v) for k,v in self.origins.items()}, selection_windows=len(self.selection),
            graph_file=str(self.edge_file), graph_hash=sha256(self.edge_file), original_edge_rows=len(rows), directed_candidate_edges=len(pairs),
            graph_policy='remove loops/deduplicate; expand each road connection in both candidate directions; not causal traffic direction',
            graph_mapping_check='sensor-ID mapping verified against all CSV flow columns' if dataset=='PEMS03' else 'row bounds and equality to independently packed official binary adjacency',
            isolated_nodes=int((~graph.any(0)).sum()))
        self.case_origin = int(next((t for t in self.origins['val'] if self.slots_np[t-1]==94), self.origins['val'][0]))
        degree = graph.sum(0)
        target = int(np.flatnonzero(degree>=2)[0]) if (degree>=2).any() else int(pairs[0][1])
        source_node = int(np.flatnonzero(graph[:,target])[0])
        self.case_edge = int(pairs.index((source_node,target)))
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/'data_audit.json', self.manifest)
        write_json(output/'case_selection.json', dict(origin=self.case_origin, edge_id=self.case_edge,
            source=source_node,target=target,k=2,far_k=122,selection='earliest valid 07:50 observation; lowest target row with indegree>=2; lowest source row'))
        write_csv(output/'physical_edges.csv', [dict(edge_id=e,source=a,target=b,source_id=int(self.sensor_ids[a]),target_id=int(self.sensor_ids[b]),
            target_degree=int(graph[:,b].sum()), original_forward=bool(((original==[a,b]).all(1)).any()),
            original_reverse=bool(((original==[b,a]).all(1)).any())) for e,(a,b) in enumerate(pairs)])
        write_csv(output/'node_mapping.csv',[dict(node_index=i,sensor_id=int(v)) for i,v in enumerate(self.sensor_ids)])
        write_npz(output/'normalization.npz', mean=self.mean_np,std=self.std_np)

    def batch(self, origins, horizon):
        t = torch.as_tensor(origins, device=self.device)
        x = self.tensor[t[:,None]+torch.arange(-self.cfg.history,0,device=self.device)]
        y = self.tensor[t[:,None]+torch.arange(horizon,device=self.device)]
        return x, y, t

    def input(self, origins):
        t = torch.as_tensor(origins, device=self.device)
        return self.tensor[t[:,None]+torch.arange(-self.cfg.history,0,device=self.device)], t
