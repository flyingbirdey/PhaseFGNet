import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .artifacts import write_json, write_npz, sha256


def ensure_shared(directory, data):

    suite=next(p for p in directory.parents if (p/'reference/manifest.json').exists())
    folder=suite/'predictions';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'shared_data.npz';meta=folder/'shared_data.json'
    if meta.exists():
        info=json.loads(meta.read_text(encoding='utf-8'))
        if info['data_hash']!=data.manifest['data_hash'] or sha256(path)!=info['archive_sha256']:
            raise ValueError('Shared prediction data version or checksum mismatch')
    else:
        write_npz(path,raw=data.raw,timestamps=data.timestamps,node_index=np.arange(data.nodes),sensor_ids=data.sensor_ids)
        info=dict(dataset=data.manifest['dataset'],data_hash=data.manifest['data_hash'],
            archive_sha256=sha256(path),axes=['time','node'],dtype='float32',
            scope='One complete raw timeline per suite; window truth is indexed by origin and lead, never copied for each model')
        write_json(meta,info)
    return dict(storage_format='compact_float32_v1',
        shared_data=os.path.relpath(path,directory/'predictions').replace('\\','/'),
        shared_data_sha256=info['archive_sha256'],data_hash=info['data_hash'],
        prediction_encoding='little-endian float32 bytes shuffled into [byte, flattened sample/lead/node]; ZIP DEFLATE level1; no quantization',
        reconstruction='truth=shared.raw[origin+lead]; residual=float32(prediction-truth); mask=isfinite(truth)&(truth>=1e-4); timestamps=shared.timestamps[origin+lead]',
        reader='phase_i123_full.predictions.PredictionReader; read(part) or iter_parts(); yields legacy-compatible arrays one chunk at a time')


def write_part(path, origin, prediction):
    prediction=np.ascontiguousarray(prediction,dtype='<f4')
    digest=hashlib.sha256(prediction.tobytes()).hexdigest()
    
    shuffled=prediction.view(np.uint8).reshape(-1,4).T.copy()
    write_npz(path,origin=np.asarray(origin,dtype=np.int64),prediction_bytes=shuffled,
        prediction_shape=np.array(prediction.shape,dtype=np.int64),prediction_sha256=np.array(digest))


class PredictionReader:

    def __init__(self, run_directory):
        self.folder=Path(run_directory)/'predictions'
        self.manifest=json.loads((self.folder/'manifest.json').read_text(encoding='utf-8'))
        self.shared=None
        if self.manifest.get('storage_format')=='compact_float32_v1':
            path=(self.folder/self.manifest['shared_data']).resolve()
            if sha256(path)!=self.manifest['shared_data_sha256']:
                raise ValueError('Shared prediction archive checksum mismatch')
            with np.load(path,allow_pickle=False) as saved:
                self.shared={key:saved[key] for key in ('raw','timestamps','node_index')}

    def read(self, part):
        if part not in self.manifest['parts']:raise ValueError('Part is not listed in the run manifest')
        with np.load(self.folder/part,allow_pickle=False) as saved:
            if self.shared is None:return {key:saved[key] for key in saved.files}
            shape=tuple(saved['prediction_shape'].tolist());origin=saved['origin']
            prediction=saved['prediction_bytes'].T.copy().view('<f4').reshape(shape)
            if hashlib.sha256(prediction.tobytes()).hexdigest()!=saved['prediction_sha256'].item():
                raise ValueError('Decoded prediction checksum mismatch')
        ix=origin[:,None]+np.arange(shape[1])[None]
        truth=self.shared['raw'][ix]
        return dict(origin=origin,prediction=prediction,truth=truth,
            residual=prediction-truth,valid_mask=np.isfinite(truth)&(truth>=1e-4),
            timestamps=self.shared['timestamps'][ix],node_index=self.shared['node_index'])

    def iter_parts(self):
        for part in self.manifest['parts']:yield self.read(part)


def export_legacy(run_directory, output_directory):

    output=Path(output_directory);output.mkdir(parents=True,exist_ok=True)
    reader=PredictionReader(run_directory)
    for name in reader.manifest['parts']:write_npz(output/name,**reader.read(name))
