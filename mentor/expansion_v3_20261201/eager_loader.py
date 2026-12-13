"""Execution-only repair for Windows safetensors GPU slice access violations."""
import hashlib,json,runpy,sys
from datetime import datetime,timezone
from pathlib import Path
import torch
import transformers.modeling_utils as modeling

BASE=Path(__file__).resolve().parent
MODEL=(BASE.parent/'training_research/assets/model/model.safetensors').resolve()
original_open=modeling.safe_open
cache={}


def state():
    if not cache:
        recipe=json.loads((BASE/'RECIPE_FREEZE.json').read_text())
        expected=next(v for k,v in recipe['original_sources_sha256'].items() if (BASE.parents[1]/k).resolve()==MODEL)
        with MODEL.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected
            f.seek(0);size=int.from_bytes(f.read(8),'little');header=json.loads(f.read(size))
        cache.update(header=header,start=8+size,sha256=expected)
    return cache


def tensor_from_bytes(key,device):
    source=state();record=source['header'][key];low,high=record['data_offsets']
    dtype=modeling.str_to_torch_dtype[record['dtype']]
    value=torch.empty(record['shape'],dtype=dtype,device=device)
    flat=value.view(torch.uint8).reshape(-1)
    assert flat.numel()==high-low
    with MODEL.open('rb') as f:
        f.seek(source['start']+low)
        for offset in range(0,high-low,8*1024*1024):
            size=min(8*1024*1024,high-low-offset);data=bytearray(f.read(size));assert len(data)==size
            flat[offset:offset+size].copy_(torch.frombuffer(data,dtype=torch.uint8))
    return value


class Slice:
    def __init__(self,key,device):self.key,self.device=key,device
    def get_shape(self):return state()['header'][self.key]['shape']
    def get_dtype(self):return state()['header'][self.key]['dtype']
    def __getitem__(self,index):
        assert index is Ellipsis
        return tensor_from_bytes(self.key,self.device)


class EagerFile:
    def __init__(self,device):self.device=device
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def keys(self):return [k for k in state()['header'] if k!='__metadata__']
    def metadata(self):return state()['header'].get('__metadata__')
    def get_slice(self,key):return Slice(key,self.device)
    def get_tensor(self,key):return tensor_from_bytes(key,self.device)


def safe_open(path,framework='pt',device='cpu'):
    if Path(path).resolve()==MODEL:
        assert framework=='pt'
        return EagerFile(device)
    return original_open(path,framework=framework,device=device)


def main():
    assert len(sys.argv)>1
    script=Path(sys.argv[1]).resolve()
    assert script.parent==BASE and script.name in ['train_t7.py','train_compact.py','predict_t7.py','predict_compact.py']
    modeling.safe_open=safe_open
    # Reuse the frozen loader and verify every backbone tensor after loading.
    sys.path.insert(0,str(BASE.parent/'training_research'))
    import training_core
    frozen_load=training_core.load_policy
    def checked_load(*args,**kwargs):
        model,dtype=frozen_load(*args,**kwargs)
        backbone=model.get_base_model()
        source=state();keys=[k for k in source['header'] if k!='__metadata__']
        with MODEL.open('rb') as f:
            for key in keys:
                record=source['header'][key];low,high=record['data_offsets'];actual=backbone.get_parameter(key)
                assert list(actual.shape)==record['shape'] and actual.dtype==modeling.str_to_torch_dtype[record['dtype']],key
                raw=actual.detach().view(torch.uint8).reshape(-1);f.seek(source['start']+low)
                for offset in range(0,high-low,8*1024*1024):
                    size=min(8*1024*1024,high-low-offset)
                    assert raw[offset:offset+size].cpu().numpy().tobytes()==f.read(size),key
        event={'utc':datetime.now(timezone.utc).isoformat(),'script':script.name,
               'base_tensors_equal':len(keys),'dtype':str(dtype),
               'base_sha256':source['sha256'],
               'repair':'streamed 8MiB buffers replace safetensors GPU storage slicing; frozen training code unchanged'}
        with (BASE/'logs/EAGER_LOADER_CHECKS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')
        cache.clear()
        print(json.dumps(event),flush=True)
        return model,dtype
    training_core.load_policy=checked_load
    sys.argv=sys.argv[1:]
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()
