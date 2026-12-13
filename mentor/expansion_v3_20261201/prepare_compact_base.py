"""Reuse identical base log probabilities with explicit provenance and rebound metadata."""
import json
from pathlib import Path
import numpy as np
from freeze_models import digest

BASE=Path(__file__).resolve().parent


def main():
    new=BASE/'T8_MODEL_FREEZE.json';freeze=json.loads(new.read_text())
    assert freeze['parent_model_freeze_sha256']==digest(BASE/'MODEL_FREEZE.json')
    old_path=BASE/'evaluation_predictions/base.npz';old_receipt=old_path.with_suffix('.json')
    source=json.loads(old_receipt.read_text())
    assert source['model_freeze_sha256']==digest(BASE/'MODEL_FREEZE.json') and source['predictions_sha256']==digest(old_path)
    out=BASE/'compact_predictions';out.mkdir(exist_ok=True)
    path=out/'base.npz'
    assert not path.exists()
    with np.load(old_path) as z:
        data={k:z[k] for k in z.files};assert int(data['done'])==681
    data['model_freeze_sha256']=np.array(digest(new));np.savez_compressed(path,**data)
    with np.load(path) as z:
        assert np.array_equal(z['logps'],data['logps']) and np.array_equal(z['scores'],data['scores'])
    receipt={'name':'base','model_freeze_sha256':digest(new),'predictions_sha256':digest(path),'pairs':681,'labels_opened':False,
        'source_archive_sha256':digest(old_path),'source_receipt_sha256':digest(old_receipt),'only_freeze_metadata_rebound':True}
    with path.with_suffix('.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
