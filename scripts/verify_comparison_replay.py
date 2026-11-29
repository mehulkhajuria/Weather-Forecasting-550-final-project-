"""Replay retrieved comparison checkpoints locally; never run this on a login node."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from numerical_runtime import NumericalPredictor,interleave
from comparison_experiments import predict,write_json


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest',default='experiments/comparison_manifest.json')
    parser.add_argument('--data',default='data/runs/numerical-fix/source-supervised.npz',
                        help='Preserved original dataset, not an unverified replacement')
    args=parser.parse_args();torch.set_num_threads(4)
    plan=json.loads(Path(args.manifest).read_text());root=Path(plan['local_root'])
    if not plan.get('results_retrieved'): raise ValueError('Reconcile and retrieve completed outputs first')
    ids=plan['design']['outer_split']['test']
    with np.load(args.data,allow_pickle=False) as data:
        if data['X_numerical'].shape!=(2123,3,5,32,32) or data['X_goes'].shape!=(2123,3,1,32,32):
            raise ValueError('Original model-facing schema required')
        num=interleave(data['X_numerical'][ids].reshape(-1,15,32,32),data['X_num_mask'][ids].reshape(-1,15,32,32))
        goes=interleave(data['X_goes'][ids].reshape(-1,3,32,32),data['X_goes_mask'][ids].reshape(-1,3,32,32))
        truth=data['Y_rain_mm'][ids];valid=data['Y_rain_mask'][ids]
        times=data['issuance_times_utc'][ids]
    with np.load(root/'fold-3/predictions.npz',allow_pickle=False) as data:
        lookup={int(index):i for i,index in enumerate(data['indices'])}
        overlay=torch.from_numpy(data['overlay_interleaved'][[lookup[i] for i in ids]])
    inputs={'satellite':goes,'direct':torch.cat((goes,num),1),'overlay':torch.cat((goes,overlay),1)}
    report={'manifest_id':plan['manifest_id'],'device':'cpu','rtol':1e-4,'atol_mm':1e-5,'models':{}}
    for kind,x in inputs.items():
        model=NumericalPredictor.load(root/kind/'model.pt')
        if model.metadata['dataset']['sha256']!=plan['design']['dataset_sha256']:
            raise ValueError('Checkpoint source differs from experiment manifest')
        actual=predict(model,x,plan['design']['input_channels'][kind])
        with np.load(root/'summary'/f'{kind}-test-predictions.npz',allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference['indices'],ids)
            np.testing.assert_array_equal(reference['issuance_times_utc'],times)
            np.testing.assert_array_equal(reference['targets_mm'],truth)
            np.testing.assert_array_equal(reference['target_valid'],valid)
            np.testing.assert_allclose(actual,reference['predictions_mm'],rtol=1e-4,atol=1e-5)
            report['models'][kind]={'samples':len(ids),'max_difference_mm':float(np.max(np.abs(actual-reference['predictions_mm'])))}
    report['status']='passed';write_json(root/'local-replay.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
