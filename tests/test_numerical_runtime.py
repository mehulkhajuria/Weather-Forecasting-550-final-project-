"""Focused numerical contract tests; training dependencies are optional for acquisition."""
import sys
from pathlib import Path
import numpy as np
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('neuralop')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from numerical_runtime import (InterleavedNormalizer, NumericalPredictor, calc_error,
                               interleave, load_data, save_predictor)
from neuralop.models import FNO
from numerical_splits import create_split, validate_split


def paired(channels=30,n=2):
    values=torch.arange(n*(channels//2)*32*32,dtype=torch.float32).reshape(n,channels//2,32,32)/100
    return interleave(values,torch.ones_like(values))


def test_ground_truth_mask_not_predicted_mask():
    y=torch.zeros(1,4,32,32); pred=torch.zeros_like(y)
    y[0,0,0,0]=2; y[0,1,0,0]=1; pred[0,0,0,0]=5
    pred[:,1::2]=1; pred[0,1,0,0]=0
    pred[0,0,0,1]=10000
    assert calc_error(y=y,y_pred=pred).item()==9
    pred[:,1::2]=-100
    assert calc_error(y=y,y_pred=pred).item()==9
    with pytest.raises(TypeError): calc_error(pred,y)


def test_empty_target_cannot_report_zero_error():
    with pytest.raises(ValueError,match='no valid'): calc_error(y=torch.zeros(1,4,32,32),y_pred=torch.zeros(1,4,32,32))


def test_physical_metrics_keep_horizons_and_units():
    from numerical_runtime import physical_metrics
    values=torch.ones(1,2,32,32); values[:,1]=2
    y=interleave(values,torch.ones_like(values))
    prediction=interleave(values*2,torch.zeros_like(values))
    metrics=physical_metrics(y,prediction)
    assert metrics['+1h']['mse_mm2']==1 and metrics['+3h']['mse_mm2']==4
    assert metrics['all']['mse_mm2']==2.5
    assert metrics['all']['rmse_mm']==pytest.approx(2.5**.5)
    assert metrics['all']['mae_mm']==1.5 and metrics['all']['zero_mse_mm2']==2.5
    assert metrics['all']['event_thresholds_mm_per_hour']['1.0']['csi']==1
    assert metrics['all']['event_thresholds_mm_per_hour']['5.0']['csi'] is None


def test_normalization_preserves_masks_missing_zeros_and_training_statistics():
    train=paired(); train[:,1,0,0]=0; train[:,0,0,0]=0
    normalizer=InterleavedNormalizer.fit(train)
    before={k:v.clone() for k,v in normalizer.state_dict().items()}
    normalized=normalizer.transform(train)
    assert torch.equal(normalized[:,1::2],train[:,1::2])
    assert torch.all(normalized[:,0,0,0]==0)
    restored=normalizer.inverse_transform(normalized)
    valid=train[:,1::2].bool()
    torch.testing.assert_close(restored[:,0::2][valid],train[:,0::2][valid],atol=2e-5,rtol=2e-6)
    heldout=paired(); heldout[:,0::2]+=100
    normalizer.transform(heldout)
    for k,v in before.items(): assert torch.equal(v,normalizer.state_dict()[k])


def test_constant_channels_are_finite_and_masks_are_exact():
    x=interleave(torch.ones(1,15,32,32)*1000,torch.ones(1,15,32,32))
    n=InterleavedNormalizer.fit(x); z=n.transform(x)
    assert torch.all(z[:,0::2]==0); assert torch.all(z[:,1::2]==1)
    assert torch.isfinite(n.transform(x*2)).all()


@pytest.mark.xfail(strict=True,raises=AssertionError,reason='Shared UnitGaussianNormalizer adds eps to odd mask std; isolated wrapper preserves masks')
def test_shared_normalizer_mask_issue_for_owner_review():
    from inspect_processed_data import provide_normalizer
    x=paired()
    shared=provide_normalizer([{'x':row} for row in x],'x',30)
    assert torch.equal(shared.transform(x)[:,1::2],x[:,1::2])


@pytest.mark.xfail(strict=True,raises=AssertionError,reason='Shared transform shifts missing zero placeholders; numerical wrapper rezeros them')
def test_shared_normalizer_missing_zero_issue_for_owner_review():
    from inspect_processed_data import provide_normalizer
    x=paired(); x[:,1,0,0]=0; x[:,0,0,0]=0
    shared=provide_normalizer([{'x':row} for row in x],'x',30)
    assert torch.all(shared.transform(x)[:,0,0,0]==0)


def test_checkpoint_reload_and_overlay_contract(tmp_path):
    torch.set_num_threads(2); torch.manual_seed(1)
    x,y=paired(),paired(4)
    inn,out=InterleavedNormalizer.fit(x),InterleavedNormalizer.fit(y)
    config={'n_modes':(2,2),'hidden_channels':4,'in_channels':30,'out_channels':4,'positional_embedding':'grid'}
    model=FNO(**config); predictor=NumericalPredictor(model,inn,out,{})
    precision_before=(torch.backends.cuda.matmul.fp32_precision,torch.backends.cudnn.conv.fp32_precision)
    before=predictor.predict(x)
    assert (torch.backends.cuda.matmul.fp32_precision,torch.backends.cudnn.conv.fp32_precision)==precision_before
    path=tmp_path/'model.pt'; save_predictor(path,model,inn,out,config,{})
    assert torch.load(path,weights_only=True)['precision_policy']['inference']=='ieee'
    reloaded=NumericalPredictor.load(path).predict(x)
    torch.testing.assert_close(before['rain_mm'],reloaded['rain_mm'],rtol=0,atol=0)
    assert reloaded['rain_mm'].shape==(2,2,32,32)
    assert torch.isfinite(reloaded['rain_mm']).all()
    assert reloaded['valid'].dtype==torch.bool
    assert reloaded['horizons_hours']==[1,3]
    assert not reloaded['validity_rule_validated'] and not reloaded['learned_mask_channels_used']
    # Future overlay consumer: 6 GOES channels + 4 physical prediction/mask channels.
    overlay=reloaded['overlay_interleaved']
    assert torch.cat((paired(6),overlay),dim=1).shape==(2,10,32,32)
    unsupported=torch.zeros_like(x)
    unsupported_prediction=NumericalPredictor.load(path).predict(unsupported)
    assert not unsupported_prediction['valid'].any()
    assert torch.all(unsupported_prediction['overlay_interleaved']==0)
    broken=NumericalPredictor.load(path)
    broken.model.forward=lambda inputs: torch.full((len(inputs),4,32,32),float('nan'))
    with pytest.raises(FloatingPointError,match='finite'): broken.predict(x)


def test_incompatible_input_and_legacy_checkpoint_rejected(tmp_path):
    from numerical_runtime import check_interleaved
    with pytest.raises(ValueError,match='Expected'): check_interleaved(paired(28),30)
    x=paired(); x[:,1]=.25
    with pytest.raises(ValueError,match='binary'): check_interleaved(x,30)
    x=paired(); x[:,0,0,0]=float('nan')
    with pytest.raises(ValueError,match='finite'): check_interleaved(x,30)
    torch.save({'model_state':{}},tmp_path/'old.pt')
    with pytest.raises(ValueError,match='preprocessing'): NumericalPredictor.load(tmp_path/'old.pt')


@pytest.fixture
def schema():
    from numerical_runtime import FEATURES
    times=np.array(['2026-08-01T04:00:00Z','2026-08-01T05:00:00Z'])
    return dict(X_numerical=np.ones((2,3,5,32,32),np.float32),X_num_mask=np.ones((2,3,5,32,32),bool),
                Y_rain_mm=np.ones((2,2,32,32),np.float32),Y_rain_mask=np.ones((2,2,32,32),bool),
                feature_names=FEATURES,forecast_horizons_hours=[1,3],issuance_times_utc=times,
                rain_valid_end_times_utc=np.array([['2026-08-01T05:00:00Z','2026-08-01T07:00:00Z'],
                                                 ['2026-08-01T06:00:00Z','2026-08-01T08:00:00Z']]),
                precip_episode_ids=['rain_a','rain_a'],lat_grid=np.zeros((32,32)),lon_grid=np.zeros((32,32)),
                goes_available_times_utc=[['2026-08-01T02:00:00Z','2026-08-01T03:00:00Z','2026-08-01T04:00:00Z'],
                                          ['2026-08-01T03:00:00Z','2026-08-01T04:00:00Z','2026-08-01T05:00:00Z']],
                latest_station_observation_times_utc=[['2026-08-01T01:00:00Z','2026-08-01T02:00:00Z','2026-08-01T03:00:00Z'],
                                                       ['2026-08-01T02:00:00Z','2026-08-01T03:00:00Z','2026-08-01T04:00:00Z']],
                observation_latency_minutes=10)


@pytest.mark.parametrize('change',['none','missing','feature_order','shape','horizon','future_input','placeholder'])
def test_dataset_schema(tmp_path,schema,change):
    if change=='missing': del schema['X_num_mask']
    if change=='feature_order': schema['feature_names']=list(reversed(schema['feature_names']))
    if change=='shape': schema['X_numerical']=schema['X_numerical'][:,:,:4]
    if change=='horizon': schema['rain_valid_end_times_utc'][0,0]='2026-08-01T06:00:00Z'
    if change=='future_input': schema['goes_available_times_utc'][0][0]='2026-08-01T04:00:00Z'
    if change=='placeholder': schema['X_num_mask'][0,0,0,0,0]=False
    path=tmp_path/'data.npz'; np.savez(path,**schema)
    if change=='none':
        x,y,_=load_data(path); assert x.shape==(2,30,32,32) and y.shape==(2,4,32,32)
    else:
        with pytest.raises(ValueError): load_data(path)


def test_chronological_splits_purge_windows_and_crossing_episodes():
    times=np.arange(np.datetime64('2026-08-01'),np.datetime64('2026-08-11'),np.timedelta64(1,'h'))
    info={'times':[str(t)+':00Z' for t in times], 'episodes':[f'group_{i//24}' for i in range(len(times))], 'sha256':'test'}
    split=create_split(info,'2026-08-04T00:00:00Z','2026-08-08T00:00:00Z',24)
    validate_split(info,split)
    assert sum(len(split[k]) for k in ['train','validation','test','excluded'])==len(times)
    split['validation'].append(split['train'][0])
    with pytest.raises(ValueError): validate_split(info,split)
