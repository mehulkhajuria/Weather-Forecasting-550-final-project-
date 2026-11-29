import json
from pathlib import Path
import sys
import numpy as np
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('neuralop')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neuralop.models import FNO
from numerical_runtime import InterleavedNormalizer,NumericalPredictor,interleave,save_predictor
from comparison_plan import first_stage_split,plan_id
from numerical_splits import validate_split
from comparison_experiments import fit_model,completed,receipt,read_inputs
from submit_comparisons import expand_accounting


@pytest.mark.parametrize('channels',[6,36,10])
def test_distinct_input_contract_normalization_and_physical_reload(tmp_path,channels):
    torch.set_num_threads(2)
    values=torch.randn(2,channels//2,32,32)*3+1000;mask=torch.ones_like(values)
    mask[:,:,0,0]=0;values[:,:,0,0]=0
    x=interleave(values,mask);y=interleave(torch.rand(2,2,32,32),torch.ones(2,2,32,32))
    inn,out=InterleavedNormalizer.fit(x),InterleavedNormalizer.fit(y)
    z=inn.transform(x)
    assert torch.equal(z[:,1::2],x[:,1::2]) and torch.all(z[:,0::2,:,0][:,:,0]==0)
    assert torch.isfinite(z).all()
    config={'n_modes':(2,2),'hidden_channels':4,'in_channels':channels,'out_channels':4,'positional_embedding':'grid'}
    model=FNO(**config);original=NumericalPredictor(model,inn,out,{})
    expected=original.predict_interleaved(x,channels)[1]
    path=tmp_path/'model.pt';save_predictor(path,model,inn,out,config,{})
    actual=NumericalPredictor.load(path).predict_interleaved(x,channels)[1]
    torch.testing.assert_close(expected[:,0::2],actual[:,0::2],rtol=0,atol=0)
    assert actual[:,0::2].shape==(2,2,32,32) and torch.isfinite(actual).all()
    with pytest.raises(ValueError): NumericalPredictor.load(path).predict(x)


def test_frozen_folds_are_causal_and_cohort_matched():
    plan=json.loads((Path(__file__).resolve().parents[1]/'experiments/comparison_manifest.json').read_text())
    assert plan['manifest_id']==plan_id(plan)
    source=plan['design']['source'];eligible=[]
    for fold in plan['design']['folds']:
        validate_split(source,fold['split'])
        assert set(fold['split']['train']+fold['split']['validation'])<=set(plan['design']['outer_split']['train'])
        if fold['id']!='fold-3': eligible+=fold['prediction_indices']
    assert len(eligible)==len(set(eligible))==779
    assert sorted(eligible)==plan['design']['second_stage_train']
    assert set(eligible).isdisjoint(plan['design']['warmup_or_oof_boundary_excluded'])
    assert plan['design']['input_channels']=={'satellite':6,'direct':36,'overlay':10}


def test_future_or_same_episode_selection_is_rejected():
    info={'sha256':'fixture','times':[f'2026-08-{i:02d}T00:00:00Z' for i in range(1,25)],
          'episodes':[f'episode-{i//3}' for i in range(24)]}
    with pytest.raises(ValueError): first_stage_split(info,list(range(8)),list(range(9,12)))
    split={'dataset_sha256':'fixture','train':[0,1,2],'validation':[3,4],'test':[5,6],
           'target_availability_embargo_hours':24}
    with pytest.raises(ValueError): validate_split(info,split)


def test_generic_fit_is_cached_without_refitting(tmp_path):
    torch.set_num_threads(2);prepared=tmp_path/'prepare';prepared.mkdir()
    values=np.random.default_rng(1).normal(280,3,(8,3,32,32)).astype('float32')
    goes=interleave(values,np.ones_like(values)).numpy()
    y=interleave(torch.rand(8,2,32,32),torch.ones(8,2,32,32)).numpy()
    np.savez_compressed(prepared/'inputs.npz',goes=goes,y=y)
    (prepared/'source.json').write_text(json.dumps({'sha256':'fixture'}))
    plan={'manifest_id':'fixture','design':{'input_channels':{'satellite':6},'configuration':
        {'epochs':1,'seed':550,'lr':.003,'weight_decay':1e-4,'batch_size':2,'hidden_channels':4,'n_modes':[2,2]}}}
    folder=tmp_path/'satellite';folder.mkdir()
    result=fit_model(plan,tmp_path,folder,'satellite',[0,1,2,3],[4,5],'cpu',{})
    before=(folder/'history.jsonl').stat().st_mtime_ns
    reused=fit_model(plan,tmp_path,folder,'satellite',[0,1,2,3],[4,5],'cpu',{})
    assert result==reused and (folder/'history.jsonl').stat().st_mtime_ns==before
    receipt(folder,plan,[folder/'model.pt'],**result)
    assert completed(folder,plan,verify_hash=True)
    with (folder/'model.pt').open('ab') as stream: stream.write(b'bad')
    with pytest.raises(ValueError): completed(folder,plan,verify_hash=True)


def test_direct_inputs_are_observations_and_overlays_are_predictions(tmp_path):
    prepared=tmp_path/'prepare';prepared.mkdir()
    def paired(channels,value):
        values=torch.full((4,channels,32,32),float(value))
        return interleave(values,torch.ones_like(values)).numpy()
    np.savez_compressed(prepared/'inputs.npz',goes=paired(3,280),numerical=paired(15,5),y=paired(2,99))
    plan={'design':{'dataset_sha256':'fixture','folds':[{'prediction_indices':[i]} for i in range(4)]}}
    for i in range(4):
        folder=tmp_path/f'fold-{i}';folder.mkdir()
        np.savez_compressed(folder/'predictions.npz',indices=[i],source_sha256=np.array('fixture'),
            horizons_hours=[1,3],overlay_interleaved=paired(2,7)[:1])
    direct,y=read_inputs(tmp_path,'direct',plan);overlay,_=read_inputs(tmp_path,'overlay',plan)
    assert direct.shape==(4,36,32,32) and overlay.shape==(4,10,32,32)
    assert (direct[:,:6:2]==280).all() and (direct[:,6::2]==5).all()
    assert (overlay[:,6::2]==7).all() and (y[:,::2]==99).all()
    plan['design']['dataset_sha256']='different'
    with pytest.raises(ValueError,match='source indices'): read_inputs(tmp_path,'overlay',plan)


def test_pending_array_tasks_reconcile_without_resubmission():
    states={'100_[1-3%1]':{'state':'PENDING'},'100_0':{'state':'RUNNING'},
            '200_[0,2-3%1]':{'state':'PENDING'}}
    expanded=expand_accounting(states)
    assert [expanded[f'100_{i}']['state'] for i in range(4)]==['RUNNING','PENDING','PENDING','PENDING']
    assert '200_1' not in expanded and expanded['200_3']['state']=='PENDING'
