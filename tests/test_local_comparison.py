import copy
import json
from pathlib import Path
import sys
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('neuralop')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_comparison_local import check_output,smoke_plan
from comparison_results import reference_directory
from comparison_plan import plan_id
from numerical_splits import validate_split


def frozen():
    return json.loads((ROOT/'experiments/comparison_manifest.json').read_text())


def test_smoke_uses_causal_subsets_without_changing_frozen_design():
    plan=frozen();before=copy.deepcopy(plan)
    y=torch.zeros(len(plan['design']['source']['times']),4,32,32);y[:,1::2]=1
    y[300,0]=2
    smoke=smoke_plan(plan,y)
    assert plan==before and plan_id(plan)==plan['manifest_id']
    assert smoke['design']['configuration']['epochs']==1
    assert smoke['design']['configuration']['hidden_channels']==32
    assert smoke['design']['input_channels']=={'satellite':6,'direct':36,'overlay':10}
    eligible=[]
    for index,fold in enumerate(smoke['design']['folds']):
        validate_split(smoke['design']['source'],fold['split'])
        assert len(fold['split']['train'])<=4 and len(fold['split']['validation'])<=2
        if index<3: eligible+=fold['prediction_indices']
    assert sorted(eligible)==smoke['design']['second_stage_train']
    assert smoke['design']['reference']['job_id'] is None
    assert all('job_id' not in stage for stage in smoke['stages'].values())


def test_historical_directories_and_reference_are_protected(tmp_path):
    plan=frozen()
    for folder in [ROOT/plan['local_root'],tmp_path/'comparison-v1',tmp_path/'job-64567986']:
        with pytest.raises(ValueError): check_output(folder,plan)
    with pytest.raises(ValueError): check_output(tmp_path/'reference/child',plan,tmp_path/'reference')
    assert check_output(tmp_path/'new-smoke',plan)==(tmp_path/'new-smoke').resolve()


def test_reference_override_rejects_missing_or_unrelated_artifacts(tmp_path):
    plan=frozen()
    with pytest.raises(FileNotFoundError,match='--reference-dir'): reference_directory(plan,tmp_path)
    for name in ['model.pt','model.report.json','model.epochs.jsonl','test-predictions.npz']:
        (tmp_path/name).write_text('unrelated',encoding='utf-8')
    with pytest.raises(ValueError,match='checksum differs'): reference_directory(plan,tmp_path)
