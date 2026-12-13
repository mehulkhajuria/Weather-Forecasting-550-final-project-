from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_code_submission import ROOT,build,source_files


def test_code_package_contains_all_team_paths_and_no_run_artifacts(tmp_path):
    archive=tmp_path/'code.zip';build(archive)
    with zipfile.ZipFile(archive) as bundle:
        names=bundle.namelist()
        for suffix in ['LICENSE.txt','scripts/prepare_inputs.py','scripts/check_alignment.py',
                       'scripts/comparison_experiments.py','src/weather550/collect.py','tests/test_study.py',
                       'docs/readme/banner.png','docs/readme/example_sample.png','docs/readme/dataset_counts.png',
                       'docs/readme/dataset_pipeline.png','docs/readme/model_comparison.png','docs/readme/source_notes.json',
                       'docs/readme/fonts/BarlowCondensed-SemiBold.ttf','docs/readme/fonts/OFL.txt']:
            assert 'CS550_Group14_Code/'+suffix in names
        assert not any(name.endswith(('.pt','.npz','.log','.pyc','.pdf','.pptx')) for name in names)
        assert not any('/paper/' in name or '/presentation/' in name or '/.git/' in name for name in names)
        assert not any('/team_models/' in name for name in names)
        assert not any(name.endswith('RAW_ALIGNMENT_VERIFICATION.json') for name in names)
