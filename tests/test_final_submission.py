from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_final_submission import REPORT, SLIDES, build


def test_final_submission_includes_report_slides_and_runnable_code(tmp_path):
    root=tmp_path/'source'
    for name in ['paper','presentation','src/weather550']:
        (root/name).mkdir(parents=True,exist_ok=True)
    (root/'README.md').write_text('Run the code using the setup commands.\n')
    (root/'LICENSE.txt').write_text('Test packaging fixture\n')
    (root/'src/weather550/cli.py').write_text('# Packaging fixture\n')
    (root/REPORT).write_bytes(b'%PDF-1.7\n% Packaging fixture only\n')
    with zipfile.ZipFile(root/SLIDES,'w') as deck:
        deck.writestr('ppt/presentation.xml','<presentation/>')
    output=build(tmp_path/'Group14_FinalProject.zip',root=root)
    prefix='Group14_FinalProject/'
    with zipfile.ZipFile(output) as bundle:
        names=bundle.namelist()
        for name in [REPORT,SLIDES,'README.md','LICENSE.txt','src/weather550/cli.py',
                     'SUBMISSION_FILES.sha256']:
            assert prefix+name in names
        assert bundle.read(prefix+REPORT).startswith(b'%PDF-')
        assert not any('/team_models/' in name or '/data/' in name for name in names)
        assert not any(name.endswith(('.pt','.npz','.pyc','.log')) for name in names)
