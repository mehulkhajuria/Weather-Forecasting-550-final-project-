from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_final_submission import REPORT, SLIDES, REPO_FOLDER, build


def test_final_submission_matches_repo_with_three_duplicate_files_outside(tmp_path):
    root=tmp_path/'source'
    for name in ['paper','presentation','src/weather550','extra']:
        (root/name).mkdir(parents=True,exist_ok=True)
    (root/'README.md').write_text('Run the code using the setup commands.\n')
    (root/'.gitattributes').write_bytes(b'* text=auto\n*.txt text eol=crlf\n')
    (root/'src/weather550/cli.py').write_text('# Packaging fixture\n')
    (root/'extra/keep.txt').write_text('Include every tracked file, not a whitelist.\n')
    (root/REPORT).write_bytes(b'%PDF-1.7\n% Packaging fixture only\n')
    with zipfile.ZipFile(root/SLIDES,'w') as deck:deck.writestr('ppt/presentation.xml','<presentation/>')
    subprocess.run(['git','init','--quiet',str(root)],check=True)
    subprocess.run(['git','-C',str(root),'add','.'],check=True)
    tree=subprocess.check_output(['git','-C',str(root),'write-tree'],text=True).strip()
    (root/'README.md').write_text('Uncommitted edit\n')
    (root/'untracked.txt').write_text('Do not include\n')
    output=build(tmp_path/'Group14_FinalProject.zip',root=root,ref=tree)
    with zipfile.ZipFile(output) as bundle:
        repo_names={name[len(REPO_FOLDER):] for name in bundle.namelist() if name.startswith(REPO_FOLDER)}
        assert repo_names=={'.gitattributes','README.md','src/weather550/cli.py','extra/keep.txt',REPORT,SLIDES}
        for name in repo_names:
            expected=subprocess.check_output(['git','-C',str(root),'show',tree+':'+name])
            assert bundle.read(REPO_FOLDER+name)==expected
        outside={name for name in bundle.namelist() if not name.startswith(REPO_FOLDER)}
        assert outside=={'README.md',Path(REPORT).name,Path(SLIDES).name}
        for source,target in [('README.md','README.md'),(REPORT,Path(REPORT).name),(SLIDES,Path(SLIDES).name)]:
            assert bundle.read(target)==bundle.read(REPO_FOLDER+source)
        expected=subprocess.check_output(['git','-C',str(root),'show',tree+':README.md'])
        assert bundle.read('README.md')==expected
