"""Package the committed repository with duplicate report, slides and README outside it."""
import argparse
from copy import copy
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPORT='paper/ProjectPaper.pdf'
SLIDES='presentation/Massive Data Mining Final Presentation.pptx'
REPO_FOLDER='Weather-Forecasting-550-final-project-/'


def build(output,root=ROOT,ref='HEAD'):
    root=Path(root).resolve();output=Path(output).resolve()
    archive=subprocess.check_output(['git','-C',str(root),'archive','--format=zip',ref])
    tracked=subprocess.check_output(['git','-C',str(root),'ls-tree','-r','--name-only','-z',ref])
    names={name.decode('utf-8') for name in tracked.split(b'\0') if name}
    records={}
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(BytesIO(archive)) as repo,zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as bundle:
        files={name for name in repo.namelist() if not name.endswith('/')}
        if files!=names:raise ValueError('Git archive does not match the complete repository tree')
        if not repo.read(REPORT).startswith(b'%PDF-'):raise ValueError('Final report must be a PDF')
        with zipfile.ZipFile(BytesIO(repo.read(SLIDES))) as deck:
            if deck.testzip() is not None or 'ppt/presentation.xml' not in deck.namelist():
                raise ValueError('Final slides must be a valid PPTX')
        for name in sorted(files):
            info=copy(repo.getinfo(name));info.filename=REPO_FOLDER+name
            data=repo.read(name);bundle.writestr(info,data)
            records[REPO_FOLDER+name]=hashlib.sha256(data).hexdigest()
        for source,target in [('README.md','README.md'),(REPORT,Path(REPORT).name),(SLIDES,Path(SLIDES).name)]:
            data=repo.read(source);bundle.writestr(target,data)
            records[target]=hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(output) as bundle:
        if bundle.testzip() is not None:raise ValueError('Final ZIP integrity check failed')
        for name,digest in records.items():
            if hashlib.sha256(bundle.read(name)).hexdigest()!=digest:
                raise ValueError('Final ZIP checksum mismatch: '+name)
    print(f'{output}\n{len(records)} files; {output.stat().st_size:,} bytes; repository ref {ref}')
    return output


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/Group14_FinalProject.zip')
    parser.add_argument('--ref',default='HEAD',help='Committed Git snapshot to package (default: HEAD)')
    args=parser.parse_args();build(args.output,ref=args.ref)


if __name__=='__main__':main()
