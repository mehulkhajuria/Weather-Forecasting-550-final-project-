"""Package Group 14's supplied final report, slides, and runnable source code."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from build_code_submission import ROOT, source_files

REPORT='paper/ProjectPaper.pdf'
SLIDES='presentation/Massive Data Mining Final Presentation.pptx'


def build(output,root=ROOT):
    root=Path(root).resolve();output=Path(output).resolve()
    report=root/REPORT;slides=root/SLIDES
    if not report.read_bytes().startswith(b'%PDF-'):
        raise ValueError('Final report must be a PDF')
    with zipfile.ZipFile(slides) as deck:
        if deck.testzip() is not None or 'ppt/presentation.xml' not in deck.namelist():
            raise ValueError('Final slides must be a valid PPTX')
    paths=sorted(set(source_files(root)+[report,slides]))
    records={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if any(name.startswith(('data/','team_models/')) for name in records):
        raise ValueError('Dataset or stale trainer directory included')
    prefix='Group14_FinalProject/'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as bundle:
        for name in records:bundle.write(root/name,prefix+name)
        bundle.writestr(prefix+'SUBMISSION_FILES.sha256',
                        ''.join(f'{digest}  {name}\n' for name,digest in records.items()))
    with zipfile.ZipFile(output) as bundle:
        if bundle.testzip() is not None:raise ValueError('Final ZIP integrity check failed')
        for name,digest in records.items():
            if hashlib.sha256(bundle.read(prefix+name)).hexdigest()!=digest:
                raise ValueError('Final ZIP checksum mismatch: '+name)
    print(f'{output}\n{len(records)+1} files; {output.stat().st_size:,} bytes')
    return output


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/Group14_FinalProject.zip')
    args=parser.parse_args();build(args.output)


if __name__=='__main__':main()
