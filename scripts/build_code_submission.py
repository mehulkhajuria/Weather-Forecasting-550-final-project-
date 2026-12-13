"""Build the code-only class submission; datasets and experiment outputs stay external."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
FOLDERS=['src/weather550','scripts','team_models','tests','.github/workflows']
FILES=['README.md','LICENSE.txt','HOW_TO_TRAIN.md','pyproject.toml','requirements-numerical.txt',
    'requirements-lock-windows-py313.txt','.gitignore','.gitattributes',
    'experiments/comparison_manifest.json','docs/CODE_PROVENANCE.json','docs/PILOT_DATA_VERIFICATION.json',
    'docs/readme/banner.png','docs/readme/example_sample.png','docs/readme/dataset_counts.png',
    'docs/readme/dataset_pipeline.png','docs/readme/model_comparison.png','docs/readme/source_notes.json',
    'docs/readme/fonts/BarlowCondensed-SemiBold.ttf','docs/readme/fonts/OFL.txt']


def source_files(root):
    root=Path(root)
    candidates=[root/name for name in FILES]
    for name in FOLDERS:
        candidates.extend((root/name).rglob('*'))
    allowed={'.py','.ps1','.sh','.sbatch','.json','.md','.toml','.txt','.yml','.yaml','.png','.ttf'}
    return sorted({p for p in candidates if p.is_file() and '__pycache__' not in p.parts
        and (p.suffix in allowed or p.name in ['.gitignore','.gitattributes'])})


def build(output,root=ROOT):
    root=Path(root).resolve();output=Path(output).resolve()
    paths=source_files(root)
    required=['README.md','scripts/run_comparison_local.py','scripts/feature_processing.py',
        'scripts/train_goes_with_raw_numerical.py','team_models/train_numerical_fnn_with_validity.py',
        'scripts/build_delivery.py','scripts/collection_periods.json','tests/test_feature_processing.py',
        'experiments/comparison_manifest.json']
    names={p.relative_to(root).as_posix() for p in paths}
    missing=set(required)-names
    if missing: raise FileNotFoundError(f'Missing submission files: {sorted(missing)}')
    records={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sorted(names)}
    package_root='CS550_Group14_Code'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(names): bundle.write(root/name,package_root+'/'+name)
        bundle.writestr(package_root+'/CODE_FILES.sha256',''.join(f'{digest}  {name}\n' for name,digest in records.items()))
    with zipfile.ZipFile(output) as bundle:
        if bundle.testzip() is not None: raise ValueError('ZIP integrity check failed')
        for name,digest in records.items():
            if hashlib.sha256(bundle.read(package_root+'/'+name)).hexdigest()!=digest:
                raise ValueError('ZIP checksum mismatch: '+name)
    result={'archive':str(output),'files':len(names)+1,'bytes':output.stat().st_size,
        'excluded':['data arrays','weights','logs','caches','virtual environments','.git','paper','presentation',
                    'historical score exports and large raw-alignment verification reports']}
    print(json.dumps(result,indent=2));return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/CS550_Group14_Code.zip')
    args=parser.parse_args();build(args.output)


if __name__=='__main__': main()
