"""Recreate the recorded team's GeoJSON inputs from the course ZIPs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from zipfile import ZipFile


def restore(args):
    record = json.loads(args.manifest.read_text(encoding='utf-8'))
    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(p)) for p in sorted(args.archives.glob('*.zip'))]
        files = []
        for source in record['sources']:
            name = Path(source['file'].replace('\\', '/')).name
            matches = [(archive, member) for archive in archives for member in archive.infolist()
                       if Path(member.filename).name.removesuffix('(1)') == name
                       and member.file_size == source['bytes']]
            if len(matches) != 1:
                raise ValueError(f'Expected one recorded export for {name}, found {len(matches)}.')
            files.append((name, *matches[0]))
        args.output.mkdir(parents=True, exist_ok=False)
        for name, archive, member in files:
            with archive.open(member) as original, (args.output / name).open('wb') as copy:
                shutil.copyfileobj(original, copy)
            print(f'{member.filename} -> {name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/prepared/manifest.json'))
    parser.add_argument('--archives', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    restore(parser.parse_args())
