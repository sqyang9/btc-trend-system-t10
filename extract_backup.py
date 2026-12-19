"""Restore verified files from the self-contained strategy archive into a new directory."""
import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

def relative(name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Unsafe path: {name}')
    return path

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--market-only', action='store_true')
    args = cli.parse_args()
    with tarfile.open(args.archive, 'r:gz') as archive:
        members = archive.getmembers()
        if len({entry.name for entry in members}) != len(members) or not all(m.isfile() for m in members):
            raise ValueError('Unexpected member types or duplicate paths')
        index = json.load(archive.extractfile('index.json'))
        contents = {}
        for name, desc in index['releases'].items():
            if not args.market_only:
                for filename, digest in desc.get('files', {}).items():
                    if not re.fullmatch('[0-9a-f]{64}', digest):
                        raise ValueError('Invalid digest')
                    contents[relative(name) / relative(filename)] = ('objects/' + digest, digest)
        market = Path('market/btc_usdt_swap_5m.csv')
        contents[market] = (market.as_posix(), index['market']['sha256'])
        args.destination.mkdir(parents=True, exist_ok=False)
        checked = {}
        for file, (member, claimed) in contents.items():
            if member not in checked:
                data = archive.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != claimed:
                    raise ValueError(f'Digest mismatch: {member}')
                checked[member] = data
            target = args.destination / file
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as handle:
                handle.write(checked[member])
        print(f'Restored {len(contents)} verified files')

if __name__ == '__main__':
    main()
