"""Explicitly fetch the pinned public native dependency; never starts trading."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, help='New checkout location; existing directories are verified, never reset')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    destination = (args.destination or here/'frameworks/pair-trading-fix').resolve()
    lock = json.loads((here/'native-framework.lock.json').read_text())
    repository = 'https://github.com/Carolyn-Jiang/pair-trading-fix.git'
    commit = 'c856a3cf5102284d8e84cffdc72d527356b1e9be'
    if lock.get('repository') != repository or lock.get('commit') != commit:
        raise RuntimeError('The recorded native dependency differs from the exported pin')
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git','clone','--no-checkout',repository,str(destination)], check=True)
        subprocess.run(['git','-C',str(destination),'checkout','--detach',commit], check=True)
    environment = {**os.environ, 'PAIR_TRADING_FIX_ROOT':str(destination)}
    # A separate process prevents the paper experiment's top-level llm/utils
    # imports from contaminating native-source verification.
    subprocess.run([sys.executable,'-B',str(here/'check.py'),'--framework-root',str(destination)],
        env=environment, check=True)


if __name__ == '__main__': main()
