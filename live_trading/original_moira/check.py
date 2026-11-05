"""Offline preflight. No data collection, credential read or inference."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--framework-root', type=Path, help='Existing clean checkout of the pinned native commit')
    parser.add_argument('--sources-only', action='store_true', help='Verify this export without importing the native dependency')
    args = parser.parse_args()
    if args.framework_root: os.environ['PAIR_TRADING_FIX_ROOT'] = str(args.framework_root.resolve())
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1]))
    api = importlib.import_module('live_trading.'+here.name+'.api')
    result = api.verify_sources() if args.sources_only else api.check_native()
    print(json.dumps({'status':'verified', 'new_model_calls':0, **result}))


if __name__ == '__main__': main()
