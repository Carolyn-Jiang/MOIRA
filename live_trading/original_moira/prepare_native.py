"""Prepare or verify the pinned native framework for the live agent."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from .live_testing.native_source import NATIVE_SHA, configured_native_root
else:
    from live_testing.native_source import NATIVE_SHA, configured_native_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', help='Git URL or local mirror of the pinned native framework')
    parser.add_argument('--destination', type=Path, help='Checkout to prepare or verify')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    destination = (args.destination or configured_native_root()).resolve()
    lock = json.loads((here / 'native-framework.lock.json').read_text())
    if lock.get('commit') != NATIVE_SHA:
        raise RuntimeError('The native framework lock does not match the expected commit')

    if not destination.exists():
        if not args.repository:
            parser.error('Supply --repository to create a checkout, or --destination for an existing one')
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', '--', args.repository, str(destination)], check=True)
        subprocess.run(['git', '-C', str(destination), 'checkout', '--detach', NATIVE_SHA], check=True)

    # A separate process keeps the paper and live framework imports isolated.
    subprocess.run([sys.executable, '-B', str(here / 'check.py'),
                    '--framework-root', str(destination)], check=True)


if __name__ == '__main__':
    main()
