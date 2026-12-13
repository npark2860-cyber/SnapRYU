"""Thin wrapper around build_turnip.py for the Turnip F2R candidate."""
import sys
from build_turnip import run_stage

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python tools/build_turnip_f2r.py <prepare|control|build>')
    run_stage('f2r', sys.argv[1])
