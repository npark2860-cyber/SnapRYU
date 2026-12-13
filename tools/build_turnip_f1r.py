"""Thin wrapper around build_turnip.py for the Turnip F1R candidate."""
import sys
from build_turnip import run_stage

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python tools/build_turnip_f1r.py <prepare|control|build>')
    run_stage('f1r', sys.argv[1])
