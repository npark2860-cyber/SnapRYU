"""Read bounded NVNT diagnostics; never run a game or infer capacity from frees."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def analyze(path):
    data = path.read_bytes()
    transactions = {}
    for line_number, line in enumerate(data.decode('utf-8', 'replace').splitlines(), 1):
        if 'NVNT tx=' not in line:
            continue
        fields = dict(re.findall(r'(\w+)=([^\s;]+)', line.split('NVNT ', 1)[1]))
        tx = fields.get('tx')
        if not tx:
            continue
        row = transactions.setdefault(tx, {'events': [], 'samples': [], 'headers': []})
        fields['line'] = line_number
        if 'op' in fields:
            row['events'].append(fields)
        elif 'sample' in fields:
            row['samples'].append(fields)
        else:
            row['headers'].append(fields)
    for row in transactions.values():
        submission = next((h for h in row['headers'] if h.get('trigger') == 'queue_submit_part'), None)
        row['submission_failure'] = submission
        # History is cross-thread context. Only the required-stage ring establishes
        # the exact failing required operation; duplicates are not extra calls.
        stages = [e for e in row['events'] if e.get('scope') == 'required'
                  and e.get('site') == 'pool_shadow_allocate'
                  and e.get('op') in {'create_buffer', 'allocate', 'bind_buffer',
                                      'map', 'local_type_reject'}]
        unique = {(e.get('ns'), e.get('attempt'), e.get('op'), e.get('result')): e
                  for e in stages}
        failures = sorted((e for e in unique.values() if e.get('result') != '0'),
                          key=lambda e: int(e.get('ns', '0')))
        row['last_recorded_required_failure'] = failures[-1] if failures else None
        row['required_stages'] = sorted(unique.values(), key=lambda e: int(e.get('ns', '0')))
        complete = any('terminal' in h for h in row['headers']) and any('required_total' in h for h in row['headers'])
        missing = [h for h in row['headers'] if h.get('required_omitted', '0') != '0']
        row['stage_evidence'] = 'RECORDED' if complete and failures and not missing else 'UNKNOWN'
        if submission:
            row['failure_kind'] = 'QUEUE_SUBMISSION'
            row['stage_evidence'] = 'RECORDED' if complete else 'UNKNOWN'
        else:
            row['failure_kind'] = 'REQUIRED_BUFFER'
        losses = any(h.get(k, '0') != '0' for h in row['headers']
                     for k in ('contention_drops', 'owner_table_drops'))
        # Even a complete recent window is not an exhaustive live-object history.
        row['ownership_limit'] = 'UNKNOWN_AFTER_DROPS' if losses else 'BOUNDED_NATIVE_WINDOW_ONLY'
        row['exclusive_cause_of_capacity_failure'] = 'UNKNOWN'
    return {'log': str(path.resolve()), 'sha256': hashlib.sha256(data).hexdigest(),
            'transactions': transactions,
            'limits': ['Zero timestamps/generation and UINT32_MAX type/heap mean unknown.',
                       'Sequential snapshot begin/end bounds do not make OS and Vulkan samples atomic.',
                       'Retirement and completed-free bytes do not reserve usable memory.',
                       'No VMA/driver-private per-object attribution is inferred from native events.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(analyze(args.log), indent=2) + '\n'
    if args.output:
        args.output.write_text(result, encoding='utf-8')
    else:
        print(result, end='')
