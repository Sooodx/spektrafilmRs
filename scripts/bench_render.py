#!/usr/bin/env python3
"""Compare two prebuilt libtest executables on Linux, one process per sample."""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

SUITES = {
    'render': ('render_schedule_benchmark', 'RENDER_CASE'),
    'ols': ('ols_multipartition_benchmark', 'OLS_BENCH_CASE'),
    'auto': ('auto_render_benchmark', 'AUTO_BENCH_CASE'),
}


def run(label, binary, suite, case, threads, **extra):
    test, key = SUITES[suite]
    env = os.environ.copy()
    for name in ('OLS_DUMP_PATH', 'OLS_REF_PATH', 'OLS_COMPARE_F64', 'OLS_F64_REFERENCE'):
        env.pop(name, None)
    env.update(extra, RAYON_NUM_THREADS=str(threads))
    env[key] = case
    # wait4 gives this child alone, unlike getrusage(RUSAGE_CHILDREN). Do not
    # block the child on a full pipe while waiting for its exit.
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen([binary, test, '--ignored', '--nocapture'], env=env,
                              stdout=log, stderr=subprocess.STDOUT) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        output = log.read().decode(errors='replace')
    rows = re.findall(rf'(?m)^(?:test \S+ \.\.\. )?{re.escape(case)} (.+)$', output)
    if proc.returncode or len(rows) != 1:
        raise ValueError(f'{binary}: exit={proc.returncode}, expected one {case} row\n{output}')
    fields = {}
    for token in rows[0].split():
        name, sep, value = token.partition('=')
        if not sep or name in fields:
            raise ValueError(f'invalid result: {rows[0]}')
        fields[name] = value
    if not re.fullmatch('[1-9][0-9]*', fields.get('us', '')) or not re.fullmatch(
            '[0-9a-fA-F]+', fields.get('hash', '')):
        raise ValueError(f'invalid result: {rows[0]}')
    print(label, case, rows[0], f'rss_kib={usage.ru_maxrss}', flush=True)
    return fields, usage.ru_maxrss


def compare(args, case):
    hashes = set()
    samples = {'old': [], 'new': []}

    def sample(label, **extra):
        fields, rss = run(label, getattr(args, label), args.suite, case, args.threads, **extra)
        if 'OLS_F64_REFERENCE' not in extra:
            hashes.add(int(fields['hash'], 16))
            if len(hashes) != 1:
                raise ValueError(f'{case}: output hash mismatch')
        if extra:
            expected = ('dump' if 'OLS_DUMP_PATH' in extra else
                        'f32_vs_f64' if 'OLS_COMPARE_F64' in extra else 'bitwise')
            if fields.get('check') != expected:
                raise ValueError(f'{case}: missing {expected} validation')
        return int(fields['us']), rss

    if args.verify or args.vs_f64:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'reference')
            if args.verify:
                sample('old', OLS_DUMP_PATH=path)
                sample('new', OLS_REF_PATH=path)
            if args.vs_f64:
                sample('new', OLS_DUMP_PATH=path, OLS_F64_REFERENCE='1')
                sample('new', OLS_REF_PATH=path, OLS_COMPARE_F64='1')
    for phase, count in [('warmup', args.warmup), ('measure', args.runs)]:
        for i in range(count):
            print(case, phase, i + 1)
            for label in (('old', 'new') if i % 2 == 0 else ('new', 'old')):
                result = sample(label)
                if phase == 'measure':
                    samples[label].append(result)
    for label, pairs in samples.items():
        times, peaks = zip(*pairs, strict=True)
        print(f'{case} {label} n={len(pairs)} median_us={median(times)} '
              f'median_rss_mib={median(peaks)/1024:.2f} hash={next(iter(hashes)):x}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('suite', choices=SUITES)
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--runs', type=int, default=6)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--verify', action='store_true', help='extra same-precision bitwise check')
    parser.add_argument('--vs-f64', action='store_true', help='extra new win_f32 vs exact f64 check')
    args = parser.parse_args()
    if not sys.platform.startswith('linux') or min(args.runs, args.threads) < 1 or args.warmup < 0:
        parser.error('requires Linux, positive runs/threads and nonnegative warmup')
    if args.vs_f64 and (args.suite != 'ols' or not all(c.startswith('win_f32_') for c in args.cases)):
        parser.error('--vs-f64 requires ols win_f32_* cases')
    print(f'threads={args.threads} warmup={args.warmup} runs={args.runs} suite={args.suite}')
    for label in ('old', 'new'):
        binary = getattr(args, label).resolve(strict=True)
        setattr(args, label, binary)
        digest = hashlib.sha256()
        with binary.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        print(label, binary, 'sha256=' + digest.hexdigest())
    for case in args.cases:
        compare(args, case)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
