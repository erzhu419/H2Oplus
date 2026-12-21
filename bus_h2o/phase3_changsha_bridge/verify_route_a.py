"""Run both test suites in separate interpreters with private temporary outputs."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from bus_h2o.route_a.pilot_1a_runner import resolve_sumo_root
from bus_h2o.route_a.planned_comparators import _calibration_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / '.cache'
SUITES = (
    ('--ignore=bus_h2o/phase3_changsha_bridge/.cache',
     'bus_h2o/route_a_control_screen/test_control_screen.py', 'bus_h2o/phase3_changsha_bridge/'),
    ('bus_h2o/route_a/',),
)
# The default remains the full suite. These tests start native SUMO even when
# the study diagnostics are already on disk.
LIVE_TESTS = (
    'test_live_serial_exchange_and_close_tick', 'test_live_passenger_reconciliation',
    'test_paired_continuation', 'test_clean_shock_prefixes_and_speed_restore',
    'test_pilot_cli_custom_table_and_mask', 'test_zero_future_prefix_dependence',
    'test_fail_closed_and_exact_release', 'test_real_libsumo_arms_and_reconciliation',
)


@contextmanager
def route_fixtures():
    """Give Route A a private package root and link only its read-only inputs."""
    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE, prefix='route-a-') as tmp:
        source = ROOT / 'bus_h2o'
        private = Path(tmp) / 'bus_h2o'
        # The writer binds OUTPUT_DIR at import time relative to the resolved
        # package path. A symlink to route_a would still write into the checkout.
        shutil.copytree(source / 'route_a', private / 'route_a',
                        ignore=shutil.ignore_patterns('__pycache__'))
        for name in ('training_scenarios_v6', 'sumo_env/initialize_obj',
                     'datasets_v7/formal_v2_behavior', 'datasets_v7/formal_v2_zero',
                     'datasets_v7/formal_v2_full/combined_matrix_manifest.json',
                     'datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5',
                     'datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5.summary.json'):
            target = source / name
            if not target.exists():
                target = (resolve_sumo_root() / 'online_control/initialize_obj'
                          if name == 'sumo_env/initialize_obj' else _calibration_path().parent / name)
            link = private / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target.resolve(strict=True))
        yield Path(tmp)


def _command(index, no_sumo=False):
    command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *SUITES[index - 1]]
    if no_sumo and index == 2:
        command.extend(['-k', 'not (' + ' or '.join(LIVE_TESTS) + ')'])
    return command


def suite_record(index, path, no_sumo=False):
    """Derive counts and the digest from the same bytes, including on report rebuild."""
    log = path.read_bytes()
    summary = log.decode().strip().split('\n')[-1]
    passed = re.search(r'\b(\d+) passed\b', summary)
    excluded = re.findall(r'\b(\d+) deselected\b', summary)
    if (not passed or not int(passed[1])
            or re.search(r'\d+ (?:failed|skipped|xfailed|xpassed|errors?)\b', summary)
            or excluded != (['15'] if no_sumo and index == 2 else [])):
        raise ValueError('unexpected pytest outcomes or exclusions')
    return dict(argv=_command(index, no_sumo), libsumo=index == 2, passed=int(passed[1]), failed=0,
                deselected=int(excluded[0]) if excluded else 0,
                log_sha256=sha256(log).hexdigest(), summary=summary)


def run_suite(index, no_sumo=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT))
    env.pop('PYTEST_ADDOPTS', None)
    env.pop('LIBSUMO_AS_TRACI', None)
    if index == 2:
        env['LIBSUMO_AS_TRACI'] = '1'
    path = CACHE / f'pass{index}.log'
    workspace = route_fixtures() if index == 2 else nullcontext(ROOT)
    with workspace as cwd, TemporaryDirectory(dir=CACHE, prefix='pytest-') as tmp, path.open('w') as dest:
        env['TMPDIR'] = tmp
        proc = subprocess.run(_command(index, no_sumo), cwd=cwd, env=env, stdout=dest,
                              stderr=subprocess.STDOUT)
    print(path.read_text(), flush=True)
    proc.check_returncode()
    return suite_record(index, path, no_sumo)


def main():
    CACHE.mkdir(exist_ok=True)
    no_sumo = os.environ.get('ROUTE_A_NO_SUMO') == '1'
    results = [run_suite(1), run_suite(2, no_sumo)]
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT, check=True)
    evidence = dict(passes=results, diff_check=True, no_sumo=no_sumo)
    (CACHE / 'tests.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    main()
