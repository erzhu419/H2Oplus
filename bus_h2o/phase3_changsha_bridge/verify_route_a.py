"""Run both unmodified test suites in separate interpreters in this worktree."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from bus_h2o.route_a.pilot_1a_runner import resolve_sumo_root
from bus_h2o.route_a.planned_comparators import _calibration_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / '.cache'
SUITES = (
    ('bus_h2o/route_a_control_screen/test_control_screen.py', 'bus_h2o/phase3_changsha_bridge/'),
    ('bus_h2o/route_a/',),
)


@contextmanager
def route_fixtures():
    """Supply absent local inputs and isolate the test's generated sidecar."""
    datasets = ROOT / 'bus_h2o/datasets_v7'
    source = Path('formal_v2_full/transit_smdp_v7_formal_v2.h5')
    with TemporaryDirectory(prefix='track3-sidecar-') as tmp, ExitStack() as stack:
        links = {
            datasets / source: _calibration_path().parent / 'datasets_v7' / source,
            ROOT / 'bus_h2o/sumo_env/initialize_obj': resolve_sumo_root() / 'online_control/initialize_obj',
        }
        for link, target in links.items():
            if not link.exists():
                link.symlink_to(target.resolve(strict=True))
                stack.callback(link.unlink)
        output = datasets / 'route_a_clean_210'
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite existing test output {output}')
        output.symlink_to(tmp)
        stack.callback(output.unlink)
        yield


def run_suite(index):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='.')
    env.pop('LIBSUMO_AS_TRACI', None)
    if index == 2:
        env['LIBSUMO_AS_TRACI'] = '1'
    args = [sys.executable, '-m', 'pytest', '-q', *SUITES[index - 1]]
    path = CACHE / f'pass{index}.log'
    with path.open('w') as dest:
        proc = subprocess.run(args, cwd=ROOT, env=env, stdout=dest, stderr=subprocess.STDOUT)
    log = path.read_text()
    print(log, flush=True)
    proc.check_returncode()
    passed = re.search(r'\b(\d+) passed\b', log.splitlines()[-1])
    if not passed or re.search(r'\d+ (?:failed|skipped|xfailed|xpassed|deselected|errors?)\b',
                               log.splitlines()[-1]):
        raise RuntimeError('expected every test to pass')
    return dict(argv=args, libsumo=index == 2, passed=int(passed[1]), failed=0,
                log_sha256=sha256(path.read_bytes()).hexdigest(), summary=log.splitlines()[-1])


def main():
    CACHE.mkdir(exist_ok=True)
    results = [run_suite(1)]
    with route_fixtures():
        results.append(run_suite(2))
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT, check=True)
    (CACHE / 'tests.json').write_text(json.dumps(dict(passes=results, diff_check=True), indent=2) + '\n')


if __name__ == '__main__':
    main()
