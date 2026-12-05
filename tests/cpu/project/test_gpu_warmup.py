"""A timed run starts on warm GPUs (ProjectRunner._warm): a power-capped GPU clocks lower as it heats, so a run on a
GPU that cooled while the search waited was 1.3 to 2.2 % faster than the same run warm (an A100 80GB PCIe: 42 -> 65 C
and 0.8996 s per update cold, 63 -> 69 C and 0.9144 s in the next run), and one such run as the doctor's repeat made
the measured noise 1.28 % on a node whose repeats agreed within 0.1 %. GPUs cooler than at the end of the recent runs
are warmed until their temperature stops rising."""
import shutil
from pathlib import Path

import yaml

from infrarsi.project import Project, ProjectRunner
from infrarsi.project import executor as ex
from infrarsi.project.runner import coolest

TOY = Path(__file__).resolve().parents[3] / 'examples' / 'toy_cpu'
NO_TEMP = '0, GPU-a, 3, 0, Enabled, 0\n__apps__\n'            # an older nvidia-smi answer: no temperature column


def smi(temp):
    return f'0, GPU-a, 3, 0, Enabled, 0, {temp}\n__apps__\n'


class Thermal(ex.LocalExecutor):
    """The local executor whose GPU warms by `step` degrees at every look while a job runs, up to `cap`."""

    def __init__(self, start, step=0, cap=70):
        super().__init__()
        self.temp, self.step, self.cap, self.looks = start, step, cap, 0

    def on_hosts(self, cmd, timeout_s=20, login=False):
        self.looks += 1
        out = smi(self.temp)
        self.temp = min(self.cap, self.temp + self.step)
        return [out]


def _toy(tmp_path, monkeypatch):
    monkeypatch.setenv('TOY_TIME_SCALE', '0.004')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.delenv('INFRARSI_NO_WARMUP', raising=False)
    d = tmp_path / 'toy'
    shutil.copytree(TOY, d, ignore=shutil.ignore_patterns('.infrarsi', '__pycache__'))
    doc = yaml.safe_load((d / 'infrarsi.yaml').read_text(encoding='utf-8'))
    doc['workload'] = {'steps': 6, 'window': [3, 6], 'invariants': {'global_batch': 'micro_batch_size * grad_accum'}}
    doc['checkpoint']['save_at'] = 3
    (d / 'infrarsi.yaml').write_text(yaml.safe_dump(doc), encoding='utf-8')
    return Project.load(d)


def _runner(proj, tmp_path, executor, logs=None):
    r = ProjectRunner(proj, out_dir=tmp_path / 'att', executor=executor, log=(logs.append if logs is not None else
                                                                              lambda m: None))
    r.warm_poll_s = 0.0
    return r


def test_parse_smi_reads_the_temperature_and_older_answers_have_none():
    assert ex.parse_smi(smi(61))['gpus'][0]['temp'] == 61.0
    assert ex.parse_smi(NO_TEMP)['gpus'][0]['temp'] is None
    assert ex.parse_smi('0, GPU-a, 3, 0, Enabled, 0, [N/A]\n__apps__\n')['gpus'][0]['temp'] is None
    assert coolest([ex.parse_smi(smi(61)), None, ex.parse_smi(smi(58))]) == 58.0 and coolest(None) is None


def test_a_gpu_cooler_than_the_recent_runs_is_warmed_until_its_temperature_is_flat(tmp_path, monkeypatch):
    proj = _toy(tmp_path, monkeypatch)
    logs = []
    r = _runner(proj, tmp_path, Thermal(45, step=5, cap=70), logs)
    clock = iter(range(0, 100000, 10))                            # every look is 10 s later
    r.clock = lambda: float(next(clock))
    r.hot = [66.0, 67.0, 66.0]                                    # the recent runs ended at 66 C: 45 C is cold
    rec = r.run(None, proj.reference_config(), None, 'screen', 'r', candidate_id='c3')
    w = rec['evidence']['warmup']
    assert w['warm'] and w['temp_before_c'] == 45.0 and w['recent_end_c'] == 66.0
    assert w['temp_after_c'] == 70.0                              # not the recent runs' end temperature: flat
    assert w['passes'] >= 1 and w['before'] == 'screen'
    ups = [a for a in r.attempts if a['purpose'] == 'warmup']
    assert len(ups) == w['passes'] and all(a['candidate_id'] == 'c3-warmup' for a in ups)
    assert r.attempts[-1]['purpose'] == 'screen' and rec['valid']
    assert rec['cost']['gpu_seconds'] >= w['gpu_seconds'] > 0 and rec['phases']['warmup'] > 0   # charged to the run
    assert any('warming them up first' in m for m in logs) and any('warm-up done' in m for m in logs)


def test_warm_gpus_unreadable_temperatures_probes_and_the_switch_start_at_once(tmp_path, monkeypatch):
    proj = _toy(tmp_path, monkeypatch)
    r = _runner(proj, tmp_path, Thermal(65))
    r.hot = [66.0]                                                # within the 2 C slack: warm
    assert 'warmup' not in r.run(None, proj.reference_config(), None, 'screen', 'r', candidate_id='c1')['evidence']
    r = _runner(proj, tmp_path, Thermal(None))                   # nvidia-smi reports no temperature
    r.executor.on_hosts = lambda cmd, timeout_s=20, login=False: [NO_TEMP]
    assert 'warmup' not in r.run(None, proj.reference_config(), None, 'screen', 'r', candidate_id='c2')['evidence']
    r = _runner(proj, tmp_path, Thermal(40))
    r.hot = [66.0]
    rec = r.run(None, proj.reference_config(), None, 'probe', 'r', candidate_id='c3', stop_after=3)
    assert 'warmup' not in rec['evidence']                        # a probe's few updates are not compared
    monkeypatch.setenv('INFRARSI_NO_WARMUP', '1')
    assert 'warmup' not in r.run(None, proj.reference_config(), None, 'screen', 'r', candidate_id='c4')['evidence']
    assert not [a for a in r.attempts if a['purpose'] == 'warmup']


def test_a_full_timed_run_records_how_warm_it_left_the_gpus(tmp_path, monkeypatch):
    proj = _toy(tmp_path, monkeypatch)
    r = _runner(proj, tmp_path, Thermal(66))
    r.warm_min_s = r.warm_plateau_s = 0.0                         # no recent run: warm once the temperature is flat
    r.run(None, proj.reference_config(), None, 'reference', 'r', candidate_id='c0')
    assert r.hot == [66.0]
    r.run(None, proj.reference_config(), None, 'probe', 'r', candidate_id='c1', stop_after=3)
    assert r.hot == [66.0]                                        # a probe is not a timed run's end


def test_with_no_recent_run_warming_ends_when_the_temperature_stops_rising(tmp_path, monkeypatch):
    proj = _toy(tmp_path, monkeypatch)
    r = _runner(proj, tmp_path, Thermal(40, step=4, cap=68))
    clock = iter(range(0, 100000, 10))                            # every look is 10 s later
    r.clock = lambda: float(next(clock))
    rec = r.run(None, proj.reference_config(), None, 'reference', 'r', candidate_id='c0')
    w = rec['evidence']['warmup']
    assert w['warm'] and w['recent_end_c'] is None and w['temp_after_c'] == 68.0   # flat at its plateau


def test_warming_is_bounded_when_the_temperature_never_settles(tmp_path, monkeypatch):
    proj = _toy(tmp_path, monkeypatch)
    logs = []
    r = _runner(proj, tmp_path, Thermal(40, step=2, cap=1000), logs)   # still rising (a bad sensor, a hot room)
    r.hot = [70.0]
    clock = iter(range(0, 100000, 30))
    r.clock = lambda: float(next(clock))
    rec = r.run(None, proj.reference_config(), None, 'screen', 'r', candidate_id='c1')
    w = rec['evidence']['warmup']
    assert not w['warm'] and w['seconds'] >= r.warm_max_s and rec['valid']   # stopped by the bound
    assert any('ended before the temperature was flat' in m for m in logs)
