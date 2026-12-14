import json
import subprocess
from collections import Counter

from georeset_common.dispatch import oar


def _calls(monkeypatch, reply=""):
    sent = []
    monkeypatch.setattr(oar, "ssh", lambda site, command: sent.append((site, command)) or reply)
    return sent


def test_ssh_returns_stdout_without_bashrc_noise(monkeypatch):
    seen = []

    def fake_run(command, **options):
        seen.append((command, options))
        return subprocess.CompletedProcess([], 0, stdout="bashrc: noise\nkeep\nlast\n", stderr="")

    monkeypatch.setattr(oar.subprocess, "run", fake_run)
    assert oar.ssh("nancy", "true") == "keep\nlast"
    assert seen == [
        (
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "nancy", "true"],
            {"capture_output": True, "text": True, "timeout": 300, "check": False},
        )
    ]


def test_free_gpus_counts_the_oarnodes_output(monkeypatch):
    sent = _calls(monkeypatch, "state: Alive\nproperties: cluster=c, gpu_model=G, drain=NO, maintenance=NO\n")
    assert oar.free_gpus("nancy") == Counter({"c|G": 1})
    assert sent == [("nancy", "oarnodes 2>/dev/null")]


def _oarstat(*jobs):
    return json.dumps({str(job["id"]): job for job in jobs})


def test_parse_jobs_keeps_active_jobs_and_marks_besteffort():
    text = _oarstat(
        {"id": 1, "name": "a", "state": "Running", "types": ["besteffort"]},
        {"id": 2, "name": None, "state": "Waiting"},
        {"id": 3, "name": "c", "state": "Hold", "types": []},
    )
    assert oar.parse_jobs(text) == [
        oar.Job(1, "a", "Running", besteffort=True),
        oar.Job(2, "", "Waiting", besteffort=False),
    ]


def test_parse_jobs_of_no_output_is_empty():
    assert oar.parse_jobs("") == []


def test_user_jobs_reads_oarstat(monkeypatch):
    sent = _calls(monkeypatch, _oarstat({"id": 7, "name": "x", "state": "Running", "types": []}))
    assert oar.user_jobs("rennes") == [oar.Job(7, "x", "Running", besteffort=False)]
    assert sent == [("rennes", "oarstat -u -J 2>/dev/null")]


def test_cancel_runs_oardel(monkeypatch):
    sent = _calls(monkeypatch)
    oar.cancel("nancy", 5)
    assert sent == [("nancy", "oardel 5 >/dev/null 2>&1")]


def test_submit_command_names_logs_queue_walltime_and_quotes_the_environment():
    line = oar.submit_command(
        "tr", "gres", "besteffort", minutes=90, env={"B": "two words", "A": "1"}, command="bash job.sh"
    )
    assert line == (
        "mkdir -p $HOME/jobs && oarsub -n tr -p \"cluster='gres'\" -q besteffort -l gpu=1,walltime=1:30 "
        '-O "$HOME/jobs/tr.%jobid%.out" -E "$HOME/jobs/tr.%jobid%.err" '
        "'A=1 B='\"'\"'two words'\"'\"' bash job.sh'"
    )
    assert oar.submit_command("tr", "gres", "default", minutes=60, env={}, command="j") == (
        "mkdir -p $HOME/jobs && oarsub -n tr -p \"cluster='gres'\" -l gpu=1,walltime=1:00 "
        '-O "$HOME/jobs/tr.%jobid%.out" -E "$HOME/jobs/tr.%jobid%.err" '
        "' j'"
    )


def test_submit_returns_the_oar_job_id_or_none(monkeypatch):
    sent = _calls(monkeypatch, "noise\nOAR_JOB_ID=42\n")
    assert oar.submit("nancy", "oarsub ...") == 42
    assert sent == [("nancy", "oarsub ...")]
    _calls(monkeypatch, "refused")
    assert oar.submit("nancy", "oarsub ...") is None


def test_ready_runs_the_check(monkeypatch):
    sent = _calls(monkeypatch, "ready\n")
    assert oar.ready("nancy", "test -d src")
    assert sent == [("nancy", "test -d src && echo ready")]
    _calls(monkeypatch, "")
    assert not oar.ready("nancy", "test -d src")


def test_usage_reads_the_policy_checker_for_the_site(monkeypatch):
    sent = _calls(monkeypatch, "No jobs flagged")
    assert oar.usage("lyon") == "No jobs flagged"
    assert sent == [("lyon", "usagepolicycheck --sites lyon 2>&1 | tail -1")]
