from georeset_common.dispatch.config import Config, Pool, WorkItem, load, work_items
from georeset_common.dispatch.policy import Limits

TOML = """
name = "tr"
pending = "echo []"
job = "bash job.sh"
ready = "test -d src"
minutes = 45
limits = {per_site = 3, items_per_job = 1}

[[sites]]
site = "nancy"
cluster = "gres"
gpu_model = "L40S"
memory_gb = 48

[[sites]]
site = "rennes"
cluster = "abacus"
gpu_model = "V100"
memory_gb = 32
bf16 = false
queue = "besteffort"
"""


def test_load_reads_every_field(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(TOML, encoding="utf-8")
    assert load(path) == Config(
        name="tr",
        pending="echo []",
        job="bash job.sh",
        ready="test -d src",
        pools=(
            Pool("nancy", "gres", "L40S", 48),
            Pool("rennes", "abacus", "V100", 32, bf16=False, besteffort=True),
        ),
        limits=Limits(per_site=3, items_per_job=1),
        minutes=45,
    )


def test_load_defaults_limits_and_minutes(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('name = "a"\npending = "p"\njob = "j"\nready = "r"\nsites = []\n', encoding="utf-8")
    config = load(path)
    assert (config.limits, config.minutes) == (Limits(), 60)


def test_sites_are_distinct_and_sorted():
    pools = (Pool("rennes", "a", "g", 1), Pool("nancy", "b", "g", 1), Pool("nancy", "c", "g", 1))
    assert Config("n", "p", "j", "r", pools).sites == ["nancy", "rennes"]


def test_work_items_parse_in_order_with_defaults():
    text = '[{"key": "a", "memory_gb": 16, "remaining": 3}, {"key": "b", "memory_gb": 8, "remaining": 0,'
    text += ' "fp16_ok": true, "exclusive": true, "env": {"MODEL": "m"}, "done": 4}]'
    assert work_items(text) == [
        WorkItem("a", 16, 3),
        WorkItem("b", 8, 0, fp16_ok=True, exclusive=True, env={"MODEL": "m"}, done=4),
    ]
    assert work_items(text)[0].done is None
