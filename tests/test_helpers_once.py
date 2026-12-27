"""Percentile, hardware, and git helpers exist once in this package."""

from pathlib import Path

_ROOT = Path(__file__).parents[1] / "src" / "asrbench"
#: Files that may start a process. identity.py asks git and the GPU; the
#: lane-engine adapter runs its engine. Neither may ask git.
_SPAWNERS = {"identity.py", "lane_engine.py"}


def test_the_three_helpers_are_defined_once() -> None:
    texts = {
        path: path.read_text(encoding="utf-8") for path in _ROOT.rglob("*.py")
    }
    joined = "\n".join(texts.values())
    assert joined.count("def percentile(") == 1
    assert joined.count("def collect_hardware(") == 1
    assert joined.count("def git_commit(") == 1
    for path, text in texts.items():
        if path.name not in _SPAWNERS:
            assert "subprocess" not in text
        if path.name != "identity.py":
            assert "rev-parse" not in text
        if path.name != "percentile.py":
            assert "ordered[lower] +" not in text
