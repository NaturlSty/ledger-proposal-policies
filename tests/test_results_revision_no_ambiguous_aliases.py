import ast
from pathlib import Path


def test_results_revision_analysis_does_not_reference_ambiguous_metric_aliases():
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for folder in (root / "src" / "eval", root / "src" / "viz",
                   root / "src" / "experiments"):
        for path in folder.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value in {
                    "success_rate", "fork_rate", "fork_event_incidence"
                }:
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}:{node.value}")
    assert not offenders, "ambiguous v1 metric aliases in revision analysis:\n" + "\n".join(offenders)
