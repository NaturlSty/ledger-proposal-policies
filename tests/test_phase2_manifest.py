from src.experiments.manifest import build_manifest, write_manifest


def test_manifest_contains_required_versioned_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest = build_manifest(
        config={"name": "smoke"}, seed=7, n=5, episodes=2, steps=10,
        output_path="results_revision/smoke",
        controller_version="Controller-V1-fixed",
        controller_success_signal="mechanism", cwd=tmp_path,
    )
    required = {
        "git_commit", "timestamp", "config", "seed", "n", "episodes", "steps",
        "metric_version", "controller_version", "controller_success_signal",
        "code_version", "output_path",
    }
    assert set(manifest) == required
    assert manifest["metric_version"] == "2.3"

    path = tmp_path / "results_revision" / "smoke" / "manifest.json"
    write_manifest(
        path, config={"name": "smoke"}, seed=7, n=5, episodes=2, steps=10,
        output_path="results_revision/smoke",
        controller_version="Controller-V1-fixed",
        controller_success_signal="mechanism", cwd=tmp_path,
    )
    assert path.exists()


def test_manifest_rejects_legacy_results_path(tmp_path):
    try:
        write_manifest(
            tmp_path / "results" / "manifest.json", config={}, seed=0, n=5,
            episodes=1, steps=1, output_path="results/x",
            controller_version="Controller-V1-fixed",
            controller_success_signal="mechanism", cwd=tmp_path,
        )
    except ValueError as exc:
        assert "results_revision" in str(exc)
    else:
        raise AssertionError("legacy output path should be rejected")
