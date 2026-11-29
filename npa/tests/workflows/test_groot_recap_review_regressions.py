"""Regressions for RECAP adapter reloads and workflow download containment."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from npa.workbench.groot import recap_value
from npa.workflows import groot_n15_offline as offline
from npa.workflows import groot_n15_recap as recap


@pytest.mark.parametrize(
    "relative",
    [
        "/escaped.txt",
        "nested//file.txt",
        "./file.txt",
        "../file.txt",
        "nested/../file.txt",
        "nested\\file.txt",
    ],
)
def test_directory_download_refuses_noncanonical_keys(tmp_path, relative):
    class Client:
        def list_objects_v2(self, **_request):
            return {"Contents": [{"Key": "prefix/" + relative}]}

        def download_file(self, *_arguments):
            pytest.fail("unsafe key reached the downloader")

    store = object.__new__(offline.S3Store)
    store.client = Client()
    with pytest.raises(offline.WorkflowArtifactError, match="unsafe"):
        store.get_directory("s3://synthetic-bucket/prefix", tmp_path / "download")


def test_directory_download_refuses_existing_symlink_escape(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    destination = tmp_path / "download"
    destination.mkdir()
    (destination / "linked").symlink_to(outside, target_is_directory=True)

    class Client:
        def list_objects_v2(self, **_request):
            return {"Contents": [{"Key": "prefix/linked/file.txt"}]}

        def download_file(self, *_arguments):
            pytest.fail("symlink escape reached the downloader")

    store = object.__new__(offline.S3Store)
    store.client = Client()
    with pytest.raises(offline.WorkflowArtifactError, match="unsafe"):
        store.get_directory("s3://synthetic-bucket/prefix", destination)
    assert list(outside.iterdir()) == []


def test_directory_download_preserves_pagination_and_regular_files(tmp_path):
    requests = []

    class Client:
        def list_objects_v2(self, **request):
            requests.append(request)
            if "ContinuationToken" not in request:
                return {
                    "Contents": [{"Key": "prefix/a.txt"}],
                    "IsTruncated": True,
                    "NextContinuationToken": "next-page",
                }
            return {"Contents": [{"Key": "prefix/nested/b.txt"}]}

        def download_file(self, _bucket, key, destination):
            Path(destination).write_text(key)

    store = object.__new__(offline.S3Store)
    store.client = Client()
    destination = tmp_path / "download"
    files = store.get_directory("s3://synthetic-bucket/prefix", destination)
    assert [f.relative_to(destination).as_posix() for f in files] == [
        "a.txt",
        "nested/b.txt",
    ]
    assert files[1].read_text() == "prefix/nested/b.txt"
    assert requests[1]["ContinuationToken"] == "next-page"


def test_export_reload_child_can_import_verified_custom_adapter(tmp_path, monkeypatch):
    site = tmp_path / "external-code" / "site"
    site.mkdir(parents=True)
    (site / "synthetic_recap_adapter.py").write_text("IDENTITY = 'verified'\n")
    real_run = subprocess.run
    calls = []

    def run(command, **kwargs):
        imported = real_run(
            [
                sys.executable,
                "-c",
                "import synthetic_recap_adapter; print(synthetic_recap_adapter.IDENTITY)",
            ],
            env=kwargs["env"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert imported.stdout.strip() == "verified"
        calls.append(command)
        indicator = command[command.index("--indicator") + 1]
        output = Path(command[command.index("--output") + 1])
        value = 0.0 if indicator == "positive" else 1.0
        np.savez(output, **{"action.arm": np.full((1, 2, 1), value)})
        return SimpleNamespace(stdout=json.dumps({"indicator": indicator}))

    monkeypatch.setattr(recap.subprocess, "run", run)
    args = SimpleNamespace(
        workspace=str(tmp_path),
        data_config="synthetic_recap_adapter:Config",
        embodiment_tag="new_embodiment",
        export_parity_tolerance=1e-3,
    )
    proof = recap._export_reload_proof(
        args,
        export_dir=tmp_path / "export",
        raw={
            "state.arm": np.zeros((1, 1)),
            "video.wrist": np.zeros((1, 2, 2, 3), dtype=np.uint8),
        },
        seed=7,
        expected_positive=np.zeros((2, 1)),
        action_keys=("action.arm",),
        stage=tmp_path,
    )
    assert len(calls) == 2
    assert proof["max_abs_difference_vs_evaluate_positive"] == 0
    assert proof["max_abs_positive_minus_negative"] == 1


def test_inner_validation_refuses_to_drop_the_only_outcome_group():
    groups = np.array(["success", "success", "failure", "failure"], dtype=object)
    outcomes = np.array([True, True, False, False])
    for seed in range(5):
        with pytest.raises(ValueError, match="preserv.*outcome"):
            recap_value._inner_validation_mask(
                groups, recap_value.ValueTrainingConfig(seed=seed), outcomes
            )
