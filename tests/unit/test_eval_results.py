"""The result writer: what a run folder contains, and that it is never half written."""

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from eval.results import (
    LlmStudyResult,
    RagRunResult,
    ResultExists,
    RunResult,
    StudyModel,
    write_llm_study_result,
    write_rag_result,
    write_result,
)
from tests.unit.test_eval_loader import dataset, products

NOW = datetime(2026, 10, 19, 9, 30, 15, tzinfo=UTC)
METRICS = {"ndcg@10": 0.5, "recall@100": 0.75, "mrr@10": 0.25}
FIELDS = {
    "benchmark_id",
    "date_utc",
    "command",
    "environment",
    "dataset",
    "config",
    "metrics",
    "raw_files",
    "notes",
}


def write(tmp_path: Path, root: str = "results", **overrides: Any) -> Path:
    data = tmp_path / "data"
    if not (data / "manifest.json").exists():
        data.mkdir(exist_ok=True)
        dataset(data, products(3))
    arguments: dict[str, Any] = {
        "command": "make eval",
        "environment_kind": "local",
        "dataset_directory": data,
        "model_version": "bge-small-en-v1.5_bm25-a256_1",
        "config": {"k": 10},
        "metrics": METRICS,
        "clock": lambda: NOW,
    }
    arguments.update(overrides)
    return write_result(tmp_path / root, "quality-ladder", **arguments)


def result_of(directory: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    return loaded


def test_the_folder_is_named_by_minute_and_holds_the_result_and_the_raw_files(
    tmp_path: Path,
) -> None:
    directory = write(tmp_path)
    assert directory == tmp_path / "results" / "quality-ladder" / "20261019-0930"
    assert sorted(path.name for path in directory.iterdir()) == ["raw", "result.json"]


def test_result_json_has_every_required_field(tmp_path: Path) -> None:
    directory = write(tmp_path)
    loaded = result_of(directory)
    assert set(loaded) == FIELDS
    RunResult.model_validate_json((directory / "result.json").read_text(encoding="utf-8"))
    assert (loaded["command"], loaded["metrics"]) == ("make eval", METRICS)
    assert loaded["environment"] == {"kind": "local"}
    assert loaded["date_utc"] == "2026-10-19T09:30:15+00:00"


def test_the_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    first = write(tmp_path, "one")
    second = write(tmp_path, "two")
    assert (first / "result.json").read_bytes() == (second / "result.json").read_bytes()


def test_the_dataset_is_recorded_from_its_manifest(tmp_path: Path) -> None:
    directory = write(tmp_path)
    recorded = result_of(directory)["dataset"]
    manifest_bytes = (tmp_path / "data" / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert recorded["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    assert recorded["dataset_revision"] == manifest["dataset_revision"]
    assert recorded["counts"] == manifest["counts"]
    assert recorded["model_version"] == "bge-small-en-v1.5_bm25-a256_1"


@pytest.mark.parametrize("marker", ["none", "same", "other"])
def test_the_loaded_marker_counts_only_when_it_names_this_manifest(
    tmp_path: Path, marker: str
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    dataset(data, products(3))
    manifest_hash = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    if marker != "none":
        recorded = manifest_hash if marker == "same" else "f" * 64
        (data / "loaded.json").write_text(
            json.dumps({"manifest_sha256": recorded}), encoding="utf-8"
        )
    loaded_from = result_of(write(tmp_path))["dataset"]["index_loaded_from"]
    assert loaded_from == (manifest_hash if marker == "same" else None)


def test_raw_files_are_copied_and_listed_with_their_checksums(tmp_path: Path) -> None:
    source = tmp_path / "run.trec"
    source.write_text("1 Q0 P1 1 3.5 bm25\n", encoding="utf-8")
    directory = write(tmp_path, raw_files=[source])
    assert (directory / "raw" / "run.trec").read_bytes() == source.read_bytes()
    assert result_of(directory)["raw_files"] == {
        "run.trec": hashlib.sha256(source.read_bytes()).hexdigest()
    }


def test_two_raw_files_with_one_name_are_refused(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = tmp_path / "a" / "run.trec", tmp_path / "b" / "run.trec"
    first.write_text("x", encoding="utf-8")
    second.write_text("y", encoding="utf-8")
    with pytest.raises(ValueError, match="same name"):
        write(tmp_path, raw_files=[first, second])


def test_an_existing_result_is_never_overwritten(tmp_path: Path) -> None:
    directory = write(tmp_path)
    before = (directory / "result.json").read_bytes()
    with pytest.raises(ResultExists):
        write(tmp_path, metrics={"ndcg@10": 0.9})
    assert (directory / "result.json").read_bytes() == before


def test_a_failed_write_leaves_no_folder_behind(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        write(tmp_path, raw_files=[tmp_path / "missing.trec"])
    assert list((tmp_path / "results" / "quality-ladder").iterdir()) == []


def test_a_metric_that_is_not_a_number_is_refused_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        write(tmp_path, metrics={"ndcg@10": math.nan})
    assert list((tmp_path / "results" / "quality-ladder").iterdir()) == []


def test_a_benchmark_id_that_could_leave_the_results_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="plain name"):
        write_result(
            tmp_path / "results",
            "../x",
            command="c",
            environment_kind="local",
            dataset_directory=tmp_path,
            model_version="m",
            config={},
            metrics={},
            clock=lambda: NOW,
        )


def test_result_json_uses_unix_line_endings_so_a_checksum_survives_a_commit_on_windows(
    tmp_path: Path,
) -> None:
    # git turns windows line endings into unix ones when a file is committed, a hash taken
    # before that would no longer match the committed file
    directory = write(tmp_path)
    assert b"\r" not in (directory / "result.json").read_bytes()


# ---- the writer of the rag evaluation -------------------------------------------------------

RAG_METRICS = {"claims": 12.0, "pass_rate": 0.75}
RAG_FIELDS = {
    "benchmark_id",
    "date_utc",
    "command",
    "environment",
    "mode",
    "dataset_manifest_sha256",
    "llm_model_ids",
    "judge_model_id",
    "judge_prompt_hash",
    "audit_file_sha256",
    "seed",
    "question_count",
    "judge_sample_size",
    "resamples",
    "confidence",
    "max_spend_dollars",
    "metrics",
    "notes",
}


def write_rag(tmp_path: Path, root: str = "results", **overrides: Any) -> Path:
    data = tmp_path / "data"
    if not (data / "manifest.json").exists():
        data.mkdir(exist_ok=True)
        dataset(data, products(3))
    arguments: dict[str, Any] = {
        "command": "make rag-eval",
        "environment_kind": "local",
        "dataset_directory": data,
        "mode": "ask",
        "llm_model_ids": ["stub"],
        "judge_model_id": "judge-1",
        "judge_prompt_hash": "ab" * 32,
        "audit_file_sha256": {"2026-11-05.jsonl": "cd" * 32},
        "seed": 1,
        "question_count": 200,
        "judge_sample_size": 50,
        "resamples": 1000,
        "confidence": 0.95,
        "max_spend_dollars": 2.5,
        "metrics": RAG_METRICS,
        "clock": lambda: NOW,
    }
    arguments.update(overrides)
    return write_rag_result(tmp_path / root, "rag-eval", **arguments)


def test_a_rag_result_is_one_file_in_a_folder_named_by_minute(tmp_path: Path) -> None:
    directory = write_rag(tmp_path)
    assert directory == tmp_path / "results" / "rag-eval" / "20261019-0930"
    assert sorted(path.name for path in directory.iterdir()) == ["result.json"]


def test_a_rag_result_has_its_own_fields_and_the_hashes_are_a_real_mapping(
    tmp_path: Path,
) -> None:
    directory = write_rag(tmp_path)
    loaded = result_of(directory)
    assert set(loaded) == RAG_FIELDS
    RagRunResult.model_validate_json((directory / "result.json").read_text(encoding="utf-8"))
    assert loaded["audit_file_sha256"] == {"2026-11-05.jsonl": "cd" * 32}
    assert loaded["llm_model_ids"] == ["stub"]
    assert (loaded["judge_model_id"], loaded["judge_prompt_hash"]) == ("judge-1", "ab" * 32)
    assert (loaded["seed"], loaded["judge_sample_size"], loaded["resamples"]) == (1, 50, 1000)
    assert (loaded["confidence"], loaded["max_spend_dollars"]) == (0.95, 2.5)
    assert loaded["environment"] == {"kind": "local"}
    assert loaded["date_utc"] == "2026-10-19T09:30:15+00:00"


def test_a_rag_result_records_the_hash_of_the_manifest_it_was_run_on(tmp_path: Path) -> None:
    directory = write_rag(tmp_path)
    manifest_bytes = (tmp_path / "data" / "manifest.json").read_bytes()
    recorded = result_of(directory)["dataset_manifest_sha256"]
    assert recorded == hashlib.sha256(manifest_bytes).hexdigest()


def test_the_same_inputs_give_the_same_rag_bytes(tmp_path: Path) -> None:
    first = write_rag(tmp_path, "one")
    second = write_rag(tmp_path, "two")
    assert (first / "result.json").read_bytes() == (second / "result.json").read_bytes()


def test_a_run_without_a_judge_has_no_judge_fields(tmp_path: Path) -> None:
    directory = write_rag(
        tmp_path,
        judge_model_id=None,
        judge_prompt_hash=None,
        judge_sample_size=None,
        max_spend_dollars=None,
        question_count=None,
        mode="replay",
    )
    loaded = result_of(directory)
    assert loaded["judge_model_id"] is None
    assert loaded["judge_sample_size"] is None
    assert loaded["max_spend_dollars"] is None
    assert (loaded["mode"], loaded["question_count"]) == ("replay", None)


def test_an_existing_rag_result_is_never_overwritten(tmp_path: Path) -> None:
    directory = write_rag(tmp_path)
    before = (directory / "result.json").read_bytes()
    with pytest.raises(ResultExists):
        write_rag(tmp_path, metrics={"claims": 1.0})
    assert (directory / "result.json").read_bytes() == before


def test_a_failed_rag_write_leaves_no_folder_behind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite"):
        write_rag(tmp_path, metrics={"pass_rate": math.nan})
    assert list((tmp_path / "results" / "rag-eval").iterdir()) == []


def test_a_rag_mode_or_setting_of_the_wrong_kind_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        write_rag(tmp_path, mode="stream")
    with pytest.raises(ValueError, match="seed"):
        write_rag(tmp_path, seed="1")
    assert list((tmp_path / "results" / "rag-eval").iterdir()) == []


def test_a_rag_benchmark_id_that_could_leave_the_results_folder_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="plain name"):
        write_rag_result(
            tmp_path / "results",
            "../x",
            command="c",
            environment_kind="local",
            dataset_directory=tmp_path,
            mode="ask",
            llm_model_ids=[],
            judge_model_id=None,
            judge_prompt_hash=None,
            audit_file_sha256={},
            seed=1,
            question_count=None,
            judge_sample_size=None,
            resamples=1,
            confidence=0.95,
            max_spend_dollars=None,
            metrics={},
            clock=lambda: NOW,
        )


def test_a_rag_result_uses_unix_line_endings(tmp_path: Path) -> None:
    directory = write_rag(tmp_path)
    assert b"\r" not in (directory / "result.json").read_bytes()


# ---- the writer of the answer model study ---------------------------------------------------

STUDY_FIELDS = {
    "benchmark_id",
    "date_utc",
    "command",
    "environment",
    "price_date",
    "models",
    "baseline_label",
    "verdicts",
    "audit_file_sha256",
    "prompt_settings_sha256",
    "judge_prompt_hash",
    "prompt_count",
    "judge_sample_size",
    "seed",
    "resamples",
    "confidence",
    "per_doubling",
    "max_spend_dollars",
    "metrics",
    "notes",
}


def a_study_model(label: str, role: str = "answerer", provider: str = "anthropic") -> StudyModel:
    return StudyModel(
        label=label,
        role=role,  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
        model_id=f"{label}-model",
        input_per_million=0.1,
        output_per_million=0.5,
        max_output_tokens=400,
        thinking="off",
    )


def write_study(tmp_path: Path, root: str = "results", **overrides: Any) -> Path:
    arguments: dict[str, Any] = {
        "command": "make llm-study",
        "environment_kind": "local",
        "price_date": "2026-11-06",
        "models": [a_study_model("cheap"), a_study_model("judge", "judge", "openai")],
        "baseline_label": "cheap",
        "verdicts": {"strong": "undecided"},
        "judge_prompt_hash": "ab" * 32,
        "audit_file_sha256": {"2026-11-08.jsonl": "cd" * 32},
        "prompt_settings_sha256": "ef" * 32,
        "prompt_count": 200,
        "judge_sample_size": 60,
        "seed": 7,
        "resamples": 10000,
        "confidence": 0.99,
        "per_doubling": 0.02,
        "max_spend_dollars": 10.0,
        "metrics": {"pairs": 190.0, "strong_gain_mean": 0.03},
        "clock": lambda: NOW,
    }
    arguments.update(overrides)
    return write_llm_study_result(tmp_path / root, "m3-s-a-llm-choice", **arguments)


def test_a_study_result_is_one_file_with_its_own_fields_and_real_mappings(tmp_path: Path) -> None:
    directory = write_study(tmp_path)
    assert directory == tmp_path / "results" / "m3-s-a-llm-choice" / "20261019-0930"
    assert sorted(path.name for path in directory.iterdir()) == ["result.json"]
    loaded = result_of(directory)
    assert set(loaded) == STUDY_FIELDS
    LlmStudyResult.model_validate_json((directory / "result.json").read_text(encoding="utf-8"))
    assert loaded["audit_file_sha256"] == {"2026-11-08.jsonl": "cd" * 32}
    assert loaded["verdicts"] == {"strong": "undecided"}
    assert [model["label"] for model in loaded["models"]] == ["cheap", "judge"]
    assert loaded["models"][1]["role"] == "judge"
    assert (loaded["confidence"], loaded["per_doubling"], loaded["max_spend_dollars"]) == (
        0.99,
        0.02,
        10.0,
    )
    assert loaded["environment"] == {"kind": "local"}


def test_the_same_inputs_give_the_same_study_bytes(tmp_path: Path) -> None:
    first = write_study(tmp_path, "one")
    second = write_study(tmp_path, "two")
    assert (first / "result.json").read_bytes() == (second / "result.json").read_bytes()


def test_an_existing_study_result_is_never_overwritten(tmp_path: Path) -> None:
    directory = write_study(tmp_path)
    before = (directory / "result.json").read_bytes()
    with pytest.raises(ResultExists):
        write_study(tmp_path, metrics={"pairs": 1.0})
    assert (directory / "result.json").read_bytes() == before


def test_a_failed_study_write_leaves_no_folder_behind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite"):
        write_study(tmp_path, metrics={"pairs": math.nan})
    assert list((tmp_path / "results" / "m3-s-a-llm-choice").iterdir()) == []


def test_a_study_verdict_or_price_date_of_the_wrong_kind_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="verdicts"):
        write_study(tmp_path, verdicts={"strong": "maybe"})
    with pytest.raises(ValueError, match="price_date"):
        write_study(tmp_path, price_date="last week")
    assert list((tmp_path / "results" / "m3-s-a-llm-choice").iterdir()) == []


def test_a_study_benchmark_id_that_could_leave_the_results_folder_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="plain name"):
        write_llm_study_result(
            tmp_path / "results",
            "../x",
            command="c",
            environment_kind="local",
            price_date="2026-11-06",
            models=[],
            baseline_label="cheap",
            verdicts={},
            judge_prompt_hash="ab" * 32,
            audit_file_sha256={},
            prompt_settings_sha256="ef" * 32,
            prompt_count=1,
            judge_sample_size=1,
            seed=1,
            resamples=1,
            confidence=0.95,
            per_doubling=0.05,
            max_spend_dollars=1.0,
            metrics={},
            clock=lambda: NOW,
        )


def test_a_study_result_uses_unix_line_endings(tmp_path: Path) -> None:
    assert b"\r" not in (write_study(tmp_path) / "result.json").read_bytes()
