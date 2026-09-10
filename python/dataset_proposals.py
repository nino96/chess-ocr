"""Bounded local proposal providers and resumable dataset proposal jobs.

Proposal bytes are machine evidence only.  This module never changes a sample's
annotation or accepted state; the normal human review transaction remains the
only path to accepted truth.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import uuid

if __package__:
    from . import dataset_pipeline as p
else:
    import dataset_pipeline as p


SCHEMA = "chess-ocr-provider-manifest/1"
PROPOSAL_SCHEMA = "chess-ocr-dataset-proposal/1"
MAX_PAGES = 100
ATTEMPT_SECONDS = 45
RUN_SECONDS = 2 * 60 * 60
STOP = "proposal-stop"
REREAD_SCHEMA = "chess-ocr-board-reread/1"
REREAD_SECONDS = 45
REFERENCE_SCHEMA = "chess-ocr-development-reference-gate/1"
COMPARISON_SCHEMA = "chess-ocr-development-reference-comparison/1"
REFERENCE_META = "development_reference_gate"
REFERENCE_DEFAULT_META = "development_reference_default"
REFERENCE_STOP = "proposals/development-reference-stop"
REFERENCE_SAMPLES = 6
REFERENCE_COMPONENTS = 3
REFERENCE_MAX_BOARDS = 64
REFERENCE_RUN_SECONDS = 2 * 60 * 60
CONFIDENT_WRONG_THRESHOLD = 0.99
SUPPORTED_RUNTIMES = {
    "fenshot-localizer-v1": "localization",
    "fenshot-labeler-v1": "labels",
    "fenshot-rectified-labeler-v1": "labels",
    "classical-grid-v1": "localization",
    "chess-ocr-onnx-localizer-v1": "localization",
    "chess-ocr-onnx-labeler-v1": "labels",
}
RUNNABLE_RUNTIMES = {
    "fenshot-localizer-v1", "fenshot-labeler-v1", "fenshot-rectified-labeler-v1", "classical-grid-v1",
    "chess-ocr-onnx-localizer-v1", "chess-ocr-onnx-labeler-v1",
}
# The first classical manifest accidentally hashed the whole shared provider
# module. Keep its exact source hash recognizable for the one-time migration
# below; unrelated provider edits must not change classical-grid-v1 identity.
LEGACY_CLASSICAL_SOURCE_SHA = "fe398d6710dc985213844f1953232d39da52797f3061fdbde2e5b447855a8253"
ACCIDENTAL_PROVIDER_ID = "classical-grid-v2"


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _provider_tables(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS provider_manifests(
          id TEXT PRIMARY KEY, capability TEXT NOT NULL, runtime TEXT NOT NULL,
          body TEXT NOT NULL, sha TEXT NOT NULL, builtin INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS proposal_runs(
          id TEXT PRIMARY KEY, state TEXT NOT NULL, body TEXT NOT NULL,
          created REAL NOT NULL, heartbeat REAL NOT NULL, error TEXT);
        CREATE TABLE IF NOT EXISTS proposal_attempts(
          id INTEGER PRIMARY KEY, run TEXT NOT NULL, sample TEXT NOT NULL,
          ordinal INTEGER NOT NULL, state TEXT NOT NULL, reserved_seconds INTEGER NOT NULL,
          started REAL NOT NULL, elapsed REAL, error TEXT, UNIQUE(run,sample,ordinal));
        CREATE TABLE IF NOT EXISTS proposal_results(
          run TEXT NOT NULL, sample TEXT NOT NULL, sample_revision INTEGER NOT NULL,
          image_sha TEXT NOT NULL, body TEXT NOT NULL, created REAL NOT NULL,
          PRIMARY KEY(run,sample));
        CREATE TABLE IF NOT EXISTS review_deferrals(
          id INTEGER PRIMARY KEY, sample TEXT NOT NULL, revision INTEGER NOT NULL,
          image_sha TEXT NOT NULL, reason TEXT NOT NULL, seconds REAL NOT NULL,
          proposal_run TEXT, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS review_metrics(
          review_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS board_rereads(
          id TEXT PRIMARY KEY, state TEXT NOT NULL, body TEXT NOT NULL,
          result TEXT, created REAL NOT NULL, heartbeat REAL NOT NULL, error TEXT);
        CREATE TABLE IF NOT EXISTS development_reference_comparisons(
          id TEXT PRIMARY KEY, state TEXT NOT NULL, body TEXT NOT NULL,
          result TEXT, created REAL NOT NULL, heartbeat REAL NOT NULL, error TEXT);
        CREATE TABLE IF NOT EXISTS classifier_diagnostics(
          id TEXT PRIMARY KEY, state TEXT NOT NULL, body TEXT NOT NULL,
          result TEXT, created REAL NOT NULL, error TEXT);
    """)


def _builtin_manifests():
    model = p.REPO / "node_modules/@scoriiu/fenshot/model/chess-tiles-v2.onnx"
    fenshot_dist = p.REPO / "node_modules/@scoriiu/fenshot/dist"
    p.require(model.is_file() and not model.is_symlink(), "run pnpm install/setup before proposals")
    fenshot_localizer_sha = p.identity({
        name: p.digest(fenshot_dist / name) for name in ("detect.js", "tiles.js")
    })
    model_sha = p.digest(model)
    limits = {"max_pixels": min(p.MAX_PIXELS, 16_000_000), "max_dimension": p.MAX_EDGE,
              "timeout_ms": 30000, "max_candidates": 16}
    identity = {"name": "@scoriiu/fenshot", "version": "0.1.4", "sha256": model_sha}
    artifact = {"path": str(model.relative_to(p.REPO)), "sha256": model_sha}
    classical_path = p.REPO / "src/proposals/index.ts"
    p.require(classical_path.is_file(), "classical provider source missing")
    source = classical_path.read_text(encoding="utf-8")
    start = source.find("const classicalManifest =")
    end = source.find("function overlap(", start)
    p.require(start >= 0 and end > start, "classical provider source markers missing")
    classical_sha = p.identity({
        "implementation": "classical-grid-v1",
        "source": source[start:end],
    })
    return [
        {"schema": SCHEMA, "id": "fenshot-localizer-v1", "capability": "localization",
         "runtime": "fenshot-localizer-v1",
         "model": {"name": "@scoriiu/fenshot grid detector", "version": "0.1.4",
                   "sha256": fenshot_localizer_sha},
         "preprocessing": "fenshot-0.1.4/rgba-gray-grid/1",
         "artifact": None, "limits": limits},
        {"schema": SCHEMA, "id": "fenshot-labeler-v1", "capability": "labels",
         "runtime": "fenshot-labeler-v1", "model": identity,
         "preprocessing": "fenshot-0.1.4/rgba-gray-bilinear-256/1",
         "artifact": artifact, "limits": limits},
        {"schema": SCHEMA, "id": "fenshot-rectified-labeler-v1", "capability": "labels",
         "runtime": "fenshot-rectified-labeler-v1", "model": identity,
         "preprocessing": "four-corner-rgba768-bilinear/fenshot-gray32-v1",
         "artifact": artifact, "limits": limits},
        {"schema": SCHEMA, "id": "classical-grid-v1", "capability": "localization",
         "runtime": "classical-grid-v1",
         "model": {"name": "chess-ocr classical grid", "version": "1", "sha256": classical_sha},
         "preprocessing": "chess-ocr/classical-grid-gray/1", "artifact": None,
         "limits": limits},
    ]


def validate_manifest(value, *, allow_builtin=False):
    p.require(isinstance(value, dict) and set(value) in ({
        "schema", "id", "capability", "runtime", "model", "preprocessing", "artifact", "limits"
    }, {
        "schema", "id", "capability", "runtime", "model", "preprocessing", "artifact", "limits",
        "configuration",
    }), "invalid provider manifest")
    p.require(value["schema"] == SCHEMA, "invalid provider schema")
    p.token(value["id"])
    runtime = value["runtime"]
    p.require(runtime in SUPPORTED_RUNTIMES and SUPPORTED_RUNTIMES[runtime] == value["capability"],
              "unsupported provider runtime/capability")
    p.require(isinstance(value["preprocessing"], str) and 0 < len(value["preprocessing"]) <= 160,
              "invalid provider preprocessing")
    model = value["model"]
    p.require(isinstance(model, dict) and set(model) == {"name", "version", "sha256"}
              and all(isinstance(model[k], str) and 0 < len(model[k]) <= 160 for k in ("name", "version"))
              and _hex(model["sha256"]), "invalid provider model identity")
    limits = value["limits"]
    p.require(isinstance(limits, dict) and set(limits) == {
        "max_pixels", "max_dimension", "timeout_ms", "max_candidates"
    }, "invalid provider limits")
    p.require(type(limits["max_pixels"]) is int and 0 < limits["max_pixels"] <= p.MAX_PIXELS
              and type(limits["max_dimension"]) is int and 0 < limits["max_dimension"] <= p.MAX_EDGE
              and type(limits["timeout_ms"]) is int and 100 <= limits["timeout_ms"] <= 30000
              and type(limits["max_candidates"]) is int and 1 <= limits["max_candidates"] <= 16,
              "provider limits exceed dataset bounds")
    artifact = value["artifact"]
    if artifact is None:
        p.require(runtime in {"classical-grid-v1", "fenshot-localizer-v1"},
                  "model provider artifact required")
    else:
        p.require(isinstance(artifact, dict) and set(artifact) == {"path", "sha256"}
                  and isinstance(artifact["path"], str) and _hex(artifact["sha256"]),
                  "invalid provider artifact")
        path = (p.REPO / artifact["path"]).resolve()
        allowed = [p.REPO / "work", p.REPO / "artifacts"]
        if allow_builtin:
            allowed.append(p.REPO / "node_modules")
        p.require(any(path.is_relative_to(root.resolve()) for root in allowed), "provider artifact outside approved local roots")
        p.require(path.is_file() and not path.is_symlink() and p.digest(path) == artifact["sha256"],
                  "provider artifact missing or changed")
        p.require(artifact["sha256"] == model["sha256"], "artifact/model hash mismatch")
    configuration = value.get("configuration")
    if runtime.startswith("chess-ocr-onnx-"):
        p.require(isinstance(configuration, dict), "ONNX provider configuration required")
        refinement = configuration.get("refinement")
        p.require(isinstance(refinement, dict) and set(refinement) == {
            "id", "implementationSha256", "regionExpansion", "outputSize",
            "classifierTileSize", "maxCandidates",
        } and refinement["id"] == "nine-line-grid-refiner-v1"
          and _hex(refinement["implementationSha256"])
          and type(refinement["regionExpansion"]) in (int, float)
          and 0 <= refinement["regionExpansion"] <= .5
          and refinement["outputSize"] == 768
          and refinement["classifierTileSize"] == 96
          and type(refinement["maxCandidates"]) is int
          and 1 <= refinement["maxCandidates"] <= limits["max_candidates"],
          "invalid ONNX refinement configuration")
        if runtime == "chess-ocr-onnx-localizer-v1":
            p.require(set(configuration) == {
                "kind", "input", "output", "inputShape", "proposalScoreThreshold",
                "calibratedAcceptanceThreshold", "nmsIou", "refinement",
            } and configuration["kind"] == "chess-ocr-onnx-localizer/1"
              and configuration["inputShape"] == [1, 3, 416, 416]
              and all(isinstance(configuration[key], str) and configuration[key]
                      for key in ("input", "output"))
              and type(configuration["proposalScoreThreshold"]) in (int, float)
              and type(configuration["calibratedAcceptanceThreshold"]) in (int, float)
              and .001 <= configuration["proposalScoreThreshold"]
                  <= configuration["calibratedAcceptanceThreshold"] <= 1
              and type(configuration["nmsIou"]) in (int, float)
              and 0 <= configuration["nmsIou"] <= 1,
              "invalid ONNX localizer configuration")
            p.require(value["preprocessing"] in {
                "legacy-bgr-div255-v1", "yolox-rgb-imagenet-v2",
            }, "unsupported ONNX detector preprocessing")
        else:
            p.require(set(configuration) == {
                "kind", "input", "output", "inputShape", "outputShape", "labels", "refinement",
            } and configuration["kind"] == "chess-ocr-onnx-labeler/1"
              and configuration["inputShape"] == ["squares", 3, 96, 96]
              and configuration["outputShape"] == ["squares", 13]
              and configuration["labels"] == [
                  "empty", "P", "N", "B", "R", "Q", "K",
                  "p", "n", "b", "r", "q", "k",
              ] and all(isinstance(configuration[key], str) and configuration[key]
                        for key in ("input", "output")),
              "invalid ONNX labeler configuration")
            p.require(value["preprocessing"] ==
                      "nine-line-grid-refiner-v1/rgb768-bilinear/rgb96-imagenet-v1",
                      "unsupported ONNX classifier preprocessing")
    else:
        p.require(configuration is None, "built-in provider configuration must be absent")
    return value


def initialize():
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        accidental = db.execute(
            "SELECT 1 FROM provider_manifests WHERE id=?", (ACCIDENTAL_PROVIDER_ID,)
        ).fetchone()
        if accidental:
            referenced = any(
                ACCIDENTAL_PROVIDER_ID in row[0]
                for table in ("proposal_runs", "proposal_results")
                for row in db.execute(f"SELECT body FROM {table}")
            )
            if not referenced:
                db.execute("DELETE FROM provider_manifests WHERE id=?", (ACCIDENTAL_PROVIDER_ID,))
        for manifest in _builtin_manifests():
            validate_manifest(manifest, allow_builtin=True)
            body = p.canonical(manifest)
            sha = p.identity(manifest)
            prior = db.execute("SELECT sha FROM provider_manifests WHERE id=?", (manifest["id"],)).fetchone()
            if prior is not None and prior["sha"] != sha:
                previous = json.loads(db.execute(
                    "SELECT body FROM provider_manifests WHERE id=?", (manifest["id"],)
                ).fetchone()[0])
                p.require(
                    manifest["id"] == "classical-grid-v1"
                    and previous["model"]["sha256"] == LEGACY_CLASSICAL_SOURCE_SHA,
                    "built-in provider identity changed; version its provider id",
                )
                # Repair the original over-broad identity binding. Existing
                # proposal runs retain their embedded historical manifest.
                db.execute(
                    "UPDATE provider_manifests SET body=?,sha=? WHERE id=?",
                    (body, sha, manifest["id"]),
                )
            db.execute("INSERT OR IGNORE INTO provider_manifests VALUES (?,?,?,?,?,1)",
                       (manifest["id"], manifest["capability"], manifest["runtime"], body, sha))


def register_manifest(path):
    candidate = Path(path).resolve()
    p.require(any(candidate.is_relative_to((p.REPO / root).resolve()) for root in ("work", "artifacts")),
              "provider manifest must be under ignored work/ or artifacts/")
    p.require(candidate.is_file() and not candidate.is_symlink(), "unsafe provider manifest")
    manifest = validate_manifest(p.read_json(candidate))
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        prior = db.execute("SELECT sha FROM provider_manifests WHERE id=?", (manifest["id"],)).fetchone()
        sha = p.identity(manifest)
        p.require(prior is None or prior["sha"] == sha, "provider id already has another immutable manifest")
        db.execute("INSERT OR IGNORE INTO provider_manifests VALUES (?,?,?,?,?,0)",
                   (manifest["id"], manifest["capability"], manifest["runtime"], p.canonical(manifest), sha))
    return {"state": "registered", "id": manifest["id"], "sha256": sha}


def _table_exists(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _source_components(sources):
    components = []
    for source_id, source in sorted(sources.items()):
        edges = p.lineage(source) | {("original", source["sha256"])}
        merged = [component for component in components if component["edges"] & edges]
        components = [component for component in components if not component["edges"] & edges]
        components.append({"edges": edges.union(*(component["edges"] for component in merged)),
                           "sources": {source_id}.union(*(component["sources"] for component in merged))})
    return components


def _reference_sample_ids(db):
    row = db.execute("SELECT value FROM meta WHERE key=?", (REFERENCE_META,)).fetchone()
    if row is None:
        return set()
    _, manifest, _ = _load_reference_gate(db)
    return {sample["sample_id"] for sample in manifest["samples"]}


def _load_reference_gate(db, *, verify_files=True):
    row = db.execute("SELECT value FROM meta WHERE key=?", (REFERENCE_META,)).fetchone()
    p.require(row is not None, "freeze the six-page development reference gate first")
    metadata = json.loads(row[0])
    p.require(isinstance(metadata, dict) and set(metadata) == {"id", "path", "file_sha256"},
              "invalid development reference gate metadata")
    p.sha256(metadata["id"])
    p.sha256(metadata["file_sha256"])
    path = p.local_path(metadata["path"])
    p.require(path.parent == p.local_path("evaluation") and path.is_file() and not path.is_symlink(),
              "development reference gate file unavailable")
    manifest = p.read_json(path)
    p.require(p.digest(path) == metadata["file_sha256"] and p.identity(manifest) == metadata["id"],
              "development reference gate changed")
    p.require(isinstance(manifest, dict) and set(manifest) == {
              "schema", "samples", "components", "source_record_sha256", "selection",
              "provider_execution", "qualification"} and manifest["schema"] == REFERENCE_SCHEMA
              and manifest["selection"] == "reference-first-before-provider-execution"
              and manifest["provider_execution"] == "forbidden-before-human-acceptance"
              and manifest["qualification"] == "excluded",
              "invalid development reference gate")
    records = manifest["samples"]
    p.require(isinstance(records, list) and len(records) == REFERENCE_SAMPLES
              and len({record.get("sample_id") for record in records}) == REFERENCE_SAMPLES,
              "development reference gate needs exactly six pages")
    sample_ids = [record["sample_id"] for record in records]
    for sample_id in sample_ids:
        p.token(sample_id)
    placeholders = ",".join("?" for _ in sample_ids)
    rows = {row["id"]: row for row in db.execute(
        f"""SELECT s.*,o.body AS source_body,o.sha AS source_record_sha
            FROM samples s JOIN sources o ON o.id=s.source
            WHERE s.id IN ({placeholders}) AND s.source NOT IN (SELECT source FROM exclusions)""",
        sample_ids)}
    p.require(set(rows) == set(sample_ids), "development reference page missing or excluded")
    sources = {}
    for record in records:
        p.require(isinstance(record, dict) and set(record) == {
                  "sample_id", "source_id", "page", "image_sha256", "width", "height",
                  "frozen_revision"}, "invalid development reference page")
        row = rows[record["sample_id"]]
        source = json.loads(row["source_body"])
        p.require(source["split"] == "dev" and row["source"] == record["source_id"]
                  and row["page"] == record["page"] and row["sha"] == record["image_sha256"]
                  and row["width"] == record["width"] and row["height"] == record["height"]
                  and record["frozen_revision"] == 0,
                  "development reference membership changed")
        if verify_files:
            image_path = p.local_path(row["image"])
            p.require(image_path.is_file() and not image_path.is_symlink()
                      and p.digest(image_path) == row["sha"],
                      "development reference page hash changed")
        sources[row["source"]] = source
    p.require(manifest["source_record_sha256"] == {
              source_id: p.identity(source) for source_id, source in sorted(sources.items())},
              "development reference source record changed")
    components = _source_components(sources)
    component_records = sorted([
        {"id": p.identity({"sources": sorted(component["sources"]),
                            "edges": sorted([list(edge) for edge in component["edges"]])}),
         "sources": sorted(component["sources"]),
         "samples": sorted(record["sample_id"] for record in records
                           if record["source_id"] in component["sources"])}
        for component in components], key=lambda component: component["id"])
    p.require(len(component_records) == REFERENCE_COMPONENTS
              and all(len(component["samples"]) == 2 for component in component_records)
              and component_records == manifest["components"],
              "development reference gate needs two pages from each of three components")
    active_sources = {row["id"]: json.loads(row["body"]) for row in db.execute(
        "SELECT id,body FROM sources WHERE id NOT IN (SELECT source FROM exclusions)")}
    selected_edges = set().union(*(component["edges"] for component in components))
    for source_id, source in active_sources.items():
        if source_id not in sources and source["split"] != "dev":
            p.require(not (selected_edges & p.lineage(source)
                          or source["sha256"] in {item["sha256"] for item in sources.values()}),
                      "development reference lineage crosses another split")
    return metadata, manifest, rows


def freeze_development_reference(sample_ids):
    p.require(isinstance(sample_ids, list) and len(sample_ids) == REFERENCE_SAMPLES
              and len(set(sample_ids)) == REFERENCE_SAMPLES,
              "select exactly six distinct development pages")
    for sample_id in sample_ids:
        p.token(sample_id)
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        existing = db.execute("SELECT 1 FROM meta WHERE key=?", (REFERENCE_META,)).fetchone()
        if existing:
            metadata, manifest, _ = _load_reference_gate(db)
            p.require(set(sample_ids) == {sample["sample_id"] for sample in manifest["samples"]},
                      "development reference membership is already frozen")
            return {"state": "already-frozen", "id": metadata["id"],
                    "samples": [sample["sample_id"] for sample in manifest["samples"]],
                    "review_links": ["/?sample=" + sample["sample_id"] for sample in manifest["samples"]]}
        placeholders = ",".join("?" for _ in sample_ids)
        rows = {row["id"]: row for row in db.execute(
            f"""SELECT s.*,o.body AS source_body,o.sha AS source_record_sha
                FROM samples s JOIN sources o ON o.id=s.source
                WHERE s.id IN ({placeholders}) AND s.source NOT IN (SELECT source FROM exclusions)""",
            sample_ids)}
        p.require(set(rows) == set(sample_ids), "unknown or excluded development reference page")
        p.require(all(json.loads(row["source_body"])["split"] == "dev" for row in rows.values()),
                  "development reference gate excludes TRAIN and qualification")
        p.require(all(row["revision"] == 0 and not row["accepted"] and row["annotation"] is None
                      and p.digest(p.local_path(row["image"])) == row["sha"] for row in rows.values()),
                  "development reference pages must be pristine and hash-valid")
        p.require(not db.execute(f"SELECT 1 FROM reviews WHERE sample IN ({placeholders})", sample_ids).fetchone(),
                  "development reference pages already have review history")
        if _table_exists(db, "web_drafts"):
            p.require(not db.execute(f"SELECT 1 FROM web_drafts WHERE sample IN ({placeholders})", sample_ids).fetchone(),
                      "development reference pages already have drafts")
        p.require(not db.execute(f"SELECT 1 FROM proposal_results WHERE sample IN ({placeholders})", sample_ids).fetchone(),
                  "development reference pages already have provider results")
        p.require(not any(set(sample_ids) & {sample["id"] for sample in json.loads(run[0]).get("samples", [])}
                          for run in db.execute("SELECT body FROM proposal_runs")),
                  "development reference pages were included in a provider run")
        p.require(not any(json.loads(row[0]).get("sample_id") in set(sample_ids)
                          for row in db.execute("SELECT body FROM board_rereads")),
                  "development reference pages already have board re-read evidence")
        sources = {row["source"]: json.loads(row["source_body"]) for row in rows.values()}
        components = _source_components(sources)
        component_records = sorted([
            {"id": p.identity({"sources": sorted(component["sources"]),
                                "edges": sorted([list(edge) for edge in component["edges"]])}),
             "sources": sorted(component["sources"]),
             "samples": sorted(sample_id for sample_id, row in rows.items()
                               if row["source"] in component["sources"])}
            for component in components], key=lambda component: component["id"])
        p.require(len(component_records) == REFERENCE_COMPONENTS
                  and all(len(component["samples"]) == 2 for component in component_records),
                  "development reference gate needs two pages from each of three components")
        selected_edges = set().union(*(component["edges"] for component in components))
        selected_hashes = {source["sha256"] for source in sources.values()}
        for source_id, source_body in db.execute(
                "SELECT id,body FROM sources WHERE id NOT IN (SELECT source FROM exclusions)"):
            if source_id in sources:
                continue
            source = json.loads(source_body)
            if source["split"] != "dev":
                p.require(not (selected_edges & p.lineage(source) or source["sha256"] in selected_hashes),
                          "development reference lineage crosses another split")
        records = [{"sample_id": sample_id, "source_id": rows[sample_id]["source"],
                    "page": rows[sample_id]["page"], "image_sha256": rows[sample_id]["sha"],
                    "width": rows[sample_id]["width"], "height": rows[sample_id]["height"],
                    "frozen_revision": rows[sample_id]["revision"]}
                   for sample_id in sorted(sample_ids)]
        manifest = {"schema": REFERENCE_SCHEMA, "samples": records,
                    "components": component_records,
                    "source_record_sha256": {source_id: p.identity(source)
                                             for source_id, source in sorted(sources.items())},
                    "selection": "reference-first-before-provider-execution",
                    "provider_execution": "forbidden-before-human-acceptance",
                    "qualification": "excluded"}
        gate_id = p.identity(manifest)
        path = p.local_path(f"evaluation/development-reference-{gate_id}.json")
        p.write_json(path, manifest)
        metadata = {"id": gate_id, "path": str(path.relative_to(p.ROOT)),
                    "file_sha256": p.digest(path)}
        p.set_meta(db, REFERENCE_META, metadata)
    return {"state": "frozen", "id": gate_id,
            "samples": [record["sample_id"] for record in records],
            "review_links": ["/?sample=" + record["sample_id"] for record in records]}


def providers():
    grid_sha = p.digest(p.REPO / "src/grid.ts")
    with p.connect() as db:
        _provider_tables(db)
        values = []
        placeholders = ",".join("?" for _ in RUNNABLE_RUNTIMES)
        for row in db.execute(
            f"SELECT * FROM provider_manifests WHERE runtime IN ({placeholders}) AND id != ? ORDER BY capability,id",
            (*sorted(RUNNABLE_RUNTIMES), ACCIDENTAL_PROVIDER_ID)):
            body = json.loads(row["body"])
            configuration = body.get("configuration")
            if (configuration and configuration["refinement"]["implementationSha256"] != grid_sha):
                continue
            values.append({"id": row["id"], "capability": row["capability"],
                           "runtime": row["runtime"], "manifest_sha256": row["sha"],
                           "model": body["model"], "preprocessing": body["preprocessing"],
                           "limits": body["limits"]})
        default = "fenshot-rectified-labeler-v1"
        selected = db.execute("SELECT value FROM meta WHERE key=?", (REFERENCE_DEFAULT_META,)).fetchone()
        if selected:
            try:
                record = json.loads(selected[0])
                report_path = p.local_path(record["path"])
                report = p.read_json(report_path)
                _, gate, _ = _load_reference_gate(db, verify_files=False)
                current_truth = _reference_truth(db, gate, check_provider_history=False)[0]
                available = {provider["id"] for provider in values if provider["capability"] == "labels"}
                if (set(record) == {"comparison_id", "path", "file_sha256", "gate_id",
                                    "truth_sha256", "winner"}
                        and report_path.parent == p.local_path("evaluation")
                        and p.digest(report_path) == record["file_sha256"]
                        and report.get("schema") == COMPARISON_SCHEMA
                        and report.get("comparison_id") == record["comparison_id"]
                        and record["gate_id"] == p.identity(gate)
                        and record["truth_sha256"] == p.identity(current_truth)
                        and record["winner"] == report.get("winner")
                        and record["winner"] in available):
                    default = record["winner"]
            except (p.Invalid, KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
                pass
    return {"schema": "chess-ocr-provider-registry/1", "providers": values,
            "defaults": {"localization": "fenshot-localizer-v1", "labels": "fenshot-labeler-v1",
                         "board_reread": default}}


def _reference_provider_history(db, sample_ids):
    selected = set(sample_ids)
    if db.execute("SELECT 1 FROM proposal_results WHERE sample IN (%s)" %
                  ",".join("?" for _ in selected), tuple(selected)).fetchone():
        return True
    for row in db.execute("SELECT body FROM proposal_runs"):
        if selected & {sample.get("id") for sample in json.loads(row[0]).get("samples", [])}:
            return True
    for row in db.execute("SELECT body FROM board_rereads"):
        if json.loads(row[0]).get("sample_id") in selected:
            return True
    if _table_exists(db, "web_drafts"):
        for row in db.execute("SELECT sample,body FROM web_drafts WHERE sample IN (%s)" %
                              ",".join("?" for _ in selected), tuple(selected)):
            draft = json.loads(row["body"])
            if draft.get("proposal_run") is not None or draft.get("proposal_base"):
                return True
            if any(str(item).startswith(("reread:", "replace:", "add-proposal:"))
                   for item in draft.get("touched", {}).get("boards", [])):
                return True
    return False


def _reference_truth(db, gate, *, check_provider_history=True):
    sample_ids = [record["sample_id"] for record in gate["samples"]]
    placeholders = ",".join("?" for _ in sample_ids)
    rows = {row["id"]: row for row in db.execute(
        f"SELECT * FROM samples WHERE id IN ({placeholders}) ORDER BY id", sample_ids)}
    p.require(set(rows) == set(sample_ids), "development reference truth is incomplete")
    if check_provider_history:
        p.require(not _reference_provider_history(db, sample_ids),
                  "development reference pages contain prior provider evidence")
    records = []
    board_count = 0
    for frozen in gate["samples"]:
        sample = rows[frozen["sample_id"]]
        p.require(sample["accepted"] and sample["annotation"],
                  "every frozen development reference page needs accepted human truth")
        annotation = p.annotation_validate(json.loads(sample["annotation"]),
                                           sample["width"], sample["height"])
        p.require(annotation["kind"] == "boards" and annotation["boards"],
                  "every frozen development reference page must contain a complete board")
        reviews = [dict(row) for row in db.execute(
            """SELECT revision,content,reviewer,human,seconds,decision,at
               FROM reviews WHERE sample=? ORDER BY id""", (sample["id"],))]
        p.require(any(review["human"] and review["revision"] == sample["revision"]
                      and review["content"] == sample["annotation"] for review in reviews),
                  "development reference human review history is missing")
        board_count += len(annotation["boards"])
        records.append({"sample_id": sample["id"], "source_id": sample["source"],
                        "image_sha256": sample["sha"], "revision": sample["revision"],
                        "annotation_sha256": p.identity(annotation),
                        "review_history_sha256": p.identity(reviews),
                        "boards": annotation["boards"]})
    p.require(REFERENCE_SAMPLES <= board_count <= REFERENCE_MAX_BOARDS,
              "development reference board count exceeds comparison bound")
    return {"gate_id": p.identity(gate), "samples": records}, rows, board_count


def _score_reference(labels, result):
    p.require(isinstance(labels, list) and len(labels) == 64,
              "invalid development reference labels")
    mismatches = [index for index, (expected, actual) in enumerate(zip(labels, result["labels"]))
                  if expected != actual]
    confidently_wrong = sum(
        result["probabilities"][index] is not None
        and max(result["probabilities"][index]) >= CONFIDENT_WRONG_THRESHOLD
        for index in mismatches)
    return {"mismatched_squares": len(mismatches),
            "confidently_wrong_squares_at_0_99": confidently_wrong,
            "mismatch_indices": mismatches}


def _execute_reference_labeler(sample, board_index, corners, manifest, comparison_id, stop_path):
    p.require(not stop_path.exists(), "development reference comparison cancelled")
    page = p.local_path(sample["image"])
    p.require(page.is_file() and not page.is_symlink() and p.digest(page) == sample["sha"],
              "development reference page hash changed")
    image = p.load_image(page).convert("RGBA")
    provider_id = manifest["id"]
    staging = p.local_path(
        f"proposals/staging/development-reference/{comparison_id}/{sample['id']}-{board_index}-{provider_id}")
    staging.mkdir(parents=True, exist_ok=True)
    for path in staging.iterdir():
        p.require(path.is_file() and not path.is_symlink(), "unsafe development comparison staging")
        path.unlink()
    raw = staging / "image.rgba"
    p.atomic(raw, image.tobytes())
    body = {"schema": REREAD_SCHEMA, "sample_id": sample["id"],
            "revision": sample["revision"], "image_sha256": sample["sha"],
            "draft_version": 1, "board_index": board_index, "corners": corners,
            "labeler": {"id": provider_id, "sha256": p.identity(manifest),
                        "manifest": manifest}}
    request_id = p.identity(body)
    request = {"schema": "chess-ocr-board-reread-request/1", "mode": "board-reread",
               "request_id": request_id, "sample_id": sample["id"],
               "revision": sample["revision"], "image_sha256": sample["sha"],
               "draft_version": 1, "board_index": board_index,
               "corners": [{"x": point[0], "y": point[1]} for point in corners],
               "width": image.width, "height": image.height, "rgba_path": str(raw),
               "config_sha256": p.identity({"labeler": manifest}), "labeler": manifest}
    request_path, output = staging / "request.json", staging / "result.json"
    p.write_json(request_path, request)
    testing = os.environ.get("CHESS_OCR_TESTING") == "1"
    def limits():
        cpu = min(REREAD_SECONDS, max(1, manifest["limits"]["timeout_ms"] // 1000 + 5))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2, 64 * 1024**2))
    process = subprocess.Popen(["node", "--experimental-strip-types", "scripts/proposal-runner.ts",
                                str(request_path), str(output)], cwd=p.REPO,
                               start_new_session=True, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE if testing else subprocess.DEVNULL,
                               preexec_fn=limits)
    started = time.monotonic()
    reason = None
    timeout = min(REREAD_SECONDS, manifest["limits"]["timeout_ms"] / 1000)
    while process.poll() is None:
        if stop_path.exists() or time.monotonic() - started > timeout:
            reason = ("development reference comparison cancelled" if stop_path.exists()
                      else "development reference comparison provider timeout")
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            break
        time.sleep(.05)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    diagnostic = (process.stderr.read().decode(errors="replace")[:2000]
                  if testing and process.stderr else "")
    if process.stderr:
        process.stderr.close()
    p.require(process.returncode == 0 and output.is_file(),
              reason or diagnostic or "development reference comparison provider failed")
    return validate_reread_result(p.read_json(output), body, image.width, image.height)


def compare_development_reference(candidate_id, *, after_repair=False, execute=None):
    p.token(candidate_id)
    execute = execute or _execute_reference_labeler
    stop_path = p.local_path(REFERENCE_STOP)
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        gate_metadata, gate, _ = _load_reference_gate(db)
        truth, rows, board_count = _reference_truth(db, gate)
        providers_by_id = {row["id"]: row for row in db.execute(
            "SELECT * FROM provider_manifests WHERE capability='labels'")}
        fenshot_id = "fenshot-rectified-labeler-v1"
        p.require(candidate_id != fenshot_id and candidate_id in providers_by_id,
                  "select the retained v2 exact-rectification labeler")
        provider_rows = [providers_by_id[fenshot_id], providers_by_id[candidate_id]]
        manifests = [validate_manifest(json.loads(row["body"]), allow_builtin=True)
                     for row in provider_rows]
        p.require(manifests[1]["runtime"] == "chess-ocr-onnx-labeler-v1",
                  "comparison candidate must use the retained exact v2 labeler adapter")
        p.require(manifests[1]["configuration"]["refinement"]["implementationSha256"] ==
                  p.digest(p.REPO / "src/grid.ts"), "candidate refiner identity changed")
        p.require(all(row["width"] <= manifest["limits"]["max_dimension"]
                      and row["height"] <= manifest["limits"]["max_dimension"]
                      and row["width"] * row["height"] <= manifest["limits"]["max_pixels"]
                      for row in rows.values() for manifest in manifests),
                  "development reference page exceeds provider raster limits")
        body = {"schema": COMPARISON_SCHEMA, "gate_id": gate_metadata["id"],
                "truth_sha256": p.identity(truth),
                "providers": [{"id": row["id"], "manifest_sha256": row["sha"]}
                              for row in provider_rows],
                "limits": {"pages": REFERENCE_SAMPLES, "boards": board_count,
                           "provider_attempt_seconds": REREAD_SECONDS,
                           "total_seconds": REFERENCE_RUN_SECONDS},
                "selection": ["fewer-mismatched-squares",
                              "fewer-confidently-wrong-squares-at-0.99",
                              "fenshot-on-exact-tie"]}
        comparison_id = p.identity(body)
        prior = db.execute("SELECT state,result FROM development_reference_comparisons WHERE id=?",
                           (comparison_id,)).fetchone()
        if prior and prior["state"] == "complete" and prior["result"]:
            saved = json.loads(prior["result"])
            return {"schema": COMPARISON_SCHEMA, "state": "already-complete",
                    "comparison_id": comparison_id, "winner": saved["winner"],
                    "report": saved["path"]}
        p.require(prior is None or after_repair,
                  "comparison already stopped or failed; diagnose it before --after-repair")
        reserved = board_count * len(manifests) * REREAD_SECONDS
        p.require(reserved <= REFERENCE_RUN_SECONDS, "development comparison exceeds two-hour ceiling")
        p.require(p.cumulative_accounting(db)["reserved_compute_seconds"] + reserved <=
                  p.meta(db, "budget")["cpu_seconds"],
                  "development comparison compute reservation exceeds dataset budget")
        now = time.time()
        db.execute("""INSERT OR REPLACE INTO development_reference_comparisons
                   VALUES (?,?,?,NULL,COALESCE((SELECT created FROM development_reference_comparisons WHERE id=?),?),?,NULL)""",
                   (comparison_id, "running", p.canonical(body), comparison_id, now, now))
        db.execute("INSERT INTO reservations(job,bytes,seconds,at) VALUES (0,0,?,?)",
                   (reserved, now))
        stop_path.unlink(missing_ok=True)
    metrics = {manifest["id"]: {"mismatched_squares": 0,
                                "confidently_wrong_squares_at_0_99": 0,
                                "boards": 0} for manifest in manifests}
    evidence = []
    started = time.monotonic()
    try:
        for truth_sample in truth["samples"]:
            sample = rows[truth_sample["sample_id"]]
            for board_index, board in enumerate(truth_sample["boards"]):
                board_results = []
                for manifest in manifests:
                    p.require(time.monotonic() - started <= REFERENCE_RUN_SECONDS,
                              "development reference comparison total timeout")
                    result = execute(sample, board_index, board["corners"], manifest,
                                     comparison_id, stop_path)
                    score = _score_reference(board["labels"], result)
                    metric = metrics[manifest["id"]]
                    metric["mismatched_squares"] += score["mismatched_squares"]
                    metric["confidently_wrong_squares_at_0_99"] += score[
                        "confidently_wrong_squares_at_0_99"]
                    metric["boards"] += 1
                    board_results.append({"provider": manifest["id"], "labels": result["labels"],
                                          "probabilities": result["probabilities"],
                                          "warnings": result["warnings"], "timings": result["timings"],
                                          **score})
                evidence.append({"sample_id": sample["id"], "revision": sample["revision"],
                                 "image_sha256": sample["sha"], "board_index": board_index,
                                 "corners": board["corners"], "reference_labels": board["labels"],
                                 "results": board_results})
        fenshot_metric, candidate_metric = metrics[fenshot_id], metrics[candidate_id]
        winner = (candidate_id if (candidate_metric["mismatched_squares"],
                                   candidate_metric["confidently_wrong_squares_at_0_99"])
                                  < (fenshot_metric["mismatched_squares"],
                                     fenshot_metric["confidently_wrong_squares_at_0_99"])
                  else fenshot_id)
        report = {"schema": COMPARISON_SCHEMA, "comparison_id": comparison_id,
                  "gate_id": gate_metadata["id"], "truth_sha256": p.identity(truth),
                  "providers": manifests, "metrics": metrics, "winner": winner,
                  "selection": body["selection"], "confidence_threshold": CONFIDENT_WRONG_THRESHOLD,
                  "evidence": evidence, "annotation_assistance_only": True,
                  "model_promotion": False, "qualification_used": False}
        with p.writer(), p.connect() as db:
            current_metadata, current_gate, _ = _load_reference_gate(db)
            current_truth = _reference_truth(db, current_gate)[0]
            p.require(current_metadata["id"] == gate_metadata["id"]
                      and p.identity(current_truth) == p.identity(truth),
                      "development reference truth changed during comparison")
            path = p.local_path(f"evaluation/development-reference-comparison-{comparison_id}.json")
            p.write_json(path, report)
            saved = {"comparison_id": comparison_id, "path": str(path.relative_to(p.ROOT)),
                     "file_sha256": p.digest(path), "gate_id": gate_metadata["id"],
                     "truth_sha256": p.identity(truth), "winner": winner}
            p.set_meta(db, REFERENCE_DEFAULT_META, saved)
            db.execute("""UPDATE development_reference_comparisons
                       SET state='complete',result=?,heartbeat=?,error=NULL WHERE id=?""",
                       (p.canonical(saved), time.time(), comparison_id))
        return {"schema": COMPARISON_SCHEMA, "state": "complete",
                "comparison_id": comparison_id, "winner": winner,
                "metrics": metrics, "report": saved["path"]}
    except BaseException as exc:
        message = str(exc)
        state = ("cancelled" if "cancelled" in message else "timeout" if "timeout" in message
                 else "failed")
        with p.writer(), p.connect() as db:
            db.execute("""UPDATE development_reference_comparisons
                       SET state=?,heartbeat=?,error=? WHERE id=?""",
                       (state, time.time(), message[:500], comparison_id))
        raise


def development_reference_status():
    with p.connect() as db:
        _provider_tables(db)
        gate = db.execute("SELECT value FROM meta WHERE key=?", (REFERENCE_META,)).fetchone()
        default = db.execute("SELECT value FROM meta WHERE key=?", (REFERENCE_DEFAULT_META,)).fetchone()
        comparisons = [dict(row) for row in db.execute(
            "SELECT id,state,created,heartbeat,error FROM development_reference_comparisons ORDER BY created")]
    return {"schema": REFERENCE_SCHEMA, "frozen": gate is not None,
            "default": json.loads(default[0])["winner"] if default else None,
            "comparisons": comparisons, "qualification_used": False}


def stop_development_reference():
    with p.connect() as db:
        _provider_tables(db)
        active = db.execute("SELECT 1 FROM development_reference_comparisons WHERE state='running'").fetchone()
    p.require(active is not None, "no development reference comparison is running")
    p.atomic(p.local_path(REFERENCE_STOP), b"stop\n")
    return {"state": "cancel-requested"}


def _reread_input(db, data):
    expected = {"sample_id", "revision", "image_sha256", "draft_version",
                "board_index", "corners", "labeler"}
    p.require(isinstance(data, dict) and set(data) == expected, "invalid board re-read request")
    p.token(data["sample_id"])
    p.token(data["labeler"])
    p.require(type(data["revision"]) is int and data["revision"] >= 0
              and type(data["draft_version"]) is int and data["draft_version"] > 0
              and type(data["board_index"]) is int and 0 <= data["board_index"] < 64,
              "invalid board re-read identity")
    p.sha256(data["image_sha256"])
    sample = db.execute("""SELECT s.*,json_extract(o.body,'$.split') AS split
                         FROM samples s JOIN sources o ON o.id=s.source
                         WHERE s.id=? AND s.source NOT IN (SELECT source FROM exclusions)""",
                        (data["sample_id"],)).fetchone()
    p.require(sample is not None and sample["split"] in {"train", "dev"},
              "board re-read is limited to TRAIN and DEV")
    p.require(sample["id"] not in _reference_sample_ids(db),
              "frozen reference-first pages cannot receive board re-read proposals")
    p.require(sample["revision"] == data["revision"] and sample["sha"] == data["image_sha256"],
              "page changed before board re-read")
    draft = db.execute("SELECT * FROM web_drafts WHERE sample=?", (sample["id"],)).fetchone()
    p.require(draft is not None and draft["revision"] == sample["revision"]
              and draft["image_sha"] == sample["sha"] and draft["version"] == data["draft_version"],
              "draft changed before board re-read")
    draft_body = json.loads(draft["body"])
    boards = draft_body.get("boards")
    p.require(isinstance(boards, list) and data["board_index"] < len(boards), "draft board unavailable")
    draft_board = boards[data["board_index"]]
    p.annotation_validate({"kind": "boards", "complete_page": True, "boards": [draft_board]},
                          sample["width"], sample["height"], allow_unknown_orientation=True)
    p.require(p.canonical(draft_board["corners"]) == p.canonical(data["corners"]),
              "draft corners changed before board re-read")
    provider = db.execute("SELECT * FROM provider_manifests WHERE id=? AND capability='labels'",
                          (data["labeler"],)).fetchone()
    p.require(provider is not None and provider["runtime"] in {
              "fenshot-rectified-labeler-v1", "chess-ocr-onnx-labeler-v1"},
              "select a registered exact-rectification labeler")
    manifest = validate_manifest(json.loads(provider["body"]), allow_builtin=True)
    return sample, draft, draft_board, manifest, provider["sha"]


def create_board_reread(data):
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        sample, draft, board, manifest, manifest_sha = _reread_input(db, data)
        accounting = p.cumulative_accounting(db)
        p.require(accounting["reserved_compute_seconds"] + REREAD_SECONDS <= p.meta(db, "budget")["cpu_seconds"],
                  "board re-read compute reservation exceeds dataset budget")
        body = {"schema": REREAD_SCHEMA, "sample_id": sample["id"],
                "revision": sample["revision"], "image_sha256": sample["sha"],
                "draft_version": draft["version"], "board_index": data["board_index"],
                "corners": board["corners"], "labeler": {"id": manifest["id"],
                "sha256": manifest_sha, "manifest": manifest}, "nonce": uuid.uuid4().hex}
        request_id = p.identity(body)
        now = time.time()
        db.execute("INSERT INTO board_rereads VALUES (?,?,?,?,?,?,NULL)",
                   (request_id, "starting", p.canonical(body), None, now, now))
        db.execute("INSERT INTO reservations(job,bytes,seconds,at) VALUES (0,0,?,?)",
                   (REREAD_SECONDS, now))
        p.local_path(f"proposals/reread-stop/{request_id}").unlink(missing_ok=True)
    return _launch_board_reread(request_id)


def _launch_board_reread(request_id):
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "reread", request_id],
                               cwd=p.REPO, start_new_session=True, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        with p.connect() as db:
            state = db.execute("SELECT state FROM board_rereads WHERE id=?", (request_id,)).fetchone()[0]
        if state != "starting":
            return {"schema": REREAD_SCHEMA, "request_id": request_id, "state": state,
                    "pid": process.pid}
        if process.poll() is not None:
            raise p.Invalid("board re-read worker startup failed")
        time.sleep(.02)
    raise p.Invalid("board re-read startup not confirmed")


def validate_reread_result(value, body, width, height):
    expected = {"schema", "requestId", "sampleId", "revision", "imageSha256",
                "draftVersion", "boardIndex", "corners", "labels", "probabilities",
                "uncertain", "provider", "warnings", "timings"}
    p.require(isinstance(value, dict) and set(value) == expected and value["schema"] == REREAD_SCHEMA
              and value["requestId"] == p.identity(body) and value["sampleId"] == body["sample_id"]
              and value["revision"] == body["revision"] and value["imageSha256"] == body["image_sha256"]
              and value["draftVersion"] == body["draft_version"]
              and value["boardIndex"] == body["board_index"]
              and p.canonical(value["corners"]) == p.canonical(body["corners"]),
              "invalid board re-read result identity")
    p.annotation_validate({"kind": "boards", "complete_page": True,
                           "boards": [{"corners": value["corners"], "labels": value["labels"],
                                       "orientation": "unknown"}]}, width, height,
                          allow_unknown_orientation=True)
    p.require(value["provider"] == body["labeler"]["manifest"], "board re-read provider changed")
    p.require(isinstance(value["uncertain"], list) and len(value["uncertain"]) == 64
              and all(type(item) is bool for item in value["uncertain"])
              and isinstance(value["probabilities"], list) and len(value["probabilities"]) == 64
              and all(probability is None or (isinstance(probability, list) and len(probability) == 13
                      and all(type(item) in (int, float) and 0 <= item <= 1 for item in probability)
                      and abs(sum(probability) - 1) <= 1e-4)
                      for probability in value["probabilities"])
              and all(probability is not None or value["uncertain"][index]
                      for index, probability in enumerate(value["probabilities"]))
              and isinstance(value["warnings"], list) and len(value["warnings"]) <= 30
              and all(isinstance(item, str) and len(item) <= 300 for item in value["warnings"])
              and isinstance(value["timings"], dict) and set(value["timings"]) == {"totalMs"}
              and type(value["timings"]["totalMs"]) in (int, float)
              and 0 <= value["timings"]["totalMs"] <= 120000,
              "invalid board re-read evidence")
    return value


def run_board_reread(request_id):
    p.sha256(request_id)
    stop_path = p.local_path(f"proposals/reread-stop/{request_id}")
    with p.writer(), p.connect() as db:
        row = db.execute("SELECT * FROM board_rereads WHERE id=?", (request_id,)).fetchone()
        p.require(row is not None and row["state"] == "starting", "board re-read is not starting")
        db.execute("UPDATE board_rereads SET state='running',heartbeat=? WHERE id=?",
                   (time.time(), request_id))
        body = json.loads(row["body"])
        sample = db.execute("SELECT * FROM samples WHERE id=?", (body["sample_id"],)).fetchone()
    state, result, error = "failed", None, None
    try:
        p.require(sample is not None and sample["revision"] == body["revision"]
                  and sample["sha"] == body["image_sha256"], "page changed during board re-read")
        page = p.local_path(sample["image"])
        p.require(p.digest(page) == sample["sha"], "board re-read source image changed")
        staging = p.local_path(f"proposals/staging/rereads/{request_id}")
        staging.mkdir(parents=True, exist_ok=True)
        for path in staging.iterdir():
            p.require(path.is_file() and not path.is_symlink(), "unsafe board re-read staging")
            path.unlink()
        image = p.load_image(page).convert("RGBA")
        raw = staging / "image.rgba"
        p.atomic(raw, image.tobytes())
        request = {"schema": "chess-ocr-board-reread-request/1", "mode": "board-reread",
                   "request_id": request_id, "sample_id": body["sample_id"],
                   "revision": body["revision"], "image_sha256": body["image_sha256"],
                   "draft_version": body["draft_version"], "board_index": body["board_index"],
                   "corners": [{"x": point[0], "y": point[1]} for point in body["corners"]],
                   "width": image.width, "height": image.height, "rgba_path": str(raw),
                   "config_sha256": p.identity({"labeler": body["labeler"]["manifest"]}),
                   "labeler": body["labeler"]["manifest"]}
        request_path, output = staging / "request.json", staging / "result.json"
        p.write_json(request_path, request)
        testing = os.environ.get("CHESS_OCR_TESTING") == "1"
        process = subprocess.Popen(["node", "--experimental-strip-types", "scripts/proposal-runner.ts",
                                    str(request_path), str(output)], cwd=p.REPO,
                                   start_new_session=True, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE if testing else subprocess.DEVNULL)
        started = time.monotonic()
        reason = None
        while process.poll() is None:
            if stop_path.exists() or time.monotonic() - started > REREAD_SECONDS:
                reason = "cancelled" if stop_path.exists() else "timeout"
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                break
            time.sleep(.05)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        diagnostic = (process.stderr.read().decode(errors="replace")[:2000]
                      if testing and process.stderr else "")
        if process.stderr:
            process.stderr.close()
        p.require(process.returncode == 0 and output.is_file(),
                  reason or diagnostic or "board re-read provider failed")
        result = validate_reread_result(p.read_json(output), body, image.width, image.height)
        with p.connect() as db:
            current = db.execute("SELECT revision,sha FROM samples WHERE id=?", (body["sample_id"],)).fetchone()
            draft = db.execute("SELECT * FROM web_drafts WHERE sample=?", (body["sample_id"],)).fetchone()
        draft_body = json.loads(draft["body"]) if draft else {}
        current_board = (draft_body.get("boards") or [None] * 64)[body["board_index"]] if draft_body.get("boards") and body["board_index"] < len(draft_body["boards"]) else None
        state = ("complete" if current and draft and current["revision"] == body["revision"]
                 and current["sha"] == body["image_sha256"] and draft["version"] == body["draft_version"]
                 and current_board and p.canonical(current_board["corners"]) == p.canonical(body["corners"])
                 else "stale")
    except Exception as exc:
        error = (str(exc) if os.environ.get("CHESS_OCR_TESTING") == "1"
                 else "cancelled" if stop_path.exists() else "provider-failed")
        state = "cancelled" if error == "cancelled" else "failed"
    finally:
        with p.writer(), p.connect() as db:
            db.execute("UPDATE board_rereads SET state=?,result=?,heartbeat=?,error=? WHERE id=?",
                       (state, p.canonical(result) if state == "complete" else None,
                        time.time(), error, request_id))
    return board_reread_status(request_id)


def board_reread_status(request_id):
    p.sha256(request_id)
    with p.connect() as db:
        row = db.execute("SELECT state,result,error,heartbeat FROM board_rereads WHERE id=?",
                         (request_id,)).fetchone()
    p.require(row is not None, "unknown board re-read")
    state = row["state"]
    if state in {"starting", "running"} and row["heartbeat"] < time.time() - 90:
        state = "interrupted"
    return {"schema": REREAD_SCHEMA, "request_id": request_id, "state": state,
            "result": json.loads(row["result"]) if row["result"] else None,
            "error": row["error"]}


def cancel_board_reread(request_id):
    p.sha256(request_id)
    with p.connect() as db:
        row = db.execute("SELECT state FROM board_rereads WHERE id=?", (request_id,)).fetchone()
    p.require(row is not None and row["state"] in {"starting", "running"},
              "board re-read is not active")
    p.atomic(p.local_path(f"proposals/reread-stop/{request_id}"), b"stop\n")
    return {"schema": REREAD_SCHEMA, "request_id": request_id, "state": "cancel-requested"}


def apply_board_reread(data):
    p.require(isinstance(data, dict) and set(data) == {"request_id", "sample_id", "revision",
              "image_sha256", "draft_version", "board_index", "corners"},
              "invalid board re-read apply request")
    p.sha256(data["request_id"])
    with p.connect() as db:
        _provider_tables(db)
        row = db.execute("SELECT * FROM board_rereads WHERE id=?", (data["request_id"],)).fetchone()
        p.require(row is not None and row["state"] == "complete" and row["result"],
                  "board re-read result is unavailable")
        body = json.loads(row["body"])
        p.require(all(data[request_key] == body[body_key] for request_key, body_key in (
                    ("sample_id", "sample_id"), ("revision", "revision"),
                    ("image_sha256", "image_sha256"), ("draft_version", "draft_version"),
                    ("board_index", "board_index")))
                and p.canonical(data["corners"]) == p.canonical(body["corners"]),
                "board re-read result is stale for this draft")
        _reread_input(db, {"sample_id": data["sample_id"], "revision": data["revision"],
                      "image_sha256": data["image_sha256"], "draft_version": data["draft_version"],
                      "board_index": data["board_index"], "corners": data["corners"],
                      "labeler": body["labeler"]["id"]})
        p.require(data["request_id"] == p.identity(body), "board re-read identity changed")
        result = json.loads(row["result"])
    return {"schema": REREAD_SCHEMA, "request_id": data["request_id"], "state": "applicable",
            "result": result}


def _selected_samples(db, scope, maximum):
    where = {
        "train-pending": "json_extract(o.body,'$.split')='train' AND s.accepted=0",
        "train-all": "json_extract(o.body,'$.split')='train'",
        "accepted-train": "json_extract(o.body,'$.split')='train' AND s.accepted=1",
        "dev-pending": "json_extract(o.body,'$.split')='dev' AND s.accepted=0",
        "dev-all": "json_extract(o.body,'$.split')='dev'",
        "accepted-dev": "json_extract(o.body,'$.split')='dev' AND s.accepted=1",
    }.get(scope)
    p.require(where is not None, "proposal scope must exclude qualification")
    reference_samples = _reference_sample_ids(db)
    rows = db.execute(f"""SELECT s.id,s.revision,s.sha FROM samples s JOIN sources o ON o.id=s.source
        WHERE s.source NOT IN (SELECT source FROM exclusions) AND {where} ORDER BY s.source,s.page""").fetchall()
    rows = [row for row in rows if row["id"] not in reference_samples][:maximum]
    p.require(rows, "no eligible TRAIN/DEV pages for proposal run")
    return [{"id": r["id"], "revision": r["revision"], "image_sha256": r["sha"]} for r in rows]


def create_run(localizer, labeler, scope="train-pending", max_pages=MAX_PAGES):
    p.require(type(max_pages) is int and 1 <= max_pages <= MAX_PAGES, "proposal page bound")
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        active = db.execute("SELECT 1 FROM proposal_runs WHERE state IN ('starting','running')").fetchone()
        p.require(active is None, "another proposal run is active")
        loc = db.execute("SELECT * FROM provider_manifests WHERE id=? AND capability='localization'", (localizer,)).fetchone()
        lab = db.execute("SELECT * FROM provider_manifests WHERE id=? AND capability='labels'", (labeler,)).fetchone()
        p.require(loc is not None and lab is not None
                  and loc["runtime"] in RUNNABLE_RUNTIMES
                  and lab["runtime"] in RUNNABLE_RUNTIMES,
                  "select runnable registered localization and label providers")
        samples = _selected_samples(db, scope, max_pages)
        body = {"schema": "chess-ocr-proposal-run/1", "localizer": {"id": loc["id"], "sha256": loc["sha"]},
                "labeler": {"id": lab["id"], "sha256": lab["sha"]}, "scope": scope,
                "samples": samples, "limits": {"pages": len(samples), "attempt_seconds": ATTEMPT_SECONDS,
                                                   "run_seconds": RUN_SECONDS}, "nonce": uuid.uuid4().hex}
        run_id = p.identity(body)
        now = time.time()
        db.execute("INSERT INTO proposal_runs VALUES (?,?,?,?,?,NULL)",
                   (run_id, "starting", p.canonical(body), now, now))
        p.local_path(STOP).unlink(missing_ok=True)
    return _launch(run_id)


def _launch(run_id):
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run", run_id],
                               cwd=p.REPO, start_new_session=True, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        with p.connect() as db:
            row = db.execute("SELECT state FROM proposal_runs WHERE id=?", (run_id,)).fetchone()
        if row and row["state"] != "starting":
            return {"state": row["state"], "run_id": run_id, "pid": process.pid}
        if process.poll() is not None:
            raise p.Invalid("proposal worker startup failed; run in foreground for diagnosis")
        time.sleep(.05)
    raise p.Invalid("proposal worker startup not confirmed; inspect proposal status")


def resume(run_id, after_repair=False):
    p.require(isinstance(run_id, str) and _hex(run_id), "invalid proposal run")
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        row = db.execute("SELECT state,heartbeat FROM proposal_runs WHERE id=?", (run_id,)).fetchone()
        stale = (row is not None and row["state"] in {"starting", "running"}
                 and row["heartbeat"] <= time.time() - 90)
        p.require(row is not None and (row["state"] in {"stopped", "interrupted"}
                  or stale or (after_repair and row["state"] == "needs-repair")),
                  "run is not resumable")
        db.execute("UPDATE proposal_runs SET state='starting',error=NULL,heartbeat=? WHERE id=?", (time.time(),run_id))
        p.local_path(STOP).unlink(missing_ok=True)
    return _launch(run_id)


def _attempt(db, run_id, sample):
    accounting = p.cumulative_accounting(db)
    budget = p.meta(db, "budget")
    p.require(accounting["reserved_compute_seconds"] + ATTEMPT_SECONDS <= budget["cpu_seconds"],
              "proposal compute reservation exceeds dataset budget")
    ordinal = db.execute("SELECT COUNT(*) FROM proposal_attempts WHERE run=? AND sample=?",
                         (run_id,sample)).fetchone()[0]
    db.execute("INSERT INTO proposal_attempts(run,sample,ordinal,state,reserved_seconds,started) VALUES (?,?,?,?,?,?)",
               (run_id,sample,ordinal,"running",ATTEMPT_SECONDS,time.time()))
    db.execute("INSERT INTO reservations(job,bytes,seconds,at) VALUES (0,0,?,?)", (ATTEMPT_SECONDS,time.time()))
    return ordinal


def validate_result(value, width, height):
    p.require(isinstance(value,dict) and set(value) == {"schema","runId","sampleId","revision",
              "imageSha256","status","boards","warnings","providers","timings"}
              and value["schema"] == PROPOSAL_SCHEMA and value["status"] in {"ok","unsupported"},
              "invalid proposal result")
    p.require(isinstance(value["warnings"],list) and len(value["warnings"]) <= 60
              and all(isinstance(x,str) and len(x) <= 300 for x in value["warnings"]), "invalid proposal warnings")
    p.require(isinstance(value["providers"],list) and len(value["providers"]) == 2, "invalid proposal providers")
    for manifest in value["providers"]:
        validate_manifest(manifest, allow_builtin=True)
    timing = value["timings"]
    p.require(isinstance(timing,dict) and set(timing) == {"totalMs"}
              and type(timing["totalMs"]) in (int,float) and 0 <= timing["totalMs"] <= 120000,
              "invalid proposal timing")
    boards = value["boards"]
    p.require(isinstance(boards,list) and len(boards) <= 16
              and ((value["status"] == "ok") == bool(boards)), "invalid proposal board status")
    for board in boards:
        p.require(isinstance(board,dict) and set(board) == {"id","corners","labels","orientation",
                  "probabilities","uncertain"} and isinstance(board["id"],str) and 0 < len(board["id"]) <= 100,
                  "invalid proposal board")
        p.annotation_validate({"kind":"boards","complete_page":True,"boards":[
            {"corners":board["corners"],"labels":board["labels"],"orientation":board["orientation"]}
        ]},width,height,allow_unknown_orientation=True)
        p.require(isinstance(board["uncertain"],list) and len(board["uncertain"]) == 64
                  and all(type(x) is bool for x in board["uncertain"]), "invalid proposal uncertainty")
        p.require(isinstance(board["probabilities"],list) and len(board["probabilities"]) == 64,
                  "invalid proposal probabilities")
        for probabilities in board["probabilities"]:
            p.require(probabilities is None or (isinstance(probabilities,list) and len(probabilities) == 13
                      and all(type(x) in (int,float) and 0 <= x <= 1 for x in probabilities)
                      and abs(sum(probabilities)-1) <= 1e-4), "invalid proposal probabilities")
        p.require(all(probabilities is not None or board["uncertain"][index]
                      for index, probabilities in enumerate(board["probabilities"])),
                  "missing proposal evidence must remain uncertain")
    return value


def _run_child(run_id, sample_id):
    staging = p.local_path(f"proposals/staging/{run_id}/{sample_id}")
    staging.mkdir(parents=True, exist_ok=True)
    for path in staging.iterdir():
        p.require(path.is_file() and not path.is_symlink(), "unsafe proposal staging")
        path.unlink()
    with p.connect() as db:
        run = db.execute("SELECT body FROM proposal_runs WHERE id=?", (run_id,)).fetchone()
        sample = db.execute("SELECT * FROM samples WHERE id=?", (sample_id,)).fetchone()
        p.require(run is not None and sample is not None, "proposal input disappeared")
        body = json.loads(run["body"])
        loc = json.loads(db.execute("SELECT body FROM provider_manifests WHERE id=?", (body["localizer"]["id"],)).fetchone()[0])
        lab = json.loads(db.execute("SELECT body FROM provider_manifests WHERE id=?", (body["labeler"]["id"],)).fetchone()[0])
    page = p.local_path(sample["image"])
    p.require(p.digest(page) == sample["sha"], "proposal source image changed")
    image = p.load_image(page).convert("RGBA")
    raw = staging / "image.rgba"
    p.atomic(raw, image.tobytes())
    request = {"schema": "chess-ocr-proposal-request/1", "run_id": run_id, "sample_id": sample_id,
               "revision": sample["revision"], "image_sha256": sample["sha"],
               "width": image.width, "height": image.height, "rgba_path": str(raw),
               "config_sha256": p.identity({"localizer": loc, "labeler": lab}),
               "localizer": loc, "labeler": lab}
    request_path, output = staging / "request.json", staging / "result.json"
    p.write_json(request_path, request)
    completed = subprocess.run(["node", "--experimental-strip-types", "scripts/proposal-runner.ts",
                                str(request_path), str(output)], cwd=p.REPO, timeout=35,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.require(completed.returncode == 0 and output.is_file(), "proposal provider failed")
    value = validate_result(p.read_json(output), image.width, image.height)
    p.require(value.get("schema") == PROPOSAL_SCHEMA and value.get("runId") == run_id
              and value.get("sampleId") == sample_id and value.get("revision") == sample["revision"]
              and value.get("imageSha256") == sample["sha"], "invalid proposal result identity")
    raw.unlink(missing_ok=True)


def child(run_id, sample_id):
    signal.alarm(40)
    resource.setrlimit(resource.RLIMIT_CPU, (35,35))
    # Node's ONNX Runtime Web WASM backend reserves a large virtual address
    # range even for a small model.  A 4 GiB address-space ceiling makes the
    # inference call fail with std::bad_alloc before it can produce a result;
    # keep the bounded child but leave enough virtual space for the runtime.
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2, 64 * 1024**2))
    _run_child(run_id, sample_id)


def run(run_id):
    p.require(_hex(run_id), "invalid proposal run")
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        row = db.execute("SELECT * FROM proposal_runs WHERE id=?", (run_id,)).fetchone()
        p.require(row is not None and row["state"] == "starting", "proposal run is not starting")
        db.execute("UPDATE proposal_runs SET state='running',heartbeat=? WHERE id=?", (time.time(),run_id))
        body = json.loads(row["body"])
    state, error = "complete", None
    started = time.monotonic()
    try:
        for sample in body["samples"]:
            if p.local_path(STOP).exists():
                state = "stopped"
                break
            p.require(time.monotonic() - started < RUN_SECONDS, "proposal run time ceiling")
            with p.connect() as db:
                if db.execute("SELECT 1 FROM proposal_results WHERE run=? AND sample=?", (run_id,sample["id"])).fetchone():
                    continue
            with p.writer(), p.connect() as db:
                ordinal = _attempt(db, run_id, sample["id"])
                db.execute("UPDATE proposal_runs SET heartbeat=? WHERE id=?", (time.time(),run_id))
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_child", run_id, sample["id"]],
                                       cwd=p.REPO, start_new_session=True, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            before = time.monotonic()
            reason = None
            while process.poll() is None:
                if p.local_path(STOP).exists() or time.monotonic() - before > ATTEMPT_SECONDS:
                    reason = "stopped" if p.local_path(STOP).exists() else "timeout"
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    break
                time.sleep(.1)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            elapsed = time.monotonic() - before
            with p.writer(), p.connect() as db:
                if process.returncode == 0:
                    result_path = p.local_path(f"proposals/staging/{run_id}/{sample['id']}/result.json")
                    current_dimensions = db.execute("SELECT width,height FROM samples WHERE id=?", (sample["id"],)).fetchone()
                    current = db.execute("SELECT revision,sha FROM samples WHERE id=?", (sample["id"],)).fetchone()
                    if current is None or current_dimensions is None or current["revision"] != sample["revision"] or current["sha"] != sample["image_sha256"]:
                        db.execute("UPDATE proposal_attempts SET state='stale',elapsed=? WHERE run=? AND sample=? AND ordinal=?",
                                   (elapsed,run_id,sample["id"],ordinal))
                    else:
                        value = validate_result(p.read_json(result_path), current_dimensions["width"], current_dimensions["height"])
                        db.execute("INSERT OR REPLACE INTO proposal_results VALUES (?,?,?,?,?,?)",
                                   (run_id,sample["id"],sample["revision"],sample["image_sha256"],p.canonical(value),time.time()))
                        db.execute("UPDATE proposal_attempts SET state='done',elapsed=? WHERE run=? AND sample=? AND ordinal=?",
                                   (elapsed,run_id,sample["id"],ordinal))
                else:
                    failure = reason or "provider-failed"
                    db.execute("UPDATE proposal_attempts SET state='failed',elapsed=?,error=? WHERE run=? AND sample=? AND ordinal=?",
                               (elapsed,failure,run_id,sample["id"],ordinal))
                    state, error = ("stopped", None) if reason == "stopped" else ("needs-repair", failure)
            if process.returncode != 0:
                break
    except Exception as exc:
        state, error = "interrupted", str(exc)
        raise
    finally:
        with p.writer(), p.connect() as db:
            if db.execute("SELECT 1 FROM proposal_runs WHERE id=?", (run_id,)).fetchone():
                db.execute("UPDATE proposal_runs SET state=?,heartbeat=?,error=? WHERE id=?",
                           (state,time.time(),error,run_id))
    return status()


def stop():
    p.atomic(p.local_path(STOP), b"stop\n")
    return {"state": "stop-requested", "boundary": "current bounded page"}


def status():
    with p.connect() as db:
        _provider_tables(db)
        rows = []
        for run in db.execute("SELECT * FROM proposal_runs ORDER BY created DESC LIMIT 20"):
            body = json.loads(run["body"])
            counts = dict(db.execute("SELECT state,COUNT(*) FROM proposal_attempts WHERE run=? GROUP BY state", (run["id"],)))
            completed = db.execute("SELECT COUNT(*) FROM proposal_results WHERE run=?", (run["id"],)).fetchone()[0]
            state = run["state"]
            if state in {"starting","running"} and time.time() - run["heartbeat"] > 90:
                state = "heartbeat-stale-resume-required"
            rows.append({"id": run["id"], "state": state, "localizer": body["localizer"],
                         "labeler": body["labeler"], "scope": body["scope"], "pages": len(body["samples"]),
                         "completed": completed, "attempts": counts, "error": run["error"]})
    return {"schema": "chess-ocr-proposal-status/1", "runs": rows,
            "active": next((r["id"] for r in rows if r["state"] in {"starting","running"}), None)}


def sample_results(sample_id):
    p.token(sample_id)
    with p.connect() as db:
        _provider_tables(db)
        sample = db.execute("SELECT revision,sha,width,height FROM samples WHERE id=?", (sample_id,)).fetchone()
        p.require(sample is not None, "unknown sample")
        results = [validate_result(json.loads(row["body"]), sample["width"], sample["height"]) for row in db.execute(
            "SELECT body FROM proposal_results WHERE sample=? AND sample_revision=? AND image_sha=? ORDER BY created DESC",
            (sample_id,sample["revision"],sample["sha"]))]
    return {"schema": "chess-ocr-sample-proposals/1", "sample_id": sample_id, "results": results}


def defer(data):
    reasons = {"ambiguous", "geometry", "labels", "image-quality", "unreadable-geometry",
               "ambiguous-pieces", "extensive-repair", "false-proposal", "missing-board"}
    p.require(isinstance(data, dict) and set(data) == {
        "sample_id", "revision", "image_sha256", "reason", "elapsed_seconds", "proposal_run"
    }, "invalid deferral")
    p.token(data["sample_id"])
    p.require(data["reason"] in reasons and type(data["elapsed_seconds"]) in (int,float)
              and 0 <= data["elapsed_seconds"] <= 14400
              and (data["proposal_run"] is None or _hex(data["proposal_run"])), "invalid deferral")
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        sample = db.execute("SELECT revision,sha FROM samples WHERE id=?", (data["sample_id"],)).fetchone()
        p.require(sample is not None and sample["revision"] == data["revision"]
                  and sample["sha"] == data["image_sha256"], "stale deferral")
        db.execute("INSERT INTO review_deferrals(sample,revision,image_sha,reason,seconds,proposal_run,created) VALUES (?,?,?,?,?,?,?)",
                   (data["sample_id"],data["revision"],data["image_sha256"],data["reason"],data["elapsed_seconds"],data["proposal_run"],time.time()))
    return {"state": "deferred", "reason": data["reason"]}


def _polygon_area(points):
    return abs(sum(points[i][0] * points[(i + 1) % len(points)][1]
                   - points[(i + 1) % len(points)][0] * points[i][1]
                   for i in range(len(points))) / 2) if len(points) >= 3 else 0


def _intersection(subject, clip):
    """Sutherland-Hodgman intersection for clockwise image-coordinate quads."""
    output = [list(point) for point in subject]
    for index, edge_start in enumerate(clip):
        edge_end = clip[(index + 1) % len(clip)]
        prior = output
        output = []
        if not prior:
            break

        def inside(point):
            return ((edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
                    - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])) >= 0

        def crossing(a, b):
            ex, ey = edge_end[0] - edge_start[0], edge_end[1] - edge_start[1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            denominator = dx * ey - dy * ex
            if abs(denominator) < 1e-12:
                return list(b)
            t = ((edge_start[0] - a[0]) * ey - (edge_start[1] - a[1]) * ex) / denominator
            return [a[0] + t * dx, a[1] + t * dy]

        previous = prior[-1]
        for current in prior:
            if inside(current):
                if not inside(previous):
                    output.append(crossing(previous,current))
                output.append(list(current))
            elif inside(previous):
                output.append(crossing(previous,current))
            previous = current
    return output


def _iou(a, b):
    overlap = _polygon_area(_intersection(a,b))
    union = _polygon_area(a) + _polygon_area(b) - overlap
    return overlap / union if union > 0 else 0


def review_metrics(final_annotation, draft, elapsed_seconds, timing=None):
    proposed = draft.get("proposal_base", []) if isinstance(draft, dict) else []
    final = final_annotation.get("boards", [])
    pairs = sorted((( _iou(a["corners"], b["corners"]), ai, bi)
                    for ai,a in enumerate(proposed) for bi,b in enumerate(final)), reverse=True)
    used_a, used_b, matched = set(), set(), []
    for overlap, ai, bi in pairs:
        if overlap < .5 or ai in used_a or bi in used_b:
            continue
        used_a.add(ai); used_b.add(bi)
        a, b = proposed[ai], final[bi]
        distances = [((a["corners"][i][0]-b["corners"][i][0])**2
                      + (a["corners"][i][1]-b["corners"][i][1])**2)**.5 for i in range(4)]
        edge = sum((((b["corners"][(i+1)%4][0]-b["corners"][i][0])**2
                     + (b["corners"][(i+1)%4][1]-b["corners"][i][1])**2)**.5) for i in range(4)) / 4
        matched.append({"proposal_board": ai, "review_board": bi, "iou": overlap,
                        "mean_corner_pixels": sum(distances)/4,
                        "mean_corner_squares": (sum(distances)/4)/(edge/8) if edge else None,
                        "piece_corrections": sum(x != y for x,y in zip(a["labels"],b["labels"]))})
    touched = draft.get("touched", {}) if isinstance(draft, dict) else {}
    base = {"schema": "chess-ocr-review-metrics/1", "proposal_run": draft.get("proposal_run") if isinstance(draft,dict) else None,
            "active_seconds": elapsed_seconds, "proposal_boards": len(proposed), "review_boards": len(final),
            "matched_boards": matched, "false_boards": len(proposed)-len(used_a),
            "missed_boards": len(final)-len(used_b),
            "touched": touched if isinstance(touched,dict) else {}}
    if timing is None:
        return base
    # The server owns validation; keeping this calculation pure makes correction
    # evidence independently testable without changing accepted annotation bytes.
    total_corrections = sum(item["piece_corrections"] for item in matched)
    return {**base, "schema": "chess-ocr-review-metrics/2",
            "total_active_seconds": timing["total_active_seconds"],
            "geometry_active_seconds": timing["geometry_active_seconds"],
            "entry_active_seconds": timing["entry_active_seconds"],
            "verification_active_seconds": timing["verification_active_seconds"],
            "mode": timing["mode"], "applied_reread": timing["applied_reread"],
            "proposal_to_final_corrections": total_corrections}


def record_review_metrics(sample_id, reviewer, final_annotation, elapsed_seconds, timing=None):
    """Attach derived assistance cost to the immutable human review decision."""
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        review = db.execute("SELECT id FROM reviews WHERE sample=? AND reviewer=? ORDER BY id DESC LIMIT 1",
                            (sample_id,reviewer)).fetchone()
        p.require(review is not None, "review decision missing for metrics")
        draft = db.execute("SELECT body FROM web_drafts WHERE sample=?", (sample_id,)).fetchone()
        body = json.loads(draft["body"]) if draft else {}
        metric = review_metrics(final_annotation,body,elapsed_seconds,timing)
        db.execute("INSERT OR IGNORE INTO review_metrics VALUES (?,?)", (review["id"],p.canonical(metric)))
    return metric


def _accepted_public_train(db):
    """Select public TRAIN truth without reading DEV or qualification rows."""
    rows = db.execute("""SELECT s.*,o.body AS source_body FROM samples s
        JOIN sources o ON o.id=s.source
        WHERE s.accepted=1 AND json_extract(o.body,'$.split')='train'
          AND s.source NOT IN (SELECT source FROM exclusions)
          AND EXISTS (SELECT 1 FROM source_history h
                      WHERE h.source=s.source AND h.action='admitted')
        ORDER BY s.source,s.page""").fetchall()
    records = []
    for row in rows:
        source = p.source_validate(json.loads(row["source_body"]))
        p.require(source.get("private") is False, "classifier diagnostic requires public TRAIN")
        annotation = p.annotation_validate(json.loads(row["annotation"]), row["width"], row["height"])
        p.require(db.execute("""SELECT 1 FROM reviews WHERE sample=? AND revision=?
                    AND content=? AND human=1""", (row["id"],row["revision"],row["annotation"])).fetchone(),
                  "classifier diagnostic requires current human truth")
        page = p.local_path(row["image"])
        p.require(page.is_file() and not page.is_symlink() and p.digest(page) == row["sha"],
                  "classifier diagnostic source image changed")
        records.append((dict(row), source, annotation))
    p.require(records, "no accepted public TRAIN boards")
    return records


def classifier_diagnostic(*, execute=None):
    """Run FENShot on exact accepted public TRAIN geometry; never inspect held-out rows."""
    execute = execute or _execute_reference_labeler
    with p.writer(), p.connect() as db:
        _provider_tables(db)
        selected = _accepted_public_train(db)
        provider_row = db.execute("""SELECT * FROM provider_manifests
            WHERE id='fenshot-rectified-labeler-v1' AND capability='labels'""").fetchone()
        p.require(provider_row is not None, "FENShot exact-grid provider unavailable")
        manifest = validate_manifest(json.loads(provider_row["body"]), allow_builtin=True)
        inputs = [{"sample_id": row["id"], "revision": row["revision"],
                   "image_sha256": row["sha"], "annotation_sha256": p.identity(annotation),
                   "source_sha256": p.identity(source), "boards": len(annotation["boards"])}
                  for row,source,annotation in selected]
        body = {"schema": "chess-ocr-classifier-diagnostic/1", "scope": "classifier-only-accepted-public-train-exact-geometry",
                "provider": {"id": manifest["id"], "sha256": provider_row["sha"]},
                "diagnostic_code_sha256": p.digest(Path(__file__).resolve()),
                "inputs": inputs, "qualification_used": False, "development_used": False}
        diagnostic_id = p.identity(body)
        prior = db.execute("SELECT state,result FROM classifier_diagnostics WHERE id=?",
                           (diagnostic_id,)).fetchone()
        if prior and prior["state"] == "complete" and prior["result"]:
            result = json.loads(prior["result"])
            return {"state": "reused", "diagnostic_id": diagnostic_id,
                    "report": result["report"], "boards": result["boards"],
                    "wrong_squares": result["wrong_squares"]}
        p.require(prior is None, "matching classifier diagnostic is incomplete; inspect local state")
        boards = sum(item["boards"] for item in inputs)
        p.require(boards <= 64, "classifier diagnostic exceeds the 64-board ceiling")
        seconds = boards * REREAD_SECONDS
        accounting = p.cumulative_accounting(db)
        p.require(accounting["reserved_compute_seconds"] + seconds <= p.meta(db,"budget")["cpu_seconds"],
                  "classifier diagnostic compute reservation exceeds dataset budget")
        now = time.time()
        db.execute("INSERT INTO classifier_diagnostics VALUES (?,?,?,?,?,NULL)",
                   (diagnostic_id,"running",p.canonical(body),None,now))
        db.execute("INSERT INTO reservations(job,bytes,seconds,at) VALUES (0,0,?,?)", (seconds,now))
    groups, cases, total_wrong, exact_boards = {}, [], 0, 0
    report_path = p.local_path(f"proposals/classifier-diagnostics/{diagnostic_id}.json")
    stop_path = p.local_path(f"proposals/classifier-diagnostics/{diagnostic_id}.stop")
    try:
        for row,source,annotation in selected:
            for board_index, board in enumerate(annotation["boards"]):
                result = execute(row,board_index,board["corners"],manifest,diagnostic_id,stop_path)
                score = _score_reference(board["labels"],result)
                total_wrong += score["mismatched_squares"]
                exact_boards += int(score["mismatched_squares"] == 0)
                confusion = {}
                for index in score["mismatch_indices"]:
                    key = f"{board['labels'][index]}>{result['labels'][index]}"
                    confusion[key] = confusion.get(key,0) + 1
                case = {"sample_id": row["id"], "board": board_index,
                        "artwork": source["lineage"]["artwork"],
                        "conditions": source["conditions"], **score, "confusion": confusion,
                        "provider_timing_ms": result["timings"]["totalMs"]}
                cases.append(case)
                for kind, names in (("artwork",source["lineage"]["artwork"]),
                                    ("condition",source["conditions"])):
                    for name in names:
                        group = groups.setdefault(f"{kind}:{name}", {"kind": kind, "name": name,
                            "boards": 0, "exact_boards": 0, "wrong_squares": 0,
                            "confidently_wrong_squares_at_0_99": 0, "confusion": {}})
                        group["boards"] += 1
                        group["exact_boards"] += int(score["mismatched_squares"] == 0)
                        group["wrong_squares"] += score["mismatched_squares"]
                        group["confidently_wrong_squares_at_0_99"] += score["confidently_wrong_squares_at_0_99"]
                        for key,count in confusion.items():
                            group["confusion"][key] = group["confusion"].get(key,0) + count
        report = {**body, "diagnostic_id": diagnostic_id, "boards": len(cases),
                  "exact_boards": exact_boards, "wrong_squares": total_wrong,
                  "groups": [groups[key] for key in sorted(groups)], "cases": cases}
        p.write_json(report_path,report)
        report_name = (str(report_path.relative_to(p.REPO)) if report_path.is_relative_to(p.REPO)
                       else str(report_path))
        saved = {"report": report_name, "report_sha256": p.digest(report_path),
                 "boards": len(cases), "wrong_squares": total_wrong}
        with p.writer(), p.connect() as db:
            db.execute("UPDATE classifier_diagnostics SET state='complete',result=? WHERE id=?",
                       (p.canonical(saved),diagnostic_id))
        return {"state": "complete", "diagnostic_id": diagnostic_id, **saved}
    except Exception as exc:
        with p.writer(), p.connect() as db:
            db.execute("UPDATE classifier_diagnostics SET state='failed',error=? WHERE id=?",
                       (str(exc)[:300],diagnostic_id))
        raise


def classifier_prelaunch():
    """Write an exact TRAIN-only blocker until the existing real-data gate is met."""
    with p.connect() as db:
        rows = db.execute("""SELECT s.*,o.body AS source_body FROM samples s
            JOIN sources o ON o.id=s.source WHERE s.accepted=1
              AND json_extract(o.body,'$.split')='train'
              AND s.source NOT IN (SELECT source FROM exclusions) ORDER BY s.id""").fetchall()
    boards, artworks, sources, samples = 0, set(), set(), []
    for row in rows:
        source = p.source_validate(json.loads(row["source_body"]))
        annotation = p.annotation_validate(json.loads(row["annotation"]),row["width"],row["height"])
        boards += len(annotation["boards"])
        artworks.update(source["lineage"]["artwork"])
        sources.add(row["source"])
        samples.append([row["id"],row["sha"],row["revision"],p.identity(annotation)])
    blockers = []
    if boards < 300:
        blockers.append({"gate": "accepted-real-train-boards", "required": 300, "actual": boards})
    if len(artworks) < 6:
        blockers.append({"gate": "independent-train-artwork-groups", "required": 6, "actual": len(artworks)})
    report = {"schema": "chess-ocr-classifier-prelaunch/1", "state": "blocked" if blockers else "train-gate-met",
              "scope": "classifier-only", "accepted_train_pages": len(rows), "accepted_train_boards": boards,
              "train_sources": len(sources), "train_artwork_groups": len(artworks), "blockers": blockers,
              "inputs_sha256": p.identity(samples),
              "prelaunch_code_sha256": p.digest(Path(__file__).resolve()),
              "qualification_accessed": False,
              "gpu_initialized": False, "launch_manifest_created": False,
              "next": ("collect and human-review missing TRAIN coverage" if blockers
                       else "freeze development/qualification separation before proposing a launch manifest")}
    identity = p.identity(report)
    path = p.local_path(f"prelaunch/classifier-{identity}.json")
    p.write_json(path,report)
    report_name = str(path.relative_to(p.REPO)) if path.is_relative_to(p.REPO) else str(path)
    return {**report, "report": report_name, "report_sha256": p.digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("providers")
    freeze = sub.add_parser("freeze-dev-reference")
    freeze.add_argument("samples", nargs=REFERENCE_SAMPLES)
    compare = sub.add_parser("compare-dev-reference")
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--after-repair", action="store_true")
    sub.add_parser("dev-reference-status")
    sub.add_parser("stop-dev-reference")
    sub.add_parser("classifier-diagnostic")
    sub.add_parser("classifier-prelaunch")
    register = sub.add_parser("register")
    register.add_argument("manifest")
    start = sub.add_parser("start")
    start.add_argument("--localizer", default="fenshot-localizer-v1")
    start.add_argument("--labeler", default="fenshot-labeler-v1")
    start.add_argument("--scope", choices=("train-pending","train-all","accepted-train",
                                           "dev-pending","dev-all","accepted-dev"),
                       default="train-pending")
    start.add_argument("--max-pages", type=int, default=MAX_PAGES)
    resume_parser = sub.add_parser("resume")
    resume_parser.add_argument("run_id")
    resume_parser.add_argument("--after-repair", action="store_true")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("run_id")
    reread_parser = sub.add_parser("reread")
    reread_parser.add_argument("request_id")
    child_parser = sub.add_parser("_child")
    child_parser.add_argument("run_id")
    child_parser.add_argument("sample_id")
    sub.add_parser("status")
    sub.add_parser("stop")
    args = parser.parse_args()
    if args.command == "_child":
        child(args.run_id,args.sample_id)
        return
    if args.command not in {"init", "run", "reread"}:
        initialize()
    result = {"init": initialize, "providers": providers,
              "freeze-dev-reference": lambda: freeze_development_reference(args.samples),
              "compare-dev-reference": lambda: compare_development_reference(
                  args.candidate, after_repair=args.after_repair),
              "dev-reference-status": development_reference_status,
              "stop-dev-reference": stop_development_reference,
              "classifier-diagnostic": classifier_diagnostic,
              "classifier-prelaunch": classifier_prelaunch,
              "register": lambda: register_manifest(args.manifest),
              "start": lambda: create_run(args.localizer,args.labeler,args.scope,args.max_pages),
              "resume": lambda: resume(args.run_id,args.after_repair), "run": lambda: run(args.run_id),
              "reread": lambda: run_board_reread(args.request_id),
              "status": status, "stop": stop}[args.command]()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
