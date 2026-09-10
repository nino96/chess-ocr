"""Proposal registry/job tests with original temporary synthetic pages."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import ImageDraw

os.environ["CHESS_OCR_TESTING"] = "1"

from python import dataset_pipeline as p
from python import dataset_proposals as proposals


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root_patch = patch.object(p, "ROOT", Path(self.temp.name) / "work")
        self.root_patch.start()
        p.initialize()
        p.set_budget(argparse.Namespace(sources=4, pages=20, download_bytes=2**20,
                     storage_bytes=2**28, cpu_seconds=7200, review_limit=20))
        self.train = self.sample("train", "train")
        self.development = self.sample("development", "dev")
        self.qualification = self.sample("qualification", "qualification")
        proposals.initialize()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def sample(self, source_id, split, group=None, color="white"):
        group = group or source_id
        image = p.pillow().new("RGB", (160,160), color)
        original = p.local_path(f"originals/{source_id}.png")
        original.parent.mkdir(parents=True, exist_ok=True)
        image.save(original)
        evidence = p.local_path(f"rights/{source_id}.evidence")
        p.atomic(evidence, b"original synthetic evidence")
        source = {"schema": p.SCHEMA, "id": source_id, "sha256": p.digest(original),
                  "split": split, "format": "png", "max_bytes": 100000, "pages": [1],
                  "revision": "1", "attribution": "Original test", "edition": "1",
                  "selection_reason": "test", "pretrained_overlap": "unknown", "private": False,
                  "real": True, "lineage_reviewed": True,
                  "lineage": {"document": [source_id], "edition": [group],
                              "artwork": [group], "parent": [source_id]},
                  "conditions": ["procedural-test"], "url": "https://example.invalid/test.png",
                  "rights": {"reviewer": "test", "evidence_url": "https://example.invalid/rights",
                             "license": "original-test", "exclusions": "none", "review_date": "2026-09-07",
                             "evidence_sha256": p.digest(evidence), "acquisition": "approved",
                             "training": "approved", "evaluation": "approved", "redistribution": "denied",
                             "model_publication": "unknown"}}
        page = p.local_path(f"pages/{source_id}-1.png")
        page.parent.mkdir(parents=True, exist_ok=True)
        image.save(page)
        with p.connect() as db:
            db.execute("INSERT INTO sources VALUES (?,?,?)", (source_id,p.canonical(source),p.identity(source)))
            db.execute("INSERT INTO samples(id,source,page,image,sha,width,height,phash) VALUES (?,?,?,?,?,?,?,?)",
                       (f"{source_id}-1",source_id,1,f"pages/{source_id}-1.png",p.digest(page),160,160,"0"*16))
        return f"{source_id}-1"

    def reference_samples(self):
        return [self.sample(f"dev-{component}-{page}", "dev", f"component-{component}",
                            (40 + component * 60, 30 + page * 40, 20 + component * 20 + page))
                for component in range(3) for page in range(2)]

    def accept_reference(self, samples, *, multiple=False):
        for index, sample_id in enumerate(samples):
            board = {"corners": [[0,0],[160,0],[160,160],[0,160]],
                     "labels": ["."]*64, "orientation": "white-bottom"}
            annotation = {"kind": "boards", "complete_page": True,
                          "boards": [board, {**board, "orientation": "black-bottom"}]
                          if multiple and index == 0 else [board]}
            content = p.canonical(annotation)
            with p.connect() as db:
                db.execute("UPDATE samples SET revision=1,annotation=?,accepted=1 WHERE id=?",
                           (content, sample_id))
                db.execute("""INSERT INTO reviews(sample,revision,content,reviewer,human,seconds,decision,at)
                            VALUES (?,?,?,?,?,?,?,?)""",
                           (sample_id, 1, content, "human", 1, 20, "correction", 1))

    def v2_manifest(self, provider_id="retained-v2-labeler"):
        artifact = p.REPO / "node_modules/@scoriiu/fenshot/model/chess-tiles-v2.onnx"
        manifest = {"schema": proposals.SCHEMA, "id": provider_id, "capability": "labels",
                    "runtime": "chess-ocr-onnx-labeler-v1",
                    "model": {"name": "test-v2", "version": "frozen", "sha256": p.digest(artifact)},
                    "preprocessing": "nine-line-grid-refiner-v1/rgb768-bilinear/rgb96-imagenet-v1",
                    "artifact": {"path": str(artifact.relative_to(p.REPO)), "sha256": p.digest(artifact)},
                    "limits": {"max_pixels": 16000000, "max_dimension": 8192,
                               "timeout_ms": 30000, "max_candidates": 16},
                    "configuration": {"kind": "chess-ocr-onnx-labeler/1", "input": "images",
                                      "output": "logits", "inputShape": ["squares",3,96,96],
                                      "outputShape": ["squares",13],
                                      "labels": ["empty","P","N","B","R","Q","K",
                                                 "p","n","b","r","q","k"],
                                      "refinement": {"id": "nine-line-grid-refiner-v1",
                                          "implementationSha256": p.digest(p.REPO / "src/grid.ts"),
                                          "regionExpansion": .12, "outputSize": 768,
                                          "classifierTileSize": 96, "maxCandidates": 4}}}
        with p.connect() as db:
            db.execute("INSERT INTO provider_manifests VALUES (?,?,?,?,?,0)",
                       (manifest["id"], manifest["capability"], manifest["runtime"],
                        p.canonical(manifest), p.identity(manifest)))
        return manifest

    def test_registry_is_capability_separated_and_hash_bound(self):
        registry = proposals.providers()
        self.assertEqual(registry["schema"], "chess-ocr-provider-registry/1")
        self.assertEqual({x["capability"] for x in registry["providers"]}, {"localization","labels"})
        self.assertEqual(registry["defaults"], {"localization": "fenshot-localizer-v1",
                                                "labels": "fenshot-labeler-v1",
                                                "board_reread": "fenshot-rectified-labeler-v1"})
        for provider in registry["providers"]:
            self.assertEqual(len(provider["manifest_sha256"]), 64)
        with p.connect() as db:
            manifests = {row["id"]: json.loads(row["body"]) for row in db.execute(
                "SELECT id,body FROM provider_manifests")}
        self.assertIsNone(manifests["fenshot-localizer-v1"]["artifact"])
        self.assertIsNotNone(manifests["fenshot-labeler-v1"]["artifact"])
        self.assertEqual(manifests["fenshot-rectified-labeler-v1"]["preprocessing"],
                         "four-corner-rgba768-bilinear/fenshot-gray32-v1")
        self.assertNotEqual(manifests["fenshot-localizer-v1"]["model"]["sha256"],
                            manifests["fenshot-labeler-v1"]["model"]["sha256"])
        future = {**manifests["fenshot-labeler-v1"], "id": "future-localizer",
                  "capability": "localization", "runtime": "chess-ocr-onnx-localizer-v1",
                  "preprocessing": "yolox-rgb-imagenet-v2"}
        with self.assertRaisesRegex(p.Invalid, "configuration required"):
            proposals.validate_manifest(future, allow_builtin=True)
        future["configuration"] = {
            "kind": "chess-ocr-onnx-localizer/1", "input": "images",
            "output": "predictions", "inputShape": [1,3,416,416],
            "proposalScoreThreshold": .01, "calibratedAcceptanceThreshold": 1,
            "nmsIou": .65, "refinement": {
                "id": "nine-line-grid-refiner-v1",
                "implementationSha256": p.digest(p.REPO / "src/grid.ts"),
                "regionExpansion": .12, "outputSize": 768, "classifierTileSize": 96,
                "maxCandidates": 4,
            },
        }
        proposals.validate_manifest(future, allow_builtin=True)
        with p.connect() as db:
            db.execute("INSERT INTO provider_manifests VALUES (?,?,?,?,?,0)",
                       (future["id"], future["capability"], future["runtime"],
                        p.canonical(future), p.identity(future)))
        self.assertIn("future-localizer", {item["id"] for item in proposals.providers()["providers"]})

    def test_v2_metrics_are_timed_and_corrections_are_derived(self):
        board = {"corners": [[0,0],[160,0],[160,160],[0,160]],
                 "labels": ["."]*64, "orientation": "white-bottom"}
        final = {**board, "labels": ["K"] + ["."]*63}
        timing = {"schema": "chess-ocr-review-timing/2", "total_active_seconds": 42,
                  "geometry_active_seconds": 10, "entry_active_seconds": 20,
                  "verification_active_seconds": 12, "mode": "assisted",
                  "applied_reread": {"request_id": "a"*64,
                                     "provider_id": "fenshot-rectified-labeler-v1"}}
        metric = proposals.review_metrics({"boards": [final]},
            {"proposal_base": [board], "proposal_run": None, "touched": {}}, 42, timing)
        self.assertEqual(metric["schema"], "chess-ocr-review-metrics/2")
        self.assertEqual(metric["proposal_to_final_corrections"], 1)
        self.assertEqual(metric["verification_active_seconds"], 12)
        self.assertEqual(metric["mode"], "assisted")
        legacy = proposals.review_metrics({"boards": [final]},
            {"proposal_base": [board], "proposal_run": None, "touched": {}}, 42)
        self.assertEqual(legacy["schema"], "chess-ocr-review-metrics/1")
        self.assertNotIn("total_active_seconds", legacy)

    def test_classifier_diagnostic_uses_only_exact_public_train_and_prelaunch_blocks(self):
        board = {"corners": [[0,0],[160,0],[160,160],[0,160]],
                 "labels": ["."]*64, "orientation": "white-bottom"}
        content = p.canonical({"kind": "boards", "complete_page": True, "boards": [board]})
        with p.connect() as db:
            db.execute("UPDATE samples SET revision=1,annotation=?,accepted=1 WHERE id=?",
                       (content,self.train))
            db.execute("INSERT INTO reviews(sample,revision,content,reviewer,human,seconds,decision,at) VALUES (?,?,?,?,?,?,?,?)",
                       (self.train,1,content,"human",1,10,"correction",1))
            source = json.loads(db.execute("SELECT body FROM sources WHERE id='train'").fetchone()[0])
            source["private"] = False
            db.execute("UPDATE sources SET body=? WHERE id='train'", (p.canonical(source),))
        called = []
        def execute(sample, board_index, corners, manifest, diagnostic_id, stop_path):
            called.append(sample["id"])
            labels = ["P"] + ["."]*63
            probabilities = [[0,1] + [0]*11] + [[1] + [0]*12 for _ in range(63)]
            return {"labels": labels, "probabilities": probabilities,
                    "timings": {"totalMs": 2}}
        result = proposals.classifier_diagnostic(execute=execute)
        self.assertEqual(called, [self.train])
        self.assertEqual((result["boards"],result["wrong_squares"]),(1,1))
        with p.connect() as db:
            self.assertEqual(db.execute("SELECT annotation FROM samples WHERE id=?",
                                        (self.train,)).fetchone()[0], content)
        report = p.read_json(p.REPO / result["report"])
        self.assertFalse(report["qualification_used"])
        self.assertFalse(report["development_used"])
        self.assertEqual(report["diagnostic_code_sha256"], p.digest(proposals.__file__))
        self.assertEqual(report["groups"][0]["wrong_squares"], 1)
        blocker = proposals.classifier_prelaunch()
        self.assertEqual(blocker["state"], "blocked")
        self.assertFalse(blocker["launch_manifest_created"])
        self.assertFalse(blocker["qualification_accessed"])
        self.assertEqual(blocker["prelaunch_code_sha256"], p.digest(proposals.__file__))

    def test_missing_square_evidence_must_remain_uncertain(self):
        with p.connect() as db:
            provider_bodies = [json.loads(row[0]) for row in db.execute(
                "SELECT body FROM provider_manifests WHERE id IN "
                "('fenshot-localizer-v1','fenshot-labeler-v1') ORDER BY capability")]
        result = {"schema": proposals.PROPOSAL_SCHEMA, "runId": "a"*64,
                  "sampleId": self.train, "revision": 0,
                  "imageSha256": p.digest(p.local_path(f"pages/{self.train}.png")),
                  "status": "ok", "warnings": [], "providers": provider_bodies,
                  "timings": {"totalMs": 1}, "boards": [{"id": "board",
                      "corners": [[0,0],[160,0],[160,160],[0,160]],
                      "labels": ["."]*64, "orientation": "unknown",
                      "probabilities": [None]*64, "uncertain": [False]*64}]}
        with self.assertRaisesRegex(p.Invalid, "missing proposal evidence"):
            proposals.validate_result(result, 160, 160)

    def test_train_scope_freezes_inputs_and_excludes_qualification(self):
        with patch.object(proposals, "_launch", side_effect=lambda run: {"state": "starting", "run_id": run}):
            result = proposals.create_run("fenshot-localizer-v1", "fenshot-labeler-v1", "train-pending", 10)
        with p.connect() as db:
            body = json.loads(db.execute("SELECT body FROM proposal_runs WHERE id=?", (result["run_id"],)).fetchone()[0])
        self.assertEqual([sample["id"] for sample in body["samples"]], [self.train])
        self.assertNotIn(self.qualification, p.canonical(body))
        with p.connect() as db:
            db.execute("UPDATE proposal_runs SET state='complete'")
        with self.assertRaisesRegex(p.Invalid, "exclude qualification"):
            proposals.create_run("fenshot-localizer-v1", "fenshot-labeler-v1", "qualification", 1)

    def test_development_scope_is_frozen_before_inference_and_excludes_qualification(self):
        with patch.object(proposals, "_launch", side_effect=lambda run: {"state": "starting", "run_id": run}):
            result = proposals.create_run("fenshot-localizer-v1", "fenshot-labeler-v1", "dev-pending", 10)
        with p.connect() as db:
            body = json.loads(db.execute("SELECT body FROM proposal_runs WHERE id=?", (result["run_id"],)).fetchone()[0])
        self.assertEqual([sample["id"] for sample in body["samples"]], [self.development])
        self.assertNotIn(self.qualification, p.canonical(body))

    def test_board_reread_binds_draft_geometry_provider_and_forbids_qualification(self):
        with p.connect() as db:
            db.execute("""CREATE TABLE web_drafts(sample TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                       image_sha TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL)""")
            image_sha = db.execute("SELECT sha FROM samples WHERE id=?", (self.train,)).fetchone()[0]
            board = {"corners": [[0,0],[160,0],[160,160],[0,160]],
                     "labels": ["."]*64, "orientation": "unknown"}
            draft = {"boards": [board], "kind": "boards", "reviewer": "", "human": False,
                     "complete": False, "elapsed_seconds": 0, "proposal_base": [],
                     "proposal_run": None, "touched": {"boards": [], "corners": [],
                     "squares": [], "corrections": []}}
            db.execute("INSERT INTO web_drafts VALUES (?,?,?,?,?)",
                       (self.train,0,image_sha,1,p.canonical(draft)))
        request = {"sample_id": self.train, "revision": 0, "image_sha256": image_sha,
                   "draft_version": 1, "board_index": 0, "corners": board["corners"],
                   "labeler": "fenshot-rectified-labeler-v1"}
        with patch.object(proposals, "_launch_board_reread",
                          side_effect=lambda value: {"schema": proposals.REREAD_SCHEMA,
                                                     "request_id": value, "state": "starting"}):
            started = proposals.create_board_reread(request)
        with p.connect() as db:
            row = db.execute("SELECT body FROM board_rereads WHERE id=?", (started["request_id"],)).fetchone()
            body = json.loads(row[0])
            provider = body["labeler"]["manifest"]
            result = {"schema": proposals.REREAD_SCHEMA, "requestId": started["request_id"],
                      "sampleId": self.train, "revision": 0, "imageSha256": image_sha,
                      "draftVersion": 1, "boardIndex": 0, "corners": board["corners"],
                      "labels": ["P"] + ["."]*63, "probabilities": [None]*64,
                      "uncertain": [True]*64, "provider": provider, "warnings": [],
                      "timings": {"totalMs": 1}}
            proposals.validate_reread_result(result, body, 160, 160)
            db.execute("UPDATE board_rereads SET state='complete',result=? WHERE id=?",
                       (p.canonical(result), started["request_id"]))
        applied = proposals.apply_board_reread({"request_id": started["request_id"],
                  "sample_id": self.train, "revision": 0, "image_sha256": image_sha,
                  "draft_version": 1, "board_index": 0, "corners": board["corners"]})
        self.assertEqual(applied["result"]["labels"][0], "P")
        with p.connect() as db:
            db.execute("UPDATE web_drafts SET version=2 WHERE sample=?", (self.train,))
        with self.assertRaisesRegex(p.Invalid, "stale for this draft"):
            proposals.apply_board_reread({"request_id": started["request_id"],
                      "sample_id": self.train, "revision": 0, "image_sha256": image_sha,
                      "draft_version": 2, "board_index": 0, "corners": board["corners"]})
        with self.assertRaisesRegex(p.Invalid, "draft changed"):
            proposals.apply_board_reread({"request_id": started["request_id"],
                      "sample_id": self.train, "revision": 0, "image_sha256": image_sha,
                      "draft_version": 1, "board_index": 0, "corners": board["corners"]})

        with p.connect() as db:
            qualification_sha = db.execute("SELECT sha FROM samples WHERE id=?", (self.qualification,)).fetchone()[0]
            db.execute("INSERT INTO web_drafts VALUES (?,?,?,?,?)",
                       (self.qualification,0,qualification_sha,1,p.canonical(draft)))
        with self.assertRaisesRegex(p.Invalid, "TRAIN and DEV"):
            proposals.create_board_reread({**request, "sample_id": self.qualification,
                                           "image_sha256": qualification_sha})

    def test_board_reread_executes_the_pinned_runner_on_exact_geometry(self):
        with p.connect() as db:
            db.execute("""CREATE TABLE web_drafts(sample TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                       image_sha TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL)""")
            image_sha = db.execute("SELECT sha FROM samples WHERE id=?", (self.train,)).fetchone()[0]
            board = {"corners": [[0,0],[160,0],[160,160],[0,160]],
                     "labels": ["."]*64, "orientation": "unknown"}
            draft = {"boards": [board], "kind": "boards", "reviewer": "", "human": False,
                     "complete": False, "elapsed_seconds": 0, "proposal_base": [],
                     "proposal_run": None, "touched": {"boards": [], "corners": [],
                     "squares": [], "corrections": []}}
            db.execute("INSERT INTO web_drafts VALUES (?,?,?,?,?)",
                       (self.train,0,image_sha,1,p.canonical(draft)))
        request = {"sample_id": self.train, "revision": 0, "image_sha256": image_sha,
                   "draft_version": 1, "board_index": 0, "corners": board["corners"],
                   "labeler": "fenshot-rectified-labeler-v1"}
        with patch.object(proposals, "_launch_board_reread",
                          side_effect=lambda value: {"schema": proposals.REREAD_SCHEMA,
                                                     "request_id": value, "state": "starting"}):
            started = proposals.create_board_reread(request)
        result = proposals.run_board_reread(started["request_id"])
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual(len(result["result"]["labels"]), 64)
        self.assertEqual(result["result"]["corners"], board["corners"])

    def test_development_reference_freeze_is_exact_pristine_and_provider_isolated(self):
        samples = self.reference_samples()
        result = proposals.freeze_development_reference(samples)
        self.assertEqual((result["state"], len(result["samples"]), len(result["review_links"])),
                         ("frozen", 6, 6))
        self.assertEqual(proposals.freeze_development_reference(list(reversed(samples)))["state"],
                         "already-frozen")
        with p.connect() as db:
            _, gate, _ = proposals._load_reference_gate(db)
            self.assertEqual([len(component["samples"]) for component in gate["components"]], [2,2,2])
            eligible = proposals._selected_samples(db, "dev-pending", 20)
        self.assertNotEqual(eligible, [])
        self.assertTrue(all(item["id"] not in samples for item in eligible))
        with self.assertRaisesRegex(p.Invalid, "reference-first"):
            proposals.create_board_reread({"sample_id": samples[0], "revision": 0,
                "image_sha256": p.digest(p.local_path(f"pages/{samples[0]}.png")),
                "draft_version": 1, "board_index": 0,
                "corners": [[0,0],[160,0],[160,160],[0,160]],
                "labeler": "fenshot-rectified-labeler-v1"})
        with p.connect() as db:
            metadata = p.meta(db, proposals.REFERENCE_META)
        p.atomic(p.local_path(metadata["path"]), b"{}\n")
        with p.connect() as db:
            self.assertIn("development-reference-integrity", p.validate(db)["errors"])

    def test_development_reference_freeze_rejects_prior_proposals_corruption_and_lineage_leakage(self):
        samples = self.reference_samples()
        with self.assertRaisesRegex(p.Invalid, "excludes TRAIN and qualification"):
            proposals.freeze_development_reference(samples[:5] + [self.qualification])
        body = {"samples": [{"id": samples[0]}]}
        with p.connect() as db:
            db.execute("INSERT INTO proposal_runs VALUES (?,?,?,?,?,NULL)",
                       ("a"*64, "failed", p.canonical(body), 0, 0))
        with self.assertRaisesRegex(p.Invalid, "provider run"):
            proposals.freeze_development_reference(samples)
        with p.connect() as db:
            db.execute("DELETE FROM proposal_runs")
        p.atomic(p.local_path(f"pages/{samples[0]}.png"), b"corrupt")
        with self.assertRaisesRegex(p.Invalid, "pristine and hash-valid"):
            proposals.freeze_development_reference(samples)

        # Restore the procedural page, then introduce a TRAIN source sharing a
        # selected artwork component. The gate must reject the split edge.
        p.atomic(p.local_path(f"pages/{samples[0]}.png"),
                 p.local_path(f"originals/{samples[0].removesuffix('-1')}.png").read_bytes())
        self.sample("leaking-train", "train", "component-0")
        with self.assertRaisesRegex(p.Invalid, "crosses another split"):
            proposals.freeze_development_reference(samples)

    def test_development_reference_comparison_scores_all_boards_and_sets_default(self):
        samples = self.reference_samples()
        proposals.freeze_development_reference(samples)
        self.accept_reference(samples, multiple=True)
        candidate = self.v2_manifest()
        seen = []

        def execute(sample, board_index, corners, manifest, _comparison_id, _stop_path):
            seen.append((sample["id"], board_index, corners, manifest["preprocessing"]))
            labels = ["."] * 64
            probabilities = [[1.0] + [0.0] * 12 for _ in range(64)]
            if manifest["id"] == "fenshot-rectified-labeler-v1":
                labels[0] = labels[1] = "P"
                probabilities[0] = probabilities[1] = [0.01, 0.99] + [0.0] * 11
            else:
                labels[0] = "P"
                probabilities[0] = [0.011, 0.989] + [0.0] * 11
            return {"labels": labels, "probabilities": probabilities,
                    "warnings": [], "timings": {"totalMs": 1}}

        result = proposals.compare_development_reference(candidate["id"], execute=execute)
        self.assertEqual(result["winner"], candidate["id"])
        self.assertEqual(len(seen), 14)
        self.assertTrue(all(item[2] == [[0,0],[160,0],[160,160],[0,160]] for item in seen))
        self.assertEqual({item[3] for item in seen}, {
            "four-corner-rgba768-bilinear/fenshot-gray32-v1",
            "nine-line-grid-refiner-v1/rgb768-bilinear/rgb96-imagenet-v1",
        })
        self.assertEqual(result["metrics"]["fenshot-rectified-labeler-v1"], {
            "mismatched_squares": 14, "confidently_wrong_squares_at_0_99": 14, "boards": 7})
        self.assertEqual(result["metrics"][candidate["id"]], {
            "mismatched_squares": 7, "confidently_wrong_squares_at_0_99": 0, "boards": 7})
        self.assertEqual(proposals.providers()["defaults"]["board_reread"], candidate["id"])
        self.assertEqual(proposals.compare_development_reference(candidate["id"], execute=execute)["state"],
                         "already-complete")
        self.assertEqual(len(seen), 14)
        with p.connect() as db:
            db.execute("UPDATE samples SET revision=2 WHERE id=?", (samples[0],))
        self.assertEqual(proposals.providers()["defaults"]["board_reread"],
                         "fenshot-rectified-labeler-v1")

    def test_development_reference_exact_tie_chooses_fenshot(self):
        samples = self.reference_samples()
        proposals.freeze_development_reference(samples)
        self.accept_reference(samples)
        candidate = self.v2_manifest()

        def tied(*_args):
            return {"labels": ["."] * 64, "probabilities": [[1.0] + [0.0] * 12] * 64,
                    "warnings": [], "timings": {"totalMs": 1}}

        result = proposals.compare_development_reference(candidate["id"], execute=tied)
        self.assertEqual(result["winner"], "fenshot-rectified-labeler-v1")
        self.assertEqual(proposals.providers()["defaults"]["board_reread"],
                         "fenshot-rectified-labeler-v1")

    def test_development_reference_failures_are_recorded_and_need_repair_acknowledgement(self):
        samples = self.reference_samples()
        proposals.freeze_development_reference(samples)
        self.accept_reference(samples)
        candidate = self.v2_manifest()

        def fail(message):
            def execute(*_args):
                raise p.Invalid(message)
            return execute

        with self.assertRaisesRegex(p.Invalid, "provider failed"):
            proposals.compare_development_reference(candidate["id"], execute=fail("provider failed"))
        self.assertEqual(proposals.development_reference_status()["comparisons"][0]["state"], "failed")
        with self.assertRaisesRegex(p.Invalid, "--after-repair"):
            proposals.compare_development_reference(candidate["id"], execute=fail("cancelled"))
        with self.assertRaisesRegex(p.Invalid, "cancelled"):
            proposals.compare_development_reference(candidate["id"], after_repair=True,
                                                     execute=fail("comparison cancelled"))
        self.assertEqual(proposals.development_reference_status()["comparisons"][0]["state"], "cancelled")
        with self.assertRaisesRegex(p.Invalid, "timeout"):
            proposals.compare_development_reference(candidate["id"], after_repair=True,
                                                     execute=fail("provider timeout"))
        status = proposals.development_reference_status()
        self.assertEqual(status["comparisons"][0]["state"], "timeout")
        self.assertIsNone(status["default"])

    def test_stale_heartbeat_run_is_explicitly_resumable(self):
        with patch.object(proposals, "_launch", side_effect=lambda run: {"state": "starting", "run_id": run}):
            result = proposals.create_run("fenshot-localizer-v1", "fenshot-labeler-v1", "train-pending", 1)
        with p.connect() as db:
            db.execute("UPDATE proposal_runs SET state='running',heartbeat=0 WHERE id=?", (result["run_id"],))
        self.assertEqual(proposals.status()["runs"][0]["state"], "heartbeat-stale-resume-required")
        with patch.object(proposals, "_launch", side_effect=lambda run: {"state": "running", "run_id": run}):
            resumed = proposals.resume(result["run_id"])
        self.assertEqual(resumed["state"], "running")

    def test_only_current_hash_bound_results_are_exposed(self):
        with p.connect() as db:
            provider_bodies = [json.loads(row[0]) for row in db.execute(
                "SELECT body FROM provider_manifests WHERE id IN ('fenshot-localizer-v1','fenshot-labeler-v1') ORDER BY capability")]
        result = {"schema": proposals.PROPOSAL_SCHEMA, "runId": "a"*64, "sampleId": self.train,
                  "revision": 0, "imageSha256": p.digest(p.local_path(f"pages/{self.train}.png")),
                  "status": "unsupported", "boards": [], "warnings": [], "providers": provider_bodies,
                  "timings": {"totalMs": 1}}
        with p.connect() as db:
            db.execute("INSERT INTO proposal_runs VALUES (?,?,?,?,?,NULL)",
                       ("a"*64,"complete",p.canonical({}),0,0))
            db.execute("INSERT INTO proposal_results VALUES (?,?,?,?,?,?)",
                       ("a"*64,self.train,0,result["imageSha256"],p.canonical(result),0))
        self.assertEqual(len(proposals.sample_results(self.train)["results"]), 1)
        with p.connect() as db:
            db.execute("UPDATE samples SET revision=1 WHERE id=?", (self.train,))
        self.assertEqual(proposals.sample_results(self.train)["results"], [])

    def test_deferral_is_bounded_stale_safe_and_never_accepts(self):
        payload = {"sample_id": self.train, "revision": 0,
                   "image_sha256": p.digest(p.local_path(f"pages/{self.train}.png")),
                   "reason": "extensive-repair", "elapsed_seconds": 12, "proposal_run": None}
        self.assertEqual(proposals.defer(payload)["state"], "deferred")
        with p.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM review_deferrals").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT accepted FROM samples WHERE id=?", (self.train,)).fetchone()[0], 0)
        with self.assertRaisesRegex(p.Invalid, "invalid deferral"):
            proposals.defer({**payload, "reason": "free form"})
        with self.assertRaisesRegex(p.Invalid, "stale deferral"):
            proposals.defer({**payload, "revision": 1})

    def test_exact_fenshot_wasm_runner_emits_hash_bound_result(self):
        page = p.local_path(f"pages/{self.train}.png")
        image = p.pillow().new("RGB", (192, 192), "white")
        draw = ImageDraw.Draw(image)
        for row in range(8):
            for column in range(8):
                value = 32 if (row + column) % 2 else 224
                draw.rectangle((32 + column * 16, 32 + row * 16,
                                47 + column * 16, 47 + row * 16),
                               fill=(value, value, value))
        image.save(page)
        with p.connect() as db:
            db.execute("UPDATE samples SET sha=?,width=192,height=192 WHERE id=?",
                       (p.digest(page), self.train))
        with patch.object(proposals, "_launch", side_effect=lambda run: {"state": "starting", "run_id": run}):
            run = proposals.create_run("fenshot-localizer-v1", "fenshot-labeler-v1", "train-pending", 1)
        proposals._run_child(run["run_id"], self.train)
        result = p.read_json(p.local_path(f"proposals/staging/{run['run_id']}/{self.train}/result.json"))
        self.assertEqual(result["schema"], proposals.PROPOSAL_SCHEMA)
        self.assertEqual(result["sampleId"], self.train)
        self.assertEqual(result["imageSha256"], p.digest(p.local_path(f"pages/{self.train}.png")))
        self.assertEqual(result["status"], "ok")
        self.assertTrue(all(len(probabilities) == 13
                            for probabilities in result["boards"][0]["probabilities"]))


if __name__ == "__main__":
    unittest.main()
