# Local ChessQ V6 candidate screen

Status: active

Owner direction recorded 2026-11-30 for issues #2 and #3.

- The project may use ChessQ V6 only under its PolyForm Noncommercial terms. It
  remains a local evaluation candidate; no commercial use, model redistribution,
  model publication, hosted recognition service, or bundle release is authorized.
- FENShot 0.1.4 remains the shipped default and the unchanged paired control. A
  candidate result cannot change that default, close issue #3, or make a product
  quality claim.
- Screen Nano first, using exact human-reviewed board geometry. Screen Lite only
  if Nano produces a measured failure for which Lite's larger input is a plausible
  bounded explanation. Do not substitute the public ChessQ website or upload
  private, copyrighted or diagnostic inputs to it.
- Admit each selected artifact separately before acquisition: immutable revision,
  direct URL, byte hash and size, license/model-card evidence, notice, tensor
  contract, preprocessing, orientation behavior and safe local storage location.
  A model listing does not prove the actual V6 ONNX contract or browser support.
- The paired screen has three reported scopes: exact reviewed grids (piece
  recognition), label-preserving loose crops (crop tolerance), and original full
  pages including multi-board and negative pages (end-to-end behavior). Every
  scope compares unchanged FENShot on identical decoded inputs. Exact-grid scores
  never stand in for localization.
- Before a browser-facing experiment, independently verify native inference,
  ONNX Runtime Web/WASM execution, preprocessing/output equivalence and local
  cancellation/integrity behavior. All artifacts, raw inputs and results stay in
  ignored storage; only reviewed aggregate evidence may be committed.
- #2 continues to collect, review and split real source-diverse pages. Detector
  and grid-refiner work proceeds independently on those pages, with its own
  frozen dataset, budget, metrics and promotion evidence. No ground-truth board
  bounds may be used to claim detector or end-to-end improvement.
- The historical MobileNetV3/YOLOX synthetic candidate, its source and its failed
  or incomplete evidence are retained. Do not launch its classifier training or
  erase its history merely because a new candidate is being screened.

This supersedes the classifier-first sequencing in
[scratch-first classifier prelaunch](2026-09-11-scratch-first-classifier-prelaunch.md).
Its manual-review, privacy, dataset and qualification protections remain in force.
