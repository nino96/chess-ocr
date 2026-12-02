# Assisted dataset review

This is the issue #2 design and operating contract for machine-assisted review.
It implements proposal tooling; it does not make a model prediction ground truth,
complete the source-diverse dataset, or qualify recognition.

## Provider separation

- Board localization and 64-square labeling are separate capabilities. The
  dashboard selects one registered provider for each, so a localizer can be
  compared or replaced without coupling it to a label model.
- Provider selection uses immutable, validated
  `chess-ocr-provider-manifest/1` records. A manifest selects a reviewed runtime
  identifier and binds its implementation/model SHA-256, preprocessing identity
  and resource limits. It cannot name executable plugin code, a URL, or a remote
  service.
- The default pair is the unchanged FENShot 0.1.4 localizer and tile classifier.
  `classical-grid-v1` is the second localization candidate for the bounded
  comparison. FENShot localization is bound to the installed detector/preprocessor
  code; labeling is bound to the exact ONNX bytes.
- A new review explicitly begins with **Start empty** or **Apply proposal**.
  Scratch entry is the default; loading or switching a proposal preserves the
  current draft and displays the candidate for comparison. Replacing an edited
  board is an explicit, confirmed per-board action and remains undoable. Applying
  a proposal clears the human-review declarations and current verification pass,
  but preserves total active time.
- Proposal jobs can use TRAIN pages, or prospectively assigned development pages
  for the bounded promotion comparison. They never enumerate qualification,
  change annotations, accept pages, infer orientation, legalize a position, or
  invent FEN fields. One human pixel review independent of the proposal remains
  the only acceptance path; a second reviewer is optional.
- The classical provider receives only a small nonqualification smoke screen; it
  is a cheap diagnostic/fallback, not a promotion contender. The meaningful
  identical-input human comparison is the issue #3 candidate versus unchanged
  FENShot, within the existing ceiling of 100 nonqualification pages/two CPU hours.
  Promotion uses human time, missed/false boards, corner displacement and piece
  corrections—not model confidence or successful examples alone.

## Provider and result contracts

Built-in provider IDs are:

| Capability   | Provider                       | Runtime                                                                  |
| ------------ | ------------------------------ | ------------------------------------------------------------------------ |
| Localization | `fenshot-localizer-v1`         | unchanged FENShot grid detector                                          |
| Localization | `classical-grid-v1`            | deterministic multi-grid evidence                                        |
| Labels       | `fenshot-labeler-v1`           | unchanged FENShot ONNX tile classifier                                   |
| Labels       | `fenshot-rectified-labeler-v1` | FENShot labels after exact reviewer-supplied quadrilateral rectification |

`chess-ocr-onnx-localizer-v1` and `chess-ocr-onnx-labeler-v1` are executable fixed
adapters. They accept only explicitly registered manifests under ignored `work/`
or `artifacts/`, separately verify detector and classifier bytes, bind tensor
contracts, thresholds, preprocessing, refinement identity and limits, and create
two WASM sessions in the detached runner. They are not dynamic module loaders.
Changing an artifact or the refiner requires a new immutable provider ID.

`chess-ocr-dataset-proposal/1` binds each result to run ID, sample ID, sample
revision, source-image SHA-256, both complete manifests and measured runtime.
Boards keep original-image four-corner geometry, 64 image-row-major labels,
per-square 13-class probability evidence where available, uncertainty flags and
unknown orientation. Only results matching the current revision and image hash
are exposed to the editor.

Training remains owned by issue #3. These adapters expose only draft proposals;
they do not alter annotations or satisfy the real-development gate.

## Bounded job lifecycle

List providers, start a detached run, inspect it, request a bounded stop, and
resume a stopped run with:

```sh
pnpm run dataset proposals providers
pnpm run dataset proposals start --localizer fenshot-localizer-v1 --labeler fenshot-labeler-v1 --scope train-pending --max-pages 20
pnpm run dataset proposals status
pnpm run dataset proposals stop
pnpm run dataset proposals resume RUN_ID
```

Use `--after-repair` only after diagnosing a `needs-repair` run. Every attempt
reserves 45 CPU seconds in the existing dataset ledger, including failed attempts.
A run is capped at 100 pages and two hours. Work is persisted after each page;
inference runs outside the dataset writer lock, with short transactions for
attempt/result records. Status is resumable local state, so no AI turn needs to
poll it. The dashboard exposes the same start/status/stop surface.

The start command also accepts `dev-pending`, `dev-all`, or `accepted-dev` after
development sources are prospectively assigned. No command accepts qualification.

Proposal inputs, intermediate RGBA, results, manifests for local models and review
metrics remain under ignored dataset storage/SQLite. Reset refuses a live proposal
job, archives proposal staging with the dataset, clears run/result/review-assistance
records, and retains registered immutable provider manifests.

## Review workspace and evidence

The focused dashboard filters pending, proposed, deferred, ambiguous/partial,
accepted, or all pages. In the editor a reviewer can zoom, drag or keyboard-adjust
corners, use the piece palette, click or touch a square on the rectified 8×8 source
board, move among squares with arrows, enter a piece and advance, press Space to
advance unchanged, use the accessible selects, undo/redo, inspect uncertainty
highlighting, switch proposal pairs without losing edits, and defer a page with a
bounded reason. An optional five-minute session is a timebox only; it does not
auto-submit or weaken complete-page review.

After drawing or correcting a complete grid, **Re-read this board** can run a
registered exact-rectification labeler on that reviewer-supplied quadrilateral.
The request binds sample ID, revision, source-image hash, persisted draft version,
board index, corners and immutable provider identity. FENShot uses the shared
RGBA 768×768 quadrilateral rectification before its unchanged tile classifier;
the retained v2 adapter uses its registered exact classifier preprocessing.

The result remains a label-only proposal. **Apply re-read proposal** is explicit
and undoable, preserves geometry and total active time, and clears the human and
complete-page declarations plus the current post-proposal verification pass. A
page, draft or corner change makes the result stale. Cancellation and timeout
preserve existing labels. Re-read is limited to TRAIN and DEV and no provider
route accepts qualification.

The accepted review stores no probability payload in the human annotation.
Separate local `chess-ocr-review-metrics/2` evidence records total end-to-end
active time; geometry, scratch entry and current post-proposal verification time;
scratch or assisted mode; an applied re-read request/provider identity; the
proposal run; one-to-one board matches at polygon IoU 0.5; missed and false
boards; mean corner movement in pixels and square widths; automatically derived
proposal-to-final piece corrections; and touched controls. Existing v1 drafts and
metrics remain readable, and accepted annotation history is unchanged.
Deferral never accepts a page. There is no manual baseline to compare against:
the pages behind the earlier timing were destroyed in
[the test-isolation incident](archive/dataset-incident-2026-09-07.md), so no
paired accuracy comparison can be reconstructed from it.

The one bounded diagnostic run of both current localization paths is recorded in
[the 2026-09-07 assisted-review smoke record](archive/assisted-review-smoke-2026-09-07.md).
Its result was negative for both paths; neither is promoted on it.

## Private DEV exact-grid comparison

The [private reference-first decision](decisions/2026-09-10-private-dev-reference-gate.md)
uses six provider-free, human-accepted DEV pages to select only the local board
re-read helper. Register the retained v2 labeler manifest, verify the frozen gate,
then run the foreground comparison:

```sh
pnpm run dataset proposals register work/candidates/providers/RETAINED_V2_LABELER.json
pnpm run dataset proposals dev-reference-status
pnpm run dataset proposals compare-dev-reference --candidate RETAINED_V2_PROVIDER_ID
pnpm run dataset proposals stop-dev-reference
```

The stop command is for a comparison currently running in another terminal.
Each provider-board attempt reserves 45 CPU seconds, including failures, with an
aggregate ceiling of two hours and 64 accepted boards. The command verifies the
six-page/three-component membership, source and page hashes, current human review
history, exact saved corners, known orientations, absence of earlier provider
evidence, registered immutable manifests, retained refiner hash, and raster limits.
It runs FENShot and retained v2 on every accepted board; multiple boards on one
page remain separate paired cases.

The ignored report retains both raw label/probability results and chooses fewer
wrong squares, then fewer wrong squares at confidence at least 0.99, then FENShot
on an exact tie. A failed, cancelled, or timed-out comparison is recorded and
requires diagnosis plus `--after-repair` before another attempt. An unchanged
completed comparison is reused rather than rerun.

The winning registered labeler becomes the local default shown by **Re-read this
board**. Accepted annotations are never changed. If the gate, human truth, report,
provider, or refiner becomes stale or unavailable, the dashboard safely returns
to `fenshot-rectified-labeler-v1`. This selection is annotation assistance, not
model promotion, end-to-end development scoring, or qualification evidence.

## Classifier-only TRAIN diagnostic and prelaunch gate

The classifier diagnostic uses exact accepted reviewer geometry from public
TRAIN pages and runs only `fenshot-rectified-labeler-v1`. It does not run a
localizer or detector and does not read DEV or qualification rows. It groups
wrong-square evidence by recorded artwork and page condition. The command is
foreground, identity-bound, reusable and capped at 64 boards inside the dataset
compute ledger:

```sh
pnpm run dataset proposals classifier-diagnostic
pnpm run dataset proposals classifier-prelaunch
```

The prelaunch command reads accepted TRAIN coverage only. It writes a local
classifier blocker report until the existing real-data gate is met; it does not
initialize a GPU or weaken the gate. A frozen launch manifest remains a later
step after all dataset-separation and training prerequisites pass.
