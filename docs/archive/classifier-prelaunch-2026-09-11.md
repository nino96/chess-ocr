# Classifier-only prelaunch record — 2026-09-11

Record produced on host gx10-b210 from implementation commit
`918c4a6d9f829e215c5a356ed10dd0daee270aa7`, 2026-09-11. Nothing in this file is
current. Raw classifier, prelaunch, intake and fidelity evidence remains under
ignored `work/`; it is local-only and not reproducible from this repository.

## Scope and review evidence

This package held accepted reviewer quadrilaterals fixed and ran no localization
or detector comparison. It requested no additional annotation and did not access
DEV or qualification for classifier inference. Accepted annotations and immutable
review history were not changed.

The existing accepted TRAIN reviews for the two colored pages have v1 active-time
records of 259.988 and 59.210 seconds. Proposal application in that workflow reset
the accumulated timer, so those numbers cannot support a scratch-versus-assisted
timing comparison. The accepted annotations remain valid; only the timing
comparison is inconclusive.

## Exact-geometry classifier diagnostic

The code-bound FENShot diagnostic selected 26 accepted public TRAIN pages, of
which 17 contained 18 boards. It used exact accepted geometry and produced this
artwork breakdown:

| Artwork condition | Boards | Exact boards | Wrong squares | Confident wrong at 0.99 |
| --- | ---: | ---: | ---: | ---: |
| Historic scanned/hatching artwork | 16 | 2 | 28 | 0 |
| Colored digital artwork | 2 | 1 | 1 | 0 |
| **Total** | **18** | **3** | **29** | **0** |

The provider-manifest SHA-256 was
`92f3fe1ed2cd30ed56e20aa3f30bea3598f421bd77f0a644c5eeb4a3e08572bd` and the
diagnostic code SHA-256 was
`0ac50b27e05191a0cf3edaff06300cbdd7a9362298a005e5e299400ba7e907ef`.
The final diagnostic ID was
`04f2687d74ebd67c42cafea041553cec4001c17d2c5ddde81045c752c4a2be0f`; its
local report SHA-256 was
`059a4bc30b986f6e0b423953d8b9eb22b83465e60d8780b18714a4ab4f95a14b`.
An earlier run lacked the diagnostic-code binding and was superseded. Both runs
reserved 810 CPU seconds; reusing the final identity added zero reservation.

## Data, rights and launch blockers

The colored artwork resembles the David Benbennick PNG chess-tile family. The
[source PNG record](https://commons.wikimedia.org/wiki/File:Chess_tile_pd.png)
documents a TeX-font-derived raster workflow and a public-domain dedication, but
also warns that raster font renderings may be copyrightable outside the United
States. The available [SVG pawn record](https://commons.wikimedia.org/wiki/File:Chess_tile_pd.svg)
is a later conversion. The exact 2006 PDF-to-asset lineage, all twelve embedded
piece identities and a complete jurisdiction-safe license inventory were not
verified. No artwork was acquired or admitted, and no silent substitute was used.

The hash-only private intake plan found six direct PDFs: three already admitted
and three unadmitted with training permission and lineage still unknown. No
private filename, path, content, page or hash is published here. Nothing was
ingested automatically.

The classifier prelaunch report remained blocked at 26 accepted TRAIN pages, 18
boards and two independent artwork groups, against the existing gates of at least
300 boards and six groups. Its input-set SHA-256 was
`41fbbc2ea874c02f1499878dc8fb9383ea66f2789f5e75b64362fad62af223e1` and its
local report SHA-256 was
`946ee3a53b6ed6b80439de3cfac334eec8f180958a56abff7bafe2a4af4222bb`.
No classifier launch manifest was created and no GPU was initialized.

Synthetic seed v1 remained complete and unchanged at 12,000 pages and 15,923
training boards (16,365 total board equivalents), below the existing 20,000
ceiling. A current-host independent fidelity rerun failed: 36 of 39 calibration
controls and 58 of 67 other controls exceeded their unchanged MAE ceilings, and
the effect audit found one identity ambiguity. One bounded screenshot-paint
synchronization diagnosis reproduced the same failure and was reverted. The
failed local report SHA-256 was
`d635247452c6763a5516fb6d49d39ca5b129c7f04e2685826f96a4d3c8ef8b20`.
No threshold was weakened, no supplement was initialized and no synthetic job
was launched.

## Verification on this host

- `work/dataset-venv/bin/python -m unittest` over the dataset, proposal, reset,
  server, synthetic-effect, synthetic-job and classifier-preprocessing modules:
  99 passed, with the documented dataset-environment NumPy parity check skipped.
- `pnpm run check`: strict TypeScript, formatting, source/privacy protection and
  documentation links passed.
- `pnpm test`: 72 tests passed. This includes unchanged detector contract
  regressions, not a detector experiment.
- `pnpm run build`: production build and eight-asset offline integrity manifest
  passed.
- `pnpm run test:dataset-review`: three Chromium integration tests passed.
- `pnpm run dataset validate`: zero validation errors; recognition and dataset
  delivery remained unqualified.
- `node scripts/synthetic-fidelity.mjs` completed 91 pages and 106 controls;
  `python/synthetic_fidelity.py` then failed closed as reported above.
- Revised candidate verification was not run because the gate blocked creation
  of a new classifier manifest and the existing paired verifier necessarily
  initializes a detector candidate.

No cloud service, paid API, private publication, model promotion or unattended
generation was used.
