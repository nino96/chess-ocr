# Private development reference-first gate

Status: active

Owner decision, 2026-09-10; owned by issue #2.

Three of the six authorized private inbox PDFs become three separate development
components: clean modern grayscale, older degraded scan, and modern color. Select
12 uniformly distributed pages from each component without recognition, then
choose the first two suitable diagram-bearing pages from each. Freeze those six
page identities and hashes before any provider executes. The human reviews the
whole page, exact geometry, orientation, and all 64 squares without proposals.

The other three PDFs remain unadmitted. They may later be considered for TRAIN
only after prospective rights, hash, and lineage review. A PDF related to a frozen
development component cannot enter TRAIN, and related unused PDFs move together
as one component. Frozen development pages never become training inputs.

Every submitted board must declare `white-bottom` or `black-bottom`. Drafts and
machine proposals may retain `unknown`; pages without complete boards need no
orientation. The browser identifies the first unresolved board and focuses its
orientation control instead of submitting it.

After the six human references are accepted, run unchanged FENShot and retained
v2 against every saved board using the exact same reviewer-supplied four corners.
Choose the local `Re-read this board` default by, in order:

1. fewer mismatched squares;
2. fewer confidently wrong squares at confidence at least 0.99;
3. FENShot on an exact tie.

The comparison is private, local, hash-bound, bounded by the existing two-hour
proposal-comparison allocation, and read-only with respect to accepted truth. Its
winner is annotation assistance only: it neither promotes a model nor scores or
enumerates qualification. A changed reference, provider, refiner, image, report,
or annotation invalidates the selected default.

Afterward, test the winning provider on one additional DEV page using manual
geometry, then reopen TRAIN for one five-to-ten-minute assisted batch only if the
whole-page check finds no missed boards and timing improves enough to justify it.
No GPU run, qualification scoring, model promotion, issue #18 work, private-data
publication, or automatic admission follows from this decision.

Future synthetic asset additions are selected by missing visual appearance, not
raw set count. Each piece set still needs artifact-specific rights review and
renderer fidelity checks. Synthetic blur, resampling, JPEG, ink spread, broken
strokes, grain, contrast, bleed-through, lighting, and modest geometry are
calibrated from inspected TRAIN pages. The frozen reference pages do not tune the
synthetic recipe before this comparison. A DEV-observed gap can motivate a later
prospective recipe change, whose generalization is judged only on untouched
qualification after candidate freeze.
