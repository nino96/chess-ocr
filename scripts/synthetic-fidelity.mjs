// Independent DOM/CSS layout control for the canvas production renderer.
// Uses the same approved source bytes, but no production drawing/key/layout code.
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { chromium } from "@playwright/test";
import { createHash } from "node:crypto";
import { makeRecipe, renderBatch } from "./synthetic-render.mjs";
import { degradationRecipe } from "./synthetic-degradation.mjs";

const defaultSets = ["chessnut", "fantasy", "rhosgfx"];
const usage =
  "usage: node scripts/synthetic-fidelity.mjs [--sets <json-array>] [--output <relative-directory>]";
const args = process.argv.slice(2);
let sets = defaultSets;
let out = "work/dataset/bootstrap/fidelity";
for (let i = 0; i < args.length; i += 2) {
  if (args[i] === "--sets") sets = JSON.parse(args[i + 1] || "");
  else if (args[i] === "--output") out = args[i + 1] || "";
  else throw new Error(usage);
}
if (
  args.length % 2 ||
  !Array.isArray(sets) ||
  sets.length < 3 ||
  sets.length > 16 ||
  new Set(sets).size !== sets.length ||
  !sets.every(
    (set) => typeof set === "string" && /^[a-z0-9-]{1,40}$/.test(set),
  ) ||
  !/^work\/dataset\/bootstrap\/[a-z0-9-]+$/.test(out)
)
  throw new Error(usage);
await mkdir(out, { recursive: true });
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const generation = {
  renderer_sha256: sha(await readFile("scripts/synthetic-render.mjs")),
  control_sha256: sha(await readFile("scripts/synthetic-fidelity.mjs")),
  effects_sha256: sha(await readFile("scripts/synthetic-degradation.mjs")),
  perspective_sha256: sha(await readFile("scripts/synthetic-perspective.mjs")),
  sets,
};
const pieces = [
  ".",
  "P",
  "N",
  "B",
  "R",
  "Q",
  "K",
  "p",
  "n",
  "b",
  "r",
  "q",
  "k",
];
const ids = [
  null,
  "wP",
  "wN",
  "wB",
  "wR",
  "wQ",
  "wK",
  "bP",
  "bN",
  "bB",
  "bR",
  "bQ",
  "bK",
];
const recipes = [];
for (const set of sets) {
  for (const piece of pieces) {
    const recipe = makeRecipe(20260907, 1, sets);
    Object.assign(recipe, {
      index: 100000 + recipes.length,
      width: 960,
      height: 960,
      kind: "boards",
    });
    recipe.condition = {
      ...recipe.condition,
      coordinates: false,
      hatched: false,
      square_style: "grayscale",
      partial: false,
      degradation: degradationRecipe(0, 0),
    };
    recipe.boards = [
      {
        id: "control",
        set,
        labels: Array(64).fill(piece),
        corners: [
          [96, 96],
          [864, 96],
          [864, 864],
          [96, 864],
        ],
        orientation: "unknown",
        position_kind: "teaching-calibration",
        parent: `calibration-${set}-${pieces.indexOf(piece)}`,
      },
    ];
    recipes.push(recipe);
  }
}
// A deterministic mixed subset covers multi-board transforms, hatching, rotations,
// both orientations and sizes. Partial pages are rendered but not classifier truth.
for (let i = 0; i < 40; i++) recipes.push(makeRecipe(20260907, i, sets));
// Worst admitted 150px size: every class on both parities, all designs/effects.
for (const [setIndex, set] of sets.entries()) {
  for (let effect = 0; effect < 4; effect++) {
    const recipe = structuredClone(recipes[0]);
    Object.assign(recipe, {
      index: 300000 + setIndex * 4 + effect,
      width: 342,
      height: 342,
    });
    recipe.condition.degradation = degradationRecipe(20260907, effect);
    recipe.boards[0] = {
      ...recipe.boards[0],
      set,
      labels: Array.from(
        { length: 64 },
        (_, i) => pieces[Math.floor(i / 2) % 13],
      ),
      corners: [
        [96, 96],
        [246, 96],
        [246, 246],
        [96, 246],
      ],
      position_kind: "fidelity-effect-audit",
      parent: `fidelity-${set}-${effect}`,
    };
    recipes.push(recipe);
  }
}
const records = [];
for (let i = 0; i < recipes.length; i += 32) {
  records.push(
    ...(await renderBatch({
      recipes: recipes.slice(i, i + 32),
      outputDir: out,
      fidelity: true,
    })),
  );
}
const browser = await chromium.launch();
const controls = [];
try {
  const page = await browser.newPage({
    viewport: { width: 900, height: 900 },
    deviceScaleFactor: 1,
  });
  await page.route("**/*", (r) => r.abort());
  for (const record of records) {
    if (record.recipe.kind !== "boards") continue;
    for (let b = 0; b < record.recipe.boards.length; b++) {
      const board = structuredClone(record.recipe.boards[b]);
      board.corners = board.render_corners || board.corners;
      const side = Math.round(
        Math.hypot(
          board.corners[1][0] - board.corners[0][0],
          board.corners[1][1] - board.corners[0][1],
        ),
      );
      const cell = side / 8;
      const cells = [];
      for (let i = 0; i < 64; i++) {
        const glyph = ids[pieces.indexOf(board.labels[i])];
        const dark = (Math.floor(i / 8) + (i % 8)) % 2 === 1;
        const color = record.recipe.condition.square_style === "color";
        const bg = dark
          ? color
            ? "#b58863"
            : "#aaaaaa"
          : color
            ? "#f0d9b5"
            : "#f7f7f7";
        const data = glyph
          ? (
              await readFile(
                `work/dataset/bootstrap/assets/${board.set}/${glyph}.svg`,
              )
            ).toString("base64")
          : null;
        const x = (i % 8) * cell,
          y = Math.floor(i / 8) * cell;
        let hatch = "";
        if (dark && record.recipe.condition.hatched) {
          const lines = [];
          for (let h = -1; h <= 1; h += 0.18)
            lines.push(
              `<path d="M ${x + h * cell} ${y + cell} L ${x + (h + 1) * cell} ${y}"/>`,
            );
          hatch = `<defs><clipPath id="clip${i}"><rect x="${x}" y="${y}" width="${cell}" height="${cell}"/></clipPath></defs><g clip-path="url(#clip${i})" stroke="rgb(30,30,30)" stroke-opacity=".28" stroke-width="1">${lines.join("")}</g>`;
        }
        cells.push(
          `<rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="${bg}"/>${hatch}${data ? `<image x="${x + cell * 0.04}" y="${y + cell * 0.04}" width="${cell * 0.92}" height="${cell * 0.92}" href="data:image/svg+xml;base64,${data}"/>` : ""}`,
        );
      }
      const [tl, tr, , bl] = board.corners;
      const matrix = [
        (tr[0] - tl[0]) / side,
        (tr[1] - tl[1]) / side,
        (bl[0] - tl[0]) / side,
        (bl[1] - tl[1]) / side,
        tl[0],
        tl[1],
      ];
      const { width, height } = record.recipe;
      await page.setViewportSize({ width, height });
      await page.setContent(
        `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"><style>body{margin:0}</style><svg id="grid" xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="white"/><g transform="matrix(${matrix.join(" ")})">${cells.join("")}</g></svg>`,
      );
      await page.locator("image").evaluateAll((images) =>
        Promise.all(
          images.map(async (im) => {
            const image = new Image();
            image.src = im.getAttribute("href");
            await image.decode();
          }),
        ),
      );
      const filename = `control-${record.recipe.index}-${b}.png`;
      await page.locator("#grid").screenshot({ path: `${out}/${filename}` });
      controls.push({ index: record.recipe.index, board: b, image: filename });
    }
  }
  // Same immutable inputs in a different batch/process must reconstruct exactly.
} finally {
  await browser.close();
}
const repeated = await renderBatch({
  recipes: recipes.slice(0, 3),
  outputDir: `${out}/rebuild`,
  fidelity: true,
});
if (repeated.some((r, i) => r.sha256 !== records[i].sha256))
  throw new Error("Rebuild differs");
await writeFile(
  `${out}/records.json`,
  JSON.stringify(
    records.map(({ file, sha256, ...r }) => ({
      ...r,
      image: file,
      image_sha256: sha256,
    })),
  ),
);
await writeFile(`${out}/controls.json`, JSON.stringify(controls));
await writeFile(`${out}/generation.json`, JSON.stringify(generation));
console.log(
  JSON.stringify({
    pages: records.length,
    independent_controls: controls.length,
    rebuild_pages: repeated.length,
    state: "pixel-check-pending",
  }),
);
