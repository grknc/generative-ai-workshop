# Ağırlık Başlatma — Glorot/He İnteraktif Detay Görünümü (Aşama 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "🔍 Detaylı İnceleme" section below the existing 5-card grid in the "Ağırlık Başlatma" tab, letting the user drag `fan_in`/`fan_out` sliders for Xavier/Glorot (rendered as a uniform-distribution box) and `fan_in` for Kaiming/He (rendered as a Gaussian bell curve), with the computed `limit`/`std` updating live.

**Architecture:** Everything lives in the existing single-file tab pattern in `src/generative-ai-workshop.jsx`. New pure math helpers (`glorotLimit`, `heStd`, `gaussianBump`) and a new domain constant (`WEIGHT_CURVE_DOMAIN`) reuse the existing generic SVG helpers from the Activation Functions tab (`toSvgPoint`, `buildCurvePoints`, `ActivationAxes`, `CHART_SIZE`) — no duplication. Two small presentational components (`GlorotPanel`, `HePanel`) are composed by a selector wrapper (`WeightInitDetail`, mirroring `ActivationDetail`'s button-toggle pattern), which is rendered inside `WeightInitTab` right after the existing 5-card `Card`.

**Tech Stack:** React 19 (function components + hooks), inline SVG (reusing existing helpers), inline style objects. No test framework exists in this project (Vite + ESLint only) — verification is manual (`npm run dev` + browser) plus `npm run lint` and `npm run build`.

## Global Constraints

- No new npm dependencies — reuse `react`, `COLORS` (`src/colors.js`), and existing shared components (`src/shared-ui.jsx`): `Card`, `Button`, `Slider` (already imported at `src/generative-ai-workshop.jsx:4`).
- Reuse the existing generic SVG helpers `toSvgPoint`, `buildCurvePoints`, `ActivationAxes`, `CHART_SIZE` (defined at lines 3841, 3849, 3861, 3837) instead of writing new ones.
- All new UI text is in Turkish, matching the rest of the app.
- Only Glorot and He get this interactive treatment — Zero, Random, and Normal/Uniform (küçük ölçek) stay static (per spec's "Kapsam Dışı").
- No real random sampling/histogram — the visualization is a parametric shape (box for uniform, bell curve for normal), per the approved design.
- The formula/description/note text already shown in the 5-card grid is not repeated in this new section — only the slider-driven live value and shape.
- No automated test suite exists in this repo; each task is verified by running `npm run lint` and manually exercising the change with `npm run dev` in a browser.
- Every task ends with a git commit of just the files it touched.

---

### Task 1: Math helpers and curve domain

**Files:**
- Modify: `src/generative-ai-workshop.jsx:4235-4236` (insert new constants immediately after the closing `}` of `WeightInitTab`, before the `// MAIN APP` section comment currently at line 4237)

**Interfaces:**
- Consumes: nothing new (pure functions; existing `toSvgPoint`/`buildCurvePoints`/`ActivationAxes`/`CHART_SIZE` are consumed by Task 2, not this task).
- Produces (used by Task 2):
  - `WEIGHT_CURVE_DOMAIN = { xMin: -1, xMax: 1, yMin: 0, yMax: 1.15 }`
  - `glorotLimit(fanIn, fanOut) -> number` — `Math.sqrt(6 / (fanIn + fanOut))`
  - `heStd(fanIn) -> number` — `Math.sqrt(2 / fanIn)`
  - `gaussianBump(x, std) -> number` — `Math.exp(-(x * x) / (2 * std * std))` (peak value 1 at `x = 0`, not a normalized PDF)

- [ ] **Step 1: Insert the constants and helpers**

In `src/generative-ai-workshop.jsx`, immediately after line 4235 (the closing `}` of `WeightInitTab`) and before line 4237 (`// MAIN APP` section comment), insert:

```jsx
const WEIGHT_CURVE_DOMAIN = { xMin: -1, xMax: 1, yMin: 0, yMax: 1.15 };

const glorotLimit = (fanIn, fanOut) => Math.sqrt(6 / (fanIn + fanOut));
const heStd = (fanIn) => Math.sqrt(2 / fanIn);
const gaussianBump = (x, std) => Math.exp(-(x * x) / (2 * std * std));
```

- [ ] **Step 2: Lint**

Run: `npm run lint`
Expected: no new errors/warnings referencing these additions (pre-existing unrelated errors elsewhere are unaffected).

- [ ] **Step 3: Sanity-check in the browser**

Run: `npm run dev`, open the printed local URL, navigate to the "Ağırlık Başlatma" tab. It should look exactly as before (no visible change yet — this task only adds unused-so-far helpers). Confirm the console has no new errors.

- [ ] **Step 4: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add Glorot/He interactive detail math helpers"
```

---

### Task 2: Glorot/He panels, selector, and wiring into the tab

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert three new components after `gaussianBump`, before the `// MAIN APP` section; extend `WeightInitTab`'s JSX)

**Interfaces:**
- Consumes: `WEIGHT_CURVE_DOMAIN`, `glorotLimit`, `heStd`, `gaussianBump` (Task 1); `toSvgPoint`, `buildCurvePoints`, `ActivationAxes`, `CHART_SIZE` (existing, lines 3841/3849/3861/3837); `Card`, `Button`, `Slider`, `COLORS` (existing imports); `useState`.
- Produces: `GlorotPanel()`, `HePanel()`, `WeightInitDetail()` — the latter is rendered inside `WeightInitTab`.

- [ ] **Step 1: Insert `GlorotPanel`, `HePanel`, and `WeightInitDetail`**

In `src/generative-ai-workshop.jsx`, immediately after the `gaussianBump` line (added in Task 1) and before the `// MAIN APP` section comment, insert:

```jsx
function GlorotPanel() {
  const [fanIn, setFanIn] = useState(128);
  const [fanOut, setFanOut] = useState(64);
  const limit = glorotLimit(fanIn, fanOut);
  const [boxX1, boxY1] = toSvgPoint(-limit, 1, WEIGHT_CURVE_DOMAIN, CHART_SIZE);
  const [boxX2, boxY2] = toSvgPoint(limit, 0, WEIGHT_CURVE_DOMAIN, CHART_SIZE);

  return (
    <div>
      <Slider label="fan_in" value={fanIn} onChange={setFanIn} min={16} max={512} step={1} />
      <Slider label="fan_out" value={fanOut} onChange={setFanOut} min={16} max={512} step={1} />
      <div style={{ color: COLORS.text, fontSize: 14, marginBottom: 12, fontFamily: "monospace" }}>
        limit = √(6/({fanIn}+{fanOut})) ≈{" "}
        <strong style={{ color: COLORS.accent }}>{limit.toFixed(4)}</strong>
        <br />
        W ~ U(-{limit.toFixed(4)}, {limit.toFixed(4)})
      </div>
      <svg viewBox={`0 0 ${CHART_SIZE} ${CHART_SIZE}`} style={{ width: "100%", maxWidth: 420 }}>
        <ActivationAxes domain={WEIGHT_CURVE_DOMAIN} size={CHART_SIZE} />
        <rect
          x={Math.min(boxX1, boxX2)}
          y={Math.min(boxY1, boxY2)}
          width={Math.abs(boxX2 - boxX1)}
          height={Math.abs(boxY2 - boxY1)}
          fill={COLORS.accent}
          fillOpacity={0.35}
          stroke={COLORS.accent}
          strokeWidth={2}
        />
      </svg>
    </div>
  );
}

function HePanel() {
  const [fanIn, setFanIn] = useState(128);
  const std = heStd(fanIn);
  const curvePoints = buildCurvePoints((x) => gaussianBump(x, std), WEIGHT_CURVE_DOMAIN, CHART_SIZE);

  return (
    <div>
      <Slider label="fan_in" value={fanIn} onChange={setFanIn} min={16} max={512} step={1} />
      <div style={{ color: COLORS.text, fontSize: 14, marginBottom: 12, fontFamily: "monospace" }}>
        std = √(2/{fanIn}) ≈{" "}
        <strong style={{ color: COLORS.accentOrange }}>{std.toFixed(4)}</strong>
        <br />
        W ~ N(0, {std.toFixed(4)}²)
      </div>
      <svg viewBox={`0 0 ${CHART_SIZE} ${CHART_SIZE}`} style={{ width: "100%", maxWidth: 420 }}>
        <ActivationAxes domain={WEIGHT_CURVE_DOMAIN} size={CHART_SIZE} />
        <polyline fill="none" stroke={COLORS.accentOrange} strokeWidth={2} points={curvePoints} />
      </svg>
    </div>
  );
}

function WeightInitDetail() {
  const [selected, setSelected] = useState("glorot");

  return (
    <Card title="🔍 Detaylı İnceleme">
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        <Button active={selected === "glorot"} color={COLORS.accent} onClick={() => setSelected("glorot")}>
          Xavier/Glorot
        </Button>
        <Button active={selected === "he"} color={COLORS.accentOrange} onClick={() => setSelected("he")}>
          Kaiming/He
        </Button>
      </div>
      {selected === "glorot" ? <GlorotPanel /> : <HePanel />}
    </Card>
  );
}
```

- [ ] **Step 2: Render `WeightInitDetail` inside `WeightInitTab`**

In `src/generative-ai-workshop.jsx`, modify `WeightInitTab` (added in the previous phase):

```jsx
function WeightInitTab() {
  return (
    <div>
      <h2 style={{ color: COLORS.white, fontSize: 28, marginBottom: 8, fontWeight: 700 }}>
        Ağırlık Başlatma
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Sinir ağlarında ağırlık ve bias değerlerinin nasıl başlatıldığı, eğitimin başındaki
        gradyan akışını doğrudan etkiler. Aşağıda beş temel başlatma yöntemi karşılaştırılıyor.
      </p>
      <Card title="🎯 Ağırlık Başlatma Yöntemleri">
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          {WEIGHT_INIT_METHODS.map((m) => (
            <WeightInitMethodCard key={m.key} method={m} />
          ))}
        </div>
      </Card>
      <WeightInitDetail />
    </div>
  );
}
```

(Only the added `<WeightInitDetail />` line changes; everything else is identical to the previous version.)

- [ ] **Step 3: Lint**

Run: `npm run lint`
Expected: no new errors/warnings.

- [ ] **Step 4: Manually verify in the browser**

Run: `npm run dev`, open the "Ağırlık Başlatma" tab. Confirm:
- Below the 5-card grid, a "🔍 Detaylı İnceleme" card appears with two buttons: "Xavier/Glorot" (selected by default) and "Kaiming/He".
- The Glorot panel shows two sliders (`fan_in`=128, `fan_out`=64 by default), a live `limit ≈ 0.1770` text, `W ~ U(-0.1770, 0.1770)`, and a shaded box centered on the chart whose width visibly narrows/widens as the sliders move.
- Clicking "Kaiming/He" switches to a panel with one `fan_in` slider (128 by default), a live `std ≈ 0.1250` text, `W ~ N(0, 0.1250²)`, and a bell curve whose width visibly narrows as `fan_in` increases and widens as it decreases.
- Switching back to "Xavier/Glorot" restores the box view with its own independent slider state.

- [ ] **Step 5: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add interactive Glorot/He detail view to weight init tab"
```

---

### Task 3: Full verification

**Files:** none (verification only)

**Interfaces:** none

- [ ] **Step 1: Run the linter one final time**

Run: `npm run lint`
Expected: exit code 0 for any errors introduced by this plan (pre-existing unrelated errors from before this plan, if still present, are out of scope).

- [ ] **Step 2: Run a production build**

Run: `npm run build`
Expected: build completes successfully with no errors.

- [ ] **Step 3: Full manual walkthrough**

Run: `npm run dev`, open the "Ağırlık Başlatma" tab, and click through the spec's verification checklist end-to-end:
1. The "🔍 Detaylı İnceleme" card appears below the 5-card grid with Glorot selected by default.
2. Dragging the Glorot `fan_in`/`fan_out` sliders updates the `limit` value and the box width correctly.
3. Clicking "Kaiming/He" switches to the bell-curve panel.
4. Dragging the He `fan_in` slider updates the `std` value and curve width correctly (small `fan_in` → wide curve, large `fan_in` → narrow curve).

- [ ] **Step 4: Commit (only if Step 1-3 required fixes)**

If any fixes were needed during the walkthrough, stage and commit them:

```bash
git add src/generative-ai-workshop.jsx
git commit -m "fix: address issues found in Glorot/He interactive detail walkthrough"
```

If no fixes were needed, skip this step — there is nothing to commit.
