# Aktivasyon Fonksiyonları Sekmesi Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new "Aktivasyon Fonksiyonları" tab to the workshop app that teaches Linear, Sigmoid, Tanh, ReLU, Leaky ReLU, and Softmax through an overlaid comparison chart and an interactive per-function detail view (draggable point on the curve, Leaky ReLU alpha slider, Softmax logit sliders with animated probability bars).

**Architecture:** Everything lives in the existing single-file tab pattern in `src/generative-ai-workshop.jsx`. New math helpers (`linear`, `tanhFn`, `leakyRelu`) join the existing `sigmoid`/`relu`/`softmax` helpers. New small presentational subcomponents (`ActivationAxes`, `ComparisonChart`, `ActivationProsCons`, `ScalarActivationDetail`, `SoftmaxDetail`, `ActivationDetail`) compose into `ActivationFunctionsTab`, which is registered in the `tabs` array right after the `"deep"` entry. All styling reuses `COLORS` and the shared `Card`/`Button`/`Slider`/`Badge`/`InfoBox` components — no new dependencies.

**Tech Stack:** React 19 (function components + hooks), inline SVG for charts, inline style objects (matches existing codebase conventions). No test framework exists in this project (Vite + ESLint only) — verification is manual (`npm run dev` + browser) plus `npm run lint`.

## Global Constraints

- No new npm dependencies — reuse `react`, existing `COLORS` (`src/colors.js`), and existing shared components (`src/shared-ui.jsx`).
- All new UI text is in Turkish, matching the rest of the app.
- New tab is registered in the `tabs` array immediately after the `"deep"` entry (per approved spec).
- Softmax is never plotted on the shared x/y comparison chart (it takes a vector, not a scalar) — it gets its own detail view.
- No automated test suite exists in this repo; each task is verified by running `npm run lint` and manually exercising the change with `npm run dev` in a browser.
- Every task ends with a git commit of just the files it touched.

---

### Task 1: Math + SVG helper functions and activation metadata

**Files:**
- Modify: `src/generative-ai-workshop.jsx:9-16` (helper block)

**Interfaces:**
- Consumes: nothing new (pure functions).
- Produces (used by Tasks 2-4):
  - `linear(x) -> number`
  - `tanhFn(x) -> number`
  - `leakyRelu(x, alpha = 0.1) -> number`
  - `SCALAR_ACTIVATIONS`: array of `{ key, label, color, fn, formula, description, pros: string[], cons: string[] }` for linear/sigmoid/tanh/relu/leakyRelu. `fn` signature is `(x) => number`, except `leakyRelu`'s entry whose `fn` is `(x, alpha = 0.1) => number`.
  - `SOFTMAX_INFO`: `{ key: "softmax", label, color, formula, description, pros: string[], cons: string[] }` (no `fn` — softmax operates on the whole vector, handled directly in Task 4).
  - `ALL_ACTIVATIONS = [...SCALAR_ACTIVATIONS, SOFTMAX_INFO]`

Note: `toSvgPoint`, `buildCurvePoints`, `ACTIVATION_DOMAIN`, and `CHART_SIZE` are intentionally added in Task 2 instead of here — they'd be unused (and fail `no-unused-vars`) until the chart components that consume them exist.

- [ ] **Step 1: Add the math helpers right after the existing `softmax` helper**

In `src/generative-ai-workshop.jsx`, after line 16 (`};` closing `softmax`) and before the `TAB 1: DEEP LEARNING` comment, insert:

```js
const linear = (x) => x;
const tanhFn = (x) => Math.tanh(x);
const leakyRelu = (x, alpha = 0.1) => (x >= 0 ? x : alpha * x);

const SCALAR_ACTIVATIONS = [
  {
    key: "linear",
    label: "Linear",
    color: COLORS.accentBlue,
    fn: (x) => linear(x),
    formula: "f(x) = x",
    description: "Girdiyi olduğu gibi geçirir; doğrusaldır (non-linear değildir).",
    pros: ["Basit ve hızlı hesaplanır", "Doygunlaşmaz (saturate olmaz)"],
    cons: [
      "Doğrusal olmayan örüntüleri öğrenemez — katmanlar üst üste konsa bile ağ yine tek bir doğrusal fonksiyona indirgenir",
    ],
  },
  {
    key: "sigmoid",
    label: "Sigmoid",
    color: COLORS.accent,
    fn: (x) => sigmoid(x),
    formula: "f(x) = 1 / (1 + e⁻ˣ)",
    description: "Çıktıyı (0, 1) aralığına sıkıştırır; olasılık gibi yorumlanabilir.",
    pros: ["Çıktı (0,1) aralığında — olasılık yorumuna uygun", "Türevi hesaplaması kolay"],
    cons: [
      "Uç değerlerde gradyan neredeyse sıfırlanır (vanishing gradient)",
      "Çıktı sıfır merkezli değildir",
    ],
  },
  {
    key: "tanh",
    label: "Tanh",
    color: COLORS.accentPurple,
    fn: (x) => tanhFn(x),
    formula: "f(x) = tanh(x)",
    description: "Sigmoid'e benzer, ama çıktı (-1, 1) aralığında ve sıfır merkezlidir.",
    pros: ["Sıfır merkezli çıktı — Sigmoid'e göre öğrenmeyi kolaylaştırır"],
    cons: ["Uç değerlerde yine vanishing gradient sorunu yaşanır"],
  },
  {
    key: "relu",
    label: "ReLU",
    color: COLORS.accentOrange,
    fn: (x) => relu(x),
    formula: "f(x) = max(0, x)",
    description: "Negatifleri sıfırlar, pozitifleri olduğu gibi geçirir.",
    pros: ["Hesaplaması çok hızlı", "Pozitif bölgede gradyan kaybını azaltır"],
    cons: [
      '"Dying ReLU": negatif girdilerde gradyan sıfır kalır, nöron öğrenmeyi bırakabilir',
    ],
  },
  {
    key: "leakyRelu",
    label: "Leaky ReLU",
    color: COLORS.accentPink,
    fn: (x, alpha = 0.1) => leakyRelu(x, alpha),
    formula: "f(x) = x (x≥0), αx (x<0)",
    description: "ReLU'nun negatif tarafa küçük bir eğim tanıyan versiyonu.",
    pros: ["Dying ReLU sorununu hafifletir — negatif girdilerde de küçük bir gradyan kalır"],
    cons: ["α bir hiperparametredir, en iyi değeri veri setine göre değişir"],
  },
];

const SOFTMAX_INFO = {
  key: "softmax",
  label: "Softmax",
  color: COLORS.accentRed,
  formula: "softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ",
  description: "Bir vektörü, elemanları toplamı 1 olan bir olasılık dağılımına dönüştürür.",
  pros: [
    "Çok sınıflı sınıflandırmada çıkış katmanı için idealdir",
    "Sonuçlar doğrudan olasılık olarak yorumlanabilir",
  ],
  cons: [
    "Büyük değerlere duyarlıdır — sayısal kararlılık için genelde max çıkarma tekniği kullanılır",
  ],
};

const ALL_ACTIVATIONS = [...SCALAR_ACTIVATIONS, SOFTMAX_INFO];
```

- [ ] **Step 2: Lint**

Run: `npm run lint`
Expected: no new errors/warnings referencing these additions (pre-existing warnings elsewhere, if any, are unrelated and unaffected).

- [ ] **Step 3: Sanity-check in the browser**

Run: `npm run dev`, open the printed local URL. The app should load exactly as before (no visible change yet — this task only adds unused-so-far helpers). Confirm the console has no new errors.

- [ ] **Step 4: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add activation function math helpers and metadata"
```

---

### Task 2: Comparison chart + tab registration

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert new components before the `// MAIN APP` section; insert one line in the `tabs` array)

**Interfaces:**
- Consumes: `SCALAR_ACTIVATIONS` (Task 1), `COLORS`, `Card`, `Button`, `InfoBox` (existing imports), `useState` (existing import).
- Produces (used by Tasks 3-4):
  - `ACTIVATION_DOMAIN = { xMin: -5, xMax: 5, yMin: -5, yMax: 5 }`
  - `CHART_SIZE = 340`
  - `toSvgPoint(x, y, domain, size) -> [px, py]` where `domain = { xMin, xMax, yMin, yMax }`
  - `buildCurvePoints(fn, domain, size, steps = 100) -> string` (SVG `points` attribute value)
  - `ActivationAxes({ domain, size })` — renders SVG x/y axis lines + labels.
  - `ComparisonChart()` — renders the "📊 Fonksiyonları Karşılaştır" card.
  - `ActivationFunctionsTab()` — the tab's root component (extended in Task 3).

- [ ] **Step 1: Insert the new components**

In `src/generative-ai-workshop.jsx`, immediately before the `// MAIN APP` comment (currently at line 3752, right after the previous tab component's closing `}`), insert:

```jsx
// ============================================================
// TAB: AKTİVASYON FONKSİYONLARI
// ============================================================
const ACTIVATION_DOMAIN = { xMin: -5, xMax: 5, yMin: -5, yMax: 5 };
const CHART_SIZE = 340;

// Maps a math-space (x, y) point to SVG pixel coordinates for a square
// chart of `size` pixels covering the given domain.
const toSvgPoint = (x, y, domain, size) => {
  const { xMin, xMax, yMin, yMax } = domain;
  const px = ((x - xMin) / (xMax - xMin)) * size;
  const py = size - ((y - yMin) / (yMax - yMin)) * size;
  return [px, py];
};

// Samples fn(x) across the domain and returns an SVG polyline `points` string.
const buildCurvePoints = (fn, domain, size, steps = 100) => {
  const { xMin, xMax } = domain;
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const x = xMin + ((xMax - xMin) * i) / steps;
    const y = fn(x);
    const [px, py] = toSvgPoint(x, y, domain, size);
    pts.push(`${px.toFixed(2)},${py.toFixed(2)}`);
  }
  return pts.join(" ");
};

function ActivationAxes({ domain, size }) {
  const [originX, originY] = toSvgPoint(0, 0, domain, size);
  return (
    <g>
      <line x1={0} y1={originY} x2={size} y2={originY} stroke={COLORS.border} strokeWidth={1} />
      <line x1={originX} y1={0} x2={originX} y2={size} stroke={COLORS.border} strokeWidth={1} />
      <text x={size - 4} y={originY - 6} textAnchor="end" fill={COLORS.textMuted} fontSize={10}>
        x
      </text>
      <text x={originX + 6} y={10} fill={COLORS.textMuted} fontSize={10}>
        y
      </text>
    </g>
  );
}

function ComparisonChart() {
  const [visible, setVisible] = useState(
    Object.fromEntries(SCALAR_ACTIVATIONS.map((a) => [a.key, true]))
  );

  return (
    <Card title="📊 Fonksiyonları Karşılaştır">
      <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
        {SCALAR_ACTIVATIONS.map((a) => (
          <Button
            key={a.key}
            active={visible[a.key]}
            color={a.color}
            onClick={() => setVisible((v) => ({ ...v, [a.key]: !v[a.key] }))}
          >
            {a.label}
          </Button>
        ))}
      </div>
      <svg viewBox={`0 0 ${CHART_SIZE} ${CHART_SIZE}`} style={{ width: "100%", maxWidth: 420 }}>
        <ActivationAxes domain={ACTIVATION_DOMAIN} size={CHART_SIZE} />
        {SCALAR_ACTIVATIONS.map(
          (a) =>
            visible[a.key] && (
              <polyline
                key={a.key}
                fill="none"
                stroke={a.color}
                strokeWidth={2}
                points={buildCurvePoints(a.fn, ACTIVATION_DOMAIN, CHART_SIZE)}
              />
            )
        )}
      </svg>
      <InfoBox type="info">
        Softmax burada gösterilmez çünkü tek bir sayı değil, bir vektör alır — aşağıdaki
        "Detaylı İnceleme" bölümünde ayrı olarak ele alınır.
      </InfoBox>
    </Card>
  );
}

function ActivationFunctionsTab() {
  return (
    <div>
      <h2 style={{ color: COLORS.white, fontSize: 28, marginBottom: 8, fontWeight: 700 }}>
        Aktivasyon Fonksiyonları
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Sinir ağlarında doğrusal olmayanlığı (non-linearity) sağlayan aktivasyon fonksiyonlarını
        interaktif grafiklerle keşfedin.
      </p>
      <ComparisonChart />
    </div>
  );
}
```

- [ ] **Step 2: Register the tab**

In `src/generative-ai-workshop.jsx`, modify the `tabs` array (currently lines 3755-3762):

```js
const tabs = [
  { key: "deep", label: "Derin Öğrenme", icon: "🧠", component: DeepLearningTab },
  { key: "activation", label: "Aktivasyon Fonksiyonları", icon: "📈", component: ActivationFunctionsTab },
  { key: "transformer", label: "Transformer", icon: "⚡", component: TransformerTab },
  { key: "tokenization", label: "Tokenization", icon: "✂️", component: TokenizationTab },
  { key: "llm", label: "LLM", icon: "🤖", component: LLMTab },
  { key: "prompt", label: "Prompt", icon: "📝", component: PromptTab },
  { key: "face", label: "Yüz Analizi", icon: "📸", component: FaceAnalysisTab },
];
```

(Only the new `"activation"` line is added; the rest is unchanged.)

- [ ] **Step 3: Lint**

Run: `npm run lint`
Expected: no new errors/warnings.

- [ ] **Step 4: Manually verify in the browser**

Run: `npm run dev`, open the app. Confirm:
- A new "📈 Aktivasyon Fonksiyonları" tab button appears between "Derin Öğrenme" and "Transformer".
- Clicking it shows the header, description, and the "📊 Fonksiyonları Karşılaştır" card with 5 curves (Linear, Sigmoid, Tanh, ReLU, Leaky ReLU) overlaid.
- Clicking each colored toggle button hides/shows its curve.

- [ ] **Step 5: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add activation functions tab with comparison chart"
```

---

### Task 3: Detailed scalar function view (formula, pros/cons, draggable point, Leaky ReLU alpha)

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert new components after `ComparisonChart`, before `ActivationFunctionsTab`; extend `ActivationFunctionsTab`'s JSX)

**Interfaces:**
- Consumes: `SCALAR_ACTIVATIONS`, `ACTIVATION_DOMAIN`, `CHART_SIZE`, `toSvgPoint`, `buildCurvePoints` (Task 1), `ActivationAxes` (Task 2), `Slider`, `Badge`, `InfoBox` (existing imports), `useState`.
- Produces (used by Task 4):
  - `ActivationProsCons({ activation })` — renders formula/description/pros/cons for any activation metadata object (scalar or `SOFTMAX_INFO`).
  - `ScalarActivationDetail({ activation })` — renders the curve + x-slider + moving point + (conditionally) alpha slider + `ActivationProsCons` for one scalar activation.
  - `ActivationDetail()` — the "🔍 Detaylı İnceleme" card. In this task it only offers the 5 scalar functions (Task 4 extends it to include Softmax).

- [ ] **Step 1: Insert `ActivationProsCons` and `ScalarActivationDetail`**

In `src/generative-ai-workshop.jsx`, immediately after the closing `}` of `ComparisonChart` (added in Task 2) and before `function ActivationFunctionsTab()`, insert:

```jsx
function ActivationProsCons({ activation }) {
  return (
    <>
      <InfoBox type="info">
        <strong>Formül:</strong> {activation.formula}
      </InfoBox>
      <p style={{ color: COLORS.textDim, fontSize: 13, lineHeight: 1.6 }}>{activation.description}</p>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <div>
          <Badge text="Avantajlar" color={COLORS.accent} />
          <ul
            style={{
              margin: "8px 0 0 0",
              paddingLeft: 18,
              color: COLORS.textDim,
              fontSize: 13,
              lineHeight: 1.6,
            }}
          >
            {activation.pros.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ul>
        </div>
        <div>
          <Badge text="Dezavantajlar" color={COLORS.accentRed} />
          <ul
            style={{
              margin: "8px 0 0 0",
              paddingLeft: 18,
              color: COLORS.textDim,
              fontSize: 13,
              lineHeight: 1.6,
            }}
          >
            {activation.cons.map((c, i) => (
              <li key={i}>{c}</li>
            ))}
          </ul>
        </div>
      </div>
    </>
  );
}

function ScalarActivationDetail({ activation }) {
  const [x, setX] = useState(1);
  const [alpha, setAlpha] = useState(0.1);
  const isLeaky = activation.key === "leakyRelu";
  const y = isLeaky ? activation.fn(x, alpha) : activation.fn(x);
  const [px, py] = toSvgPoint(x, y, ACTIVATION_DOMAIN, CHART_SIZE);

  return (
    <div>
      <svg viewBox={`0 0 ${CHART_SIZE} ${CHART_SIZE}`} style={{ width: "100%", maxWidth: 420 }}>
        <ActivationAxes domain={ACTIVATION_DOMAIN} size={CHART_SIZE} />
        <polyline
          fill="none"
          stroke={activation.color}
          strokeWidth={2}
          points={buildCurvePoints(
            (xi) => (isLeaky ? activation.fn(xi, alpha) : activation.fn(xi)),
            ACTIVATION_DOMAIN,
            CHART_SIZE
          )}
        />
        <circle
          cx={px}
          cy={py}
          r={6}
          fill={activation.color}
          style={{ transition: "cx 0.05s linear, cy 0.05s linear" }}
        />
      </svg>
      <div style={{ color: COLORS.text, fontSize: 14, marginBottom: 8, fontFamily: "monospace" }}>
        {activation.label}({x.toFixed(2)}) ={" "}
        <strong style={{ color: activation.color }}>{y.toFixed(4)}</strong>
      </div>
      <Slider
        label="x"
        value={x}
        onChange={setX}
        min={ACTIVATION_DOMAIN.xMin}
        max={ACTIVATION_DOMAIN.xMax}
        step={0.1}
      />
      {isLeaky && (
        <Slider label="α (alpha)" value={alpha} onChange={setAlpha} min={0.01} max={0.3} step={0.01} />
      )}
      <ActivationProsCons activation={activation} />
    </div>
  );
}

function ActivationDetail() {
  const [selected, setSelected] = useState("sigmoid");
  const activation = SCALAR_ACTIVATIONS.find((a) => a.key === selected);

  return (
    <Card title="🔍 Detaylı İnceleme">
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        {SCALAR_ACTIVATIONS.map((a) => (
          <Button key={a.key} active={selected === a.key} color={a.color} onClick={() => setSelected(a.key)}>
            {a.label}
          </Button>
        ))}
      </div>
      <ScalarActivationDetail activation={activation} />
    </Card>
  );
}
```

- [ ] **Step 2: Wire `ActivationDetail` into the tab**

In `src/generative-ai-workshop.jsx`, modify `ActivationFunctionsTab` (added in Task 2):

```jsx
function ActivationFunctionsTab() {
  return (
    <div>
      <h2 style={{ color: COLORS.white, fontSize: 28, marginBottom: 8, fontWeight: 700 }}>
        Aktivasyon Fonksiyonları
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Sinir ağlarında doğrusal olmayanlığı (non-linearity) sağlayan aktivasyon fonksiyonlarını
        interaktif grafiklerle keşfedin.
      </p>
      <ComparisonChart />
      <ActivationDetail />
    </div>
  );
}
```

(Only the added `<ActivationDetail />` line changes; everything else is identical to Task 2's version.)

- [ ] **Step 3: Lint**

Run: `npm run lint`
Expected: no new errors/warnings.

- [ ] **Step 4: Manually verify in the browser**

Run: `npm run dev`, open the Aktivasyon Fonksiyonları tab. Confirm:
- Below the comparison chart, a "🔍 Detaylı İnceleme" card shows 5 buttons (Linear, Sigmoid, Tanh, ReLU, Leaky ReLU), Sigmoid selected by default.
- Dragging the `x` slider moves the dot along the curve and updates the `f(x) =` value live.
- Selecting "Leaky ReLU" reveals an extra `α (alpha)` slider; dragging it visibly changes the curve's negative-side slope and the displayed value.
- Selecting each other function shows its correct formula, description, and pros/cons list.

- [ ] **Step 5: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add interactive detail view for scalar activation functions"
```

---

### Task 4: Softmax detail view

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert `SoftmaxDetail`; extend `ActivationDetail` to include Softmax)

**Interfaces:**
- Consumes: `ALL_ACTIVATIONS`, `SOFTMAX_INFO` (Task 1), `softmax` (existing helper, line 11), `ActivationProsCons` (Task 3), `Slider`, `InfoBox` (existing imports), `useState`.
- Produces: `SoftmaxDetail()` — the 4-logit-slider + animated probability bars view.

- [ ] **Step 1: Insert `SoftmaxDetail`**

In `src/generative-ai-workshop.jsx`, immediately after the closing `}` of `ScalarActivationDetail` and before `function ActivationDetail()`, insert:

```jsx
function SoftmaxDetail() {
  const [logits, setLogits] = useState([1, 2, -1, 0]);
  const probs = softmax(logits);

  return (
    <div>
      {logits.map((z, i) => (
        <Slider
          key={i}
          label={`z${i + 1}`}
          value={z}
          onChange={(v) => setLogits((ls) => ls.map((l, j) => (j === i ? v : l)))}
          min={-5}
          max={5}
          step={0.1}
        />
      ))}
      <div style={{ display: "flex", gap: 10, marginTop: 12, marginBottom: 12 }}>
        {probs.map((p, i) => (
          <div key={i} style={{ flex: 1, textAlign: "center" }}>
            <div style={{ color: COLORS.textMuted, fontSize: 11, marginBottom: 4 }}>
              z{i + 1}={logits[i].toFixed(1)}
            </div>
            <div
              style={{
                height: 100,
                background: COLORS.surfaceLight,
                borderRadius: 6,
                display: "flex",
                alignItems: "flex-end",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: "100%",
                  height: `${p * 100}%`,
                  background: COLORS.accentRed,
                  transition: "height 0.3s ease",
                }}
              />
            </div>
            <div
              style={{
                color: COLORS.accentRed,
                fontSize: 13,
                fontWeight: 700,
                marginTop: 4,
                fontFamily: "monospace",
              }}
            >
              {(p * 100).toFixed(1)}%
            </div>
          </div>
        ))}
      </div>
      <InfoBox type="success">
        Toplam: {probs.map((p) => (p * 100).toFixed(1) + "%").join(" + ")} ={" "}
        <strong>{(probs.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%</strong> (her zaman %100)
      </InfoBox>
      <ActivationProsCons activation={SOFTMAX_INFO} />
    </div>
  );
}
```

- [ ] **Step 2: Extend `ActivationDetail` to include Softmax**

In `src/generative-ai-workshop.jsx`, modify `ActivationDetail` (from Task 3):

Replace:
```jsx
function ActivationDetail() {
  const [selected, setSelected] = useState("sigmoid");
  const activation = SCALAR_ACTIVATIONS.find((a) => a.key === selected);

  return (
    <Card title="🔍 Detaylı İnceleme">
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        {SCALAR_ACTIVATIONS.map((a) => (
          <Button key={a.key} active={selected === a.key} color={a.color} onClick={() => setSelected(a.key)}>
            {a.label}
          </Button>
        ))}
      </div>
      <ScalarActivationDetail activation={activation} />
    </Card>
  );
}
```

With:
```jsx
function ActivationDetail() {
  const [selected, setSelected] = useState("sigmoid");
  const activation = SCALAR_ACTIVATIONS.find((a) => a.key === selected);

  return (
    <Card title="🔍 Detaylı İnceleme">
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        {ALL_ACTIVATIONS.map((a) => (
          <Button key={a.key} active={selected === a.key} color={a.color} onClick={() => setSelected(a.key)}>
            {a.label}
          </Button>
        ))}
      </div>
      {selected === "softmax" ? <SoftmaxDetail /> : <ScalarActivationDetail activation={activation} />}
    </Card>
  );
}
```

- [ ] **Step 3: Lint**

Run: `npm run lint`
Expected: no new errors/warnings.

- [ ] **Step 4: Manually verify in the browser**

Run: `npm run dev`, open the Aktivasyon Fonksiyonları tab's "🔍 Detaylı İnceleme" card. Confirm:
- A 6th button "Softmax" appears alongside the 5 scalar functions.
- Selecting it replaces the curve view with 4 sliders (`z1`..`z4`) and 4 animated probability bars.
- Dragging any `z` slider updates all 4 bars smoothly (animated) and the displayed percentages.
- The "Toplam" line always reads 100.0%.
- Formula/description/pros/cons for Softmax are shown below the bars.
- Switching back to any scalar function restores the curve view correctly.

- [ ] **Step 5: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add softmax detail view with logit sliders"
```

---

### Task 5: Full walkthrough and build verification

**Files:** none (verification only)

**Interfaces:** none

- [ ] **Step 1: Run the linter one final time**

Run: `npm run lint`
Expected: exit code 0, no errors.

- [ ] **Step 2: Run a production build**

Run: `npm run build`
Expected: build completes successfully with no errors (this is a stronger check than lint — it fully parses and bundles the JSX, catching syntax mistakes lint might miss).

- [ ] **Step 3: Full manual walkthrough**

Run: `npm run dev`, open the app, and click through the spec's verification checklist end-to-end:
1. Comparison chart's 5 toggle buttons each show/hide their curve.
2. Detail view: every one of the 6 functions (including Softmax) shows correct formula, description, pros/cons.
3. The `x` slider moves the dot and updates `f(x)` correctly for all 5 scalar functions.
4. The Leaky ReLU `α` slider visibly changes the negative-side slope.
5. Softmax's 4 sliders update the bars and the total always shows 100.0%.

- [ ] **Step 4: Commit (only if Step 1-3 required fixes)**

If any fixes were needed during the walkthrough, stage and commit them:

```bash
git add src/generative-ai-workshop.jsx
git commit -m "fix: address issues found in activation functions tab walkthrough"
```

If no fixes were needed, skip this step — there is nothing to commit.
