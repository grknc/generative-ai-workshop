# Ağırlık Başlatma Sekmesi (Aşama 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new "Ağırlık Başlatma" tab to the workshop app that introduces five weight/bias initialization methods (Zero, Random naif, Normal/Uniform küçük ölçek, Xavier/Glorot, Kaiming/He) as static info cards, with Glorot and He each showing a concrete numeric example computed for a 128→64 layer.

**Architecture:** Everything lives in the existing single-file tab pattern in `src/generative-ai-workshop.jsx`. A new metadata array (`WEIGHT_INIT_METHODS`) drives a small presentational component (`WeightInitMethodCard`) rendered in a 2-column grid inside `WeightInitTab`, which is registered in the `tabs` array right after the `"activation"` entry. No interactivity (no sliders/selectors) in this phase — purely static cards, matching the approved spec's Phase 1 scope. All styling reuses `COLORS` and the shared `Card`/`Badge`/`InfoBox` components — no new dependencies.

**Tech Stack:** React 19 (function components), inline style objects (matches existing codebase conventions). No test framework exists in this project (Vite + ESLint only) — verification is manual (`npm run dev` + browser) plus `npm run lint` and `npm run build`.

## Global Constraints

- No new npm dependencies — reuse `react`, existing `COLORS` (`src/colors.js`), and existing shared components (`src/shared-ui.jsx`): `Card`, `Badge`, `InfoBox` (already imported at `src/generative-ai-workshop.jsx:4`, no import changes needed).
- All new UI text is in Turkish, matching the rest of the app.
- New tab is registered in the `tabs` array immediately after the `"activation"` entry (per approved spec).
- No slider/selector-based interactivity in this phase (explicitly deferred per spec's "Kapsam Dışı" section) — cards are static.
- No automated test suite exists in this repo; each task is verified by running `npm run lint` and manually exercising the change with `npm run dev` in a browser.
- Every task ends with a git commit of just the files it touched.

---

### Task 1: Weight initialization metadata array

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert new constant before the `// MAIN APP` section, immediately after the closing `}` of `ActivationFunctionsTab`, currently at line 4110)

**Interfaces:**
- Consumes: `COLORS` (existing import).
- Produces (used by Task 2):
  - `WEIGHT_INIT_METHODS`: array of exactly 5 objects, in this order: `zero`, `random`, `normalUniform`, `glorot`, `he`. Each object shape:
    `{ key: string, label: string, color: string, formula: string, description: string, note: { type: "warning" | "success", text: string }, example: string | null }`.
    Only `glorot` and `he` have a non-null `example`; the other three have `example: null`.

- [ ] **Step 1: Insert the metadata array**

In `src/generative-ai-workshop.jsx`, immediately after line 4110 (the closing `}` of `ActivationFunctionsTab`) and before line 4112 (`// MAIN APP` section comment), insert:

```jsx
// ============================================================
// TAB: AĞIRLIK BAŞLATMA
// ============================================================
const WEIGHT_INIT_METHODS = [
  {
    key: "zero",
    label: "Zero Initialization",
    color: COLORS.accentBlue,
    formula: "W = 0, b = 0",
    description: "Tüm ağırlıklar ve bias'lar sıfırla başlatılır.",
    note: {
      type: "warning",
      text: "Simetri kırılmaz — aynı katmandaki tüm nöronlar özdeş gradyan alır ve öğrenme boyunca birbirinden ayrışamaz.",
    },
    example: null,
  },
  {
    key: "random",
    label: "Random Initialization (naif)",
    color: COLORS.accentPurple,
    formula: "W ~ N(0, 1)",
    description:
      "Ağırlıklar büyük ölçekli rastgele değerlerle, katman boyutu dikkate alınmadan başlatılır.",
    note: {
      type: "warning",
      text: "Derin ağlarda ileri/geri yayılımda değerler katman katman büyüyerek patlayabilir (exploding) veya küçülerek kaybolabilir (vanishing gradient).",
    },
    example: null,
  },
  {
    key: "normalUniform",
    label: "Normal/Uniform (küçük ölçek)",
    color: COLORS.accentPink,
    formula: "W ~ N(0, 0.01²)  veya  W ~ U(-0.01, 0.01)",
    description:
      "Sabit küçük bir ölçekle rastgele başlatma; simetriyi kırar ama katman boyutunu (fan_in/fan_out) hesaba katmaz.",
    note: {
      type: "warning",
      text: "Çok derin ağlarda hâlâ vanishing/exploding riski taşır çünkü ölçek katmandan katmana sabittir.",
    },
    example: null,
  },
  {
    key: "glorot",
    label: "Xavier/Glorot Initialization",
    color: COLORS.accent,
    formula: "Var(W) = 2 / (fan_in + fan_out)",
    description:
      "Sigmoid/tanh gibi simetrik doygun aktivasyonlarla kullanılmak üzere, ileri ve geri yayılımdaki sinyal varyansını katman boyunca korumak için tasarlanmıştır.",
    note: {
      type: "success",
      text: "fan_in ve fan_out'u birlikte dikkate alarak derin ağlarda sinyal ölçeğini dengeler.",
    },
    example:
      "fan_in=128, fan_out=64 için: limit = √(6/(128+64)) = √(6/192) ≈ 0.177 → W ~ U(-0.177, 0.177)  (Normal sürüm: std = √(2/192) ≈ 0.102)",
  },
  {
    key: "he",
    label: "Kaiming/He Initialization",
    color: COLORS.accentOrange,
    formula: "Var(W) = 2 / fan_in",
    description:
      "ReLU ve türevleri negatif girdileri sıfırladığı için etkin varyansı yarıya düşürür; He başlatma bunu telafi etmek üzere sadece fan_in kullanır ve varyansı 2 ile çarpar.",
    note: {
      type: "success",
      text: "ReLU tabanlı derin ağlarda Glorot'a göre daha kararlı gradyan akışı sağlar.",
    },
    example: "fan_in=128 için: std = √(2/128) ≈ 0.125 → W ~ N(0, 0.125²)",
  },
];
```

- [ ] **Step 2: Lint**

Run: `npm run lint`
Expected: no new errors/warnings referencing this addition.

- [ ] **Step 3: Sanity-check in the browser**

Run: `npm run dev`, open the printed local URL. The app should load exactly as before (no visible change yet — this task only adds an unused-so-far constant). Confirm the console has no new errors.

- [ ] **Step 4: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add weight initialization method metadata"
```

---

### Task 2: Method card component, tab component, and tab registration

**Files:**
- Modify: `src/generative-ai-workshop.jsx` (insert two new components after `WEIGHT_INIT_METHODS`, before the `// MAIN APP` section; insert one line in the `tabs` array)

**Interfaces:**
- Consumes: `WEIGHT_INIT_METHODS` (Task 1), `COLORS`, `Card`, `Badge`, `InfoBox` (existing imports).
- Produces: `WeightInitMethodCard({ method })` — renders one method's badge/description/formula/note/example. `WeightInitTab()` — the tab's root component, registered in `tabs`.

- [ ] **Step 1: Insert `WeightInitMethodCard` and `WeightInitTab`**

In `src/generative-ai-workshop.jsx`, immediately after the closing `];` of `WEIGHT_INIT_METHODS` (added in Task 1) and before the `// MAIN APP` section comment, insert:

```jsx
function WeightInitMethodCard({ method }) {
  return (
    <div
      style={{
        background: COLORS.surfaceLight,
        border: `1px solid ${COLORS.border}`,
        borderLeft: `3px solid ${method.color}`,
        borderRadius: 10,
        padding: 16,
      }}
    >
      <div style={{ marginBottom: 10 }}>
        <Badge text={method.label} color={method.color} />
      </div>
      <p style={{ color: COLORS.textDim, fontSize: 13, lineHeight: 1.6, marginBottom: 10 }}>
        {method.description}
      </p>
      <InfoBox type="info">
        <code style={{ fontFamily: "monospace" }}>{method.formula}</code>
      </InfoBox>
      <InfoBox type={method.note.type}>
        {method.note.type === "success" ? "✅ " : "⚠️ "}
        {method.note.text}
      </InfoBox>
      {method.example && (
        <InfoBox type="success">
          <strong>Örnek:</strong> {method.example}
        </InfoBox>
      )}
    </div>
  );
}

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
    </div>
  );
}
```

- [ ] **Step 2: Register the tab**

In `src/generative-ai-workshop.jsx`, modify the `tabs` array (currently lines 4115-4123):

```js
const tabs = [
  { key: "deep", label: "Derin Öğrenme", icon: "🧠", component: DeepLearningTab },
  { key: "activation", label: "Aktivasyon Fonksiyonları", icon: "📈", component: ActivationFunctionsTab },
  { key: "weightinit", label: "Ağırlık Başlatma", icon: "🎯", component: WeightInitTab },
  { key: "transformer", label: "Transformer", icon: "⚡", component: TransformerTab },
  { key: "tokenization", label: "Tokenization", icon: "✂️", component: TokenizationTab },
  { key: "llm", label: "LLM", icon: "🤖", component: LLMTab },
  { key: "prompt", label: "Prompt", icon: "📝", component: PromptTab },
  { key: "face", label: "Yüz Analizi", icon: "📸", component: FaceAnalysisTab },
];
```

(Only the new `"weightinit"` line is added; the rest is unchanged.)

- [ ] **Step 3: Lint**

Run: `npm run lint`
Expected: no new errors/warnings.

- [ ] **Step 4: Manually verify in the browser**

Run: `npm run dev`, open the app. Confirm:
- A new "🎯 Ağırlık Başlatma" tab button appears between "Aktivasyon Fonksiyonları" and "Transformer".
- Clicking it shows the header, intro paragraph, and the "🎯 Ağırlık Başlatma Yöntemleri" card with 5 method cards in a 2-column grid, in order: Zero, Random (naif), Normal/Uniform (küçük ölçek), Xavier/Glorot, Kaiming/He.
- Each card shows its colored left border matching its badge color, description, formula box, and a warning (⚠️) or success (✅) note.
- The Glorot and He cards additionally show a green "Örnek:" box with the 128→64 numeric calculation (Glorot: limit ≈ 0.177; He: std ≈ 0.125).

- [ ] **Step 5: Commit**

```bash
git add src/generative-ai-workshop.jsx
git commit -m "feat: add weight initialization tab with method cards"
```

---

### Task 3: Full verification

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
1. The new "Ağırlık Başlatma" tab appears in the nav bar in the correct position and shows correct content when clicked.
2. All 5 method cards appear in the correct order, correct colors, correct formulas.
3. The Glorot and He cards' 128→64 numeric examples are correctly computed and legible.
4. The grid layout doesn't break when the browser window is narrowed (responsive check).

- [ ] **Step 4: Commit (only if Step 1-3 required fixes)**

If any fixes were needed during the walkthrough, stage and commit them:

```bash
git add src/generative-ai-workshop.jsx
git commit -m "fix: address issues found in weight initialization tab walkthrough"
```

If no fixes were needed, skip this step — there is nothing to commit.
