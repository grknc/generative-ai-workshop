import { useState, useEffect, useRef, useCallback } from "react";
import FaceAnalysisTab from "./face-analysis-tab";
import { COLORS } from "./colors";
import { Card, Button, Slider, Badge, InfoBox } from "./shared-ui";

// ============================================================
// CONSTANTS & HELPERS
// ============================================================
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const relu = (x) => Math.max(0, x);
const softmax = (arr) => {
  const max = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
};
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

// ============================================================
// TAB 1: DEEP LEARNING
// ============================================================
function DeepLearningTab() {
  const [weights, setWeights] = useState([
    [0.5, -0.3],
    [0.2, 0.7],
    [-0.4, 0.6],
  ]);
  const [biases, setBiases] = useState([0.1, -0.2, 0.3]);
  const [inputs, setInputs] = useState([1.0, 0.5]);
  const [learningRate, setLearningRate] = useState(0.1);
  const [activationFn, setActivationFn] = useState("relu");
  const [step, setStep] = useState(0);
  const [epoch, setEpoch] = useState(0);
  const [lossHistory, setLossHistory] = useState([]);
  const [target, setTarget] = useState([1, 0, 0]);
  const [autoTrain, setAutoTrain] = useState(false);
  const intervalRef = useRef(null);

  const activate = (x) => (activationFn === "relu" ? relu(x) : sigmoid(x));

  // Forward pass: z = w0*x0 + w1*x1 + bias â†’ activation
  const forwardPass = useCallback(() => {
    const hidden = weights.map((w, i) =>
      activate(inputs[0] * w[0] + inputs[1] * w[1] + biases[i])
    );
    const output = softmax(hidden);
    const loss = target.reduce(
      (acc, t, i) => acc - t * Math.log(Math.max(output[i], 1e-7)),
      0
    );
    return { hidden, output, loss };
  }, [weights, biases, inputs, activationFn, target]);

  const trainStep = useCallback(() => {
    const { output, loss } = forwardPass();
    const errors = output.map((o, i) => o - target[i]);
    const newWeights = weights.map((w, i) =>
      w.map((wj, j) => wj - learningRate * errors[i] * inputs[j])
    );
    const newBiases = biases.map((b, i) => b - learningRate * errors[i]);
    setWeights(newWeights);
    setBiases(newBiases);
    setEpoch((e) => e + 1);
    setLossHistory((h) => [...h.slice(-49), loss]);
  }, [forwardPass, weights, biases, inputs, learningRate, target]);

  useEffect(() => {
    if (autoTrain) {
      intervalRef.current = setInterval(trainStep, 200);
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [autoTrain, trainStep]);

  const { hidden, output, loss } = forwardPass();

  const resetModel = () => {
    setWeights([
      [Math.random() - 0.5, Math.random() - 0.5],
      [Math.random() - 0.5, Math.random() - 0.5],
      [Math.random() - 0.5, Math.random() - 0.5],
    ]);
    setBiases([Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5]);
    setEpoch(0);
    setLossHistory([]);
    setAutoTrain(false);
  };

  return (
    <div>
      <h2
        style={{
          color: COLORS.white,
          fontSize: 28,
          marginBottom: 8,
          fontWeight: 700,
        }}
      >
        Derin Ã–ÄŸrenme Mimarisi
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Ä°leri yayÄ±lÄ±m (forward propagation) ve geri yayÄ±lÄ±m (backpropagation) sÃ¼reÃ§lerini
        interaktif olarak keÅŸfedin.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Neural Network Visualization */}
        <Card title="ðŸ§  Sinir AÄŸÄ± YapÄ±sÄ±">
          <svg viewBox="0 0 500 320" style={{ width: "100%" }}>
            {/* Connections */}
            {[0, 1].map((i) =>
              [0, 1, 2].map((j) => {
                const w = weights[j]?.[i] || 0;
                const opacity = Math.min(Math.abs(w) * 2, 1);
                const color = w > 0 ? COLORS.accent : COLORS.accentRed;
                return (
                  <line
                    key={`${i}-${j}`}
                    x1={80}
                    y1={100 + i * 120}
                    x2={250}
                    y2={60 + j * 100}
                    stroke={color}
                    strokeWidth={Math.abs(w) * 4 + 0.5}
                    opacity={opacity}
                  />
                );
              })
            )}
            {[0, 1, 2].map((i) =>
              [0, 1, 2].map((j) => (
                <line
                  key={`h-${i}-${j}`}
                  x1={250}
                  y1={60 + i * 100}
                  x2={420}
                  y2={60 + j * 100}
                  stroke={COLORS.accentBlue}
                  strokeWidth={1}
                  opacity={0.3}
                />
              ))
            )}
            {/* Input neurons */}
            {inputs.map((v, i) => (
              <g key={`in-${i}`}>
                <circle
                  cx={80}
                  cy={100 + i * 120}
                  r={28}
                  fill={COLORS.accentBlue}
                  opacity={0.8}
                />
                <text
                  x={80}
                  y={100 + i * 120}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fill="white"
                  fontSize={12}
                  fontWeight={600}
                >
                  {v.toFixed(1)}
                </text>
                <text
                  x={80}
                  y={100 + i * 120 + 42}
                  textAnchor="middle"
                  fill={COLORS.textMuted}
                  fontSize={10}
                >
                  Girdi {i + 1}
                </text>
              </g>
            ))}
            {/* Hidden neurons */}
            {hidden.map((v, i) => (
              <g key={`h-${i}`}>
                <circle
                  cx={250}
                  cy={60 + i * 100}
                  r={28}
                  fill={COLORS.accentPurple}
                  opacity={0.7 + v * 0.3}
                />
                <text
                  x={250}
                  y={60 + i * 100}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fill="white"
                  fontSize={11}
                  fontWeight={600}
                >
                  {v.toFixed(2)}
                </text>
                <text
                  x={250}
                  y={60 + i * 100 + 42}
                  textAnchor="middle"
                  fill={COLORS.textMuted}
                  fontSize={10}
                >
                  Gizli {i + 1}
                </text>
              </g>
            ))}
            {/* Output neurons */}
            {output.map((v, i) => (
              <g key={`o-${i}`}>
                <circle
                  cx={420}
                  cy={60 + i * 100}
                  r={28}
                  fill={target[i] === 1 ? COLORS.accent : COLORS.accentOrange}
                  opacity={0.5 + v * 0.5}
                />
                <text
                  x={420}
                  y={60 + i * 100}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fill="white"
                  fontSize={11}
                  fontWeight={600}
                >
                  {(v * 100).toFixed(1)}%
                </text>
                <text
                  x={420}
                  y={60 + i * 100 + 42}
                  textAnchor="middle"
                  fill={COLORS.textMuted}
                  fontSize={10}
                >
                  SÄ±nÄ±f {i + 1}
                </text>
              </g>
            ))}
            {/* Labels */}
            <text x={80} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Girdi KatmanÄ±
            </text>
            <text x={250} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Gizli Katman
            </text>
            <text x={420} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Ã‡Ä±ktÄ± KatmanÄ±
            </text>
          </svg>
        </Card>

        {/* Controls */}
        <div>
          <Card title="âš™ï¸ Parametreler">
            <Slider
              label="Girdi 1 (xâ‚)"
              value={inputs[0]}
              onChange={(v) => setInputs([v, inputs[1]])}
              min={-2}
              max={2}
              step={0.1}
            />
            <Slider
              label="Girdi 2 (xâ‚‚)"
              value={inputs[1]}
              onChange={(v) => setInputs([inputs[0], v])}
              min={-2}
              max={2}
              step={0.1}
            />
            <Slider
              label="Ã–ÄŸrenme OranÄ± (Î±)"
              value={learningRate}
              onChange={setLearningRate}
              min={0.001}
              max={1}
              step={0.001}
            />

            <div style={{ marginBottom: 12 }}>
              <span style={{ color: COLORS.textDim, fontSize: 13 }}>
                Aktivasyon Fonksiyonu:
              </span>
              <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                <Button
                  active={activationFn === "relu"}
                  onClick={() => setActivationFn("relu")}
                >
                  ReLU
                </Button>
                <Button
                  active={activationFn === "sigmoid"}
                  onClick={() => setActivationFn("sigmoid")}
                >
                  Sigmoid
                </Button>
              </div>
            </div>

            <div style={{ marginBottom: 12 }}>
              <span style={{ color: COLORS.textDim, fontSize: 13 }}>Hedef SÄ±nÄ±f:</span>
              <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                {[0, 1, 2].map((i) => (
                  <Button
                    key={i}
                    active={target[i] === 1}
                    onClick={() => setTarget([0, 0, 0].map((_, j) => (j === i ? 1 : 0)))}
                    color={COLORS.accentOrange}
                  >
                    SÄ±nÄ±f {i + 1}
                  </Button>
                ))}
              </div>
            </div>
          </Card>

          <Card title="ðŸš€ EÄŸitim">
            <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
              <Button
                onClick={trainStep}
                active
                style={{ background: `${COLORS.accent}22` }}
              >
                â–¶ Bir AdÄ±m
              </Button>
              <Button
                onClick={() => setAutoTrain(!autoTrain)}
                active={autoTrain}
                color={autoTrain ? COLORS.accentRed : COLORS.accent}
              >
                {autoTrain ? "â¸ Durdur" : "â© Otomatik EÄŸit"}
              </Button>
              <Button onClick={resetModel} color={COLORS.accentOrange}>
                ðŸ”„ SÄ±fÄ±rla
              </Button>
            </div>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 12,
              }}
            >
              <div
                style={{
                  background: COLORS.surfaceLight,
                  borderRadius: 8,
                  padding: 12,
                  textAlign: "center",
                }}
              >
                <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Epoch</div>
                <div
                  style={{
                    color: COLORS.accent,
                    fontSize: 24,
                    fontWeight: 700,
                  }}
                >
                  {epoch}
                </div>
              </div>
              <div
                style={{
                  background: COLORS.surfaceLight,
                  borderRadius: 8,
                  padding: 12,
                  textAlign: "center",
                }}
              >
                <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Loss</div>
                <div
                  style={{
                    color: loss < 0.5 ? COLORS.accent : COLORS.accentRed,
                    fontSize: 24,
                    fontWeight: 700,
                  }}
                >
                  {loss.toFixed(4)}
                </div>
              </div>
            </div>
            {/* Mini loss chart */}
            {lossHistory.length > 1 && (
              <div style={{ marginTop: 12 }}>
                <svg viewBox="0 0 300 60" style={{ width: "100%" }}>
                  <polyline
                    fill="none"
                    stroke={COLORS.accent}
                    strokeWidth={1.5}
                    points={lossHistory
                      .map((l, i) => {
                        const x = (i / (lossHistory.length - 1)) * 290 + 5;
                        const maxL = Math.max(...lossHistory, 1);
                        const y = 55 - (l / maxL) * 50;
                        return `${x},${y}`;
                      })
                      .join(" ")}
                  />
                </svg>
                <div
                  style={{
                    textAlign: "center",
                    color: COLORS.textMuted,
                    fontSize: 10,
                  }}
                >
                  Loss GrafiÄŸi
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Forward & Backprop explanation */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        <Card title="âž¡ï¸ Ä°leri YayÄ±lÄ±m (Forward Propagation)">
          <InfoBox type="info">
            <strong>FormÃ¼l:</strong> z = wâ‚Ã—xâ‚ + wâ‚‚Ã—xâ‚‚ + b â†’ a =
            {activationFn === "relu" ? " ReLU(z)" : " Ïƒ(z)"}
          </InfoBox>
          {/* Live calculation for each hidden neuron */}
          {weights.map((w, i) => {
            const z = inputs[0] * w[0] + inputs[1] * w[1] + biases[i];
            const a = activate(z);
            return (
              <div key={i} style={{
                background: COLORS.surfaceLight, borderRadius: 8, padding: 10, marginBottom: 8,
                fontSize: 12, fontFamily: "monospace", lineHeight: 1.8,
              }}>
                <div style={{ color: COLORS.accentPurple, fontWeight: 600, marginBottom: 2 }}>
                  Gizli {i + 1}:
                </div>
                <div style={{ color: COLORS.textDim }}>
                  z = ({inputs[0].toFixed(2)} Ã— {w[0].toFixed(3)}) + ({inputs[1].toFixed(2)} Ã— {w[1].toFixed(3)}) + ({biases[i].toFixed(3)})
                </div>
                <div style={{ color: COLORS.text }}>
                  z = {(inputs[0] * w[0]).toFixed(4)} + {(inputs[1] * w[1]).toFixed(4)} + {biases[i].toFixed(4)} = <strong style={{ color: COLORS.accentBlue }}>{z.toFixed(4)}</strong>
                </div>
                <div style={{ color: z < 0 && activationFn === "relu" ? COLORS.accentRed : COLORS.accent }}>
                  {activationFn === "relu" ? "ReLU" : "Ïƒ"}({z.toFixed(4)}) = <strong>{a.toFixed(4)}</strong>
                  {activationFn === "relu" && z < 0 && " (negatif â†’ 0)"}
                </div>
              </div>
            );
          })}
          <div style={{
            background: `${COLORS.accent}11`, borderRadius: 8, padding: 10, fontSize: 12,
            fontFamily: "monospace",
          }}>
            <div style={{ color: COLORS.accent, fontWeight: 600, marginBottom: 2 }}>Softmax:</div>
            <div style={{ color: COLORS.textDim }}>
              [{hidden.map(h => h.toFixed(3)).join(", ")}] â†’ [{output.map(o => (o * 100).toFixed(1) + "%").join(", ")}]
            </div>
          </div>
        </Card>
        <Card title="â¬…ï¸ Geri YayÄ±lÄ±m (Backpropagation)">
          <InfoBox type="warning">
            <strong>FormÃ¼l:</strong> w_new = w_old - Î± Ã— âˆ‚L/âˆ‚w
          </InfoBox>
          <div style={{ fontSize: 13, color: COLORS.text, lineHeight: 1.8 }}>
            <div>
              <Badge text="AdÄ±m 1" color={COLORS.accentRed} /> Hata hesaplanÄ±r (Cross-Entropy
              Loss)
            </div>
            <div>
              <Badge text="AdÄ±m 2" color={COLORS.accentOrange} /> Gradyan hesaplanÄ±r (âˆ‚L/âˆ‚w)
            </div>
            <div>
              <Badge text="AdÄ±m 3" color={COLORS.accentPurple} /> AÄŸÄ±rlÄ±klar gÃ¼ncellenir
            </div>
            <div>
              <Badge text="AdÄ±m 4" color={COLORS.accent} /> DÃ¶ngÃ¼ tekrarlanÄ±r (binlerce epoch)
            </div>
          </div>
          {/* Live error display */}
          <div style={{
            background: COLORS.surfaceLight, borderRadius: 8, padding: 10, marginTop: 12,
            fontSize: 12, fontFamily: "monospace",
          }}>
            <div style={{ color: COLORS.accentRed, fontWeight: 600, marginBottom: 4 }}>Hata (output - target):</div>
            {output.map((o, i) => (
              <div key={i} style={{ color: COLORS.textDim }}>
                SÄ±nÄ±f {i + 1}: {o.toFixed(4)} - {target[i]} = <span style={{ color: Math.abs(o - target[i]) > 0.1 ? COLORS.accentRed : COLORS.accent }}>{(o - target[i]).toFixed(4)}</span>
              </div>
            ))}
            <div style={{ color: COLORS.accentOrange, marginTop: 4 }}>
              Loss = {loss.toFixed(6)}
            </div>
          </div>
        </Card>
      </div>

      {/* Weight matrix */}
      <Card title="ðŸ“Š AÄŸÄ±rlÄ±k Matrisi (W)">
        <div style={{ overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              fontSize: 13,
            }}
          >
            <thead>
              <tr>
                <th style={{ padding: 8, color: COLORS.textMuted, textAlign: "left" }}></th>
                {["xâ‚", "xâ‚‚"].map((h) => (
                  <th
                    key={h}
                    style={{
                      padding: 8,
                      color: COLORS.accentBlue,
                      textAlign: "center",
                    }}
                  >
                    {h}
                  </th>
                ))}
                <th style={{ padding: 8, color: COLORS.accentPurple, textAlign: "center" }}>
                  Bias
                </th>
              </tr>
            </thead>
            <tbody>
              {weights.map((row, i) => (
                <tr key={i}>
                  <td style={{ padding: 8, color: COLORS.accentPurple, fontWeight: 600 }}>
                    h{i + 1}
                  </td>
                  {row.map((w, j) => (
                    <td
                      key={j}
                      style={{
                        padding: 8,
                        textAlign: "center",
                        color: w > 0 ? COLORS.accent : COLORS.accentRed,
                        fontFamily: "monospace",
                      }}
                    >
                      {w.toFixed(4)}
                    </td>
                  ))}
                  <td
                    style={{
                      padding: 8,
                      textAlign: "center",
                      color: COLORS.accentOrange,
                      fontFamily: "monospace",
                    }}
                  >
                    {biases[i].toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

// ============================================================
// TAB 2: TRANSFORMER
// ============================================================
function TransformerTab() {
  const [inputText, setInputText] = useState("Kediler Ã§ok sevimlidir");
  const [tokens, setTokens] = useState([]);
  const [attentionWeights, setAttentionWeights] = useState([]);
  const [selectedHead, setSelectedHead] = useState(0);
  const [showStage, setShowStage] = useState("all");
  const [embedDim, setEmbedDim] = useState(4);
  const [rawScores, setRawScores] = useState([]);
  const [selectedAttnRow, setSelectedAttnRow] = useState(null);

  // Generate stable raw scores only when text changes
  useEffect(() => {
    const words = inputText.split(/\s+/).filter(Boolean);
    setTokens(words);
    setSelectedAttnRow(null);

    const n = words.length;
    const heads = 4;
    const newRawScores = [];
    for (let h = 0; h < heads; h++) {
      const rawMatrix = [];
      for (let i = 0; i < n; i++) {
        const raw = [];
        for (let j = 0; j < n; j++) {
          raw.push(parseFloat(((Math.random() - 0.3) * 4).toFixed(2)));
        }
        rawMatrix.push(raw);
      }
      newRawScores.push(rawMatrix);
    }
    setRawScores(newRawScores);
  }, [inputText]);

  // Recalculate softmax when embedDim or rawScores change
  useEffect(() => {
    if (rawScores.length === 0) return;
    const dk = embedDim;
    const newWeights = rawScores.map((rawMatrix) =>
      rawMatrix.map((raw) => {
        const scaled = raw.map((r) => r / Math.sqrt(dk));
        const maxVal = Math.max(...scaled);
        const exps = scaled.map((s) => Math.exp(s - maxVal));
        const sum = exps.reduce((a, b) => a + b, 0);
        return exps.map((e) => e / sum);
      })
    );
    setAttentionWeights(newWeights);
  }, [rawScores, embedDim]);

  const stages = [
    {
      key: "tokenization",
      label: "Tokenization",
      color: COLORS.accentBlue,
      desc: "Metin token'lara ayrÄ±lÄ±r",
    },
    {
      key: "embedding",
      label: "Embedding",
      color: COLORS.accentPurple,
      desc: "Token'lar vektÃ¶rlere dÃ¶nÃ¼ÅŸtÃ¼rÃ¼lÃ¼r",
    },
    {
      key: "positional",
      label: "Positional Encoding",
      color: COLORS.accentOrange,
      desc: "Konum bilgisi eklenir",
    },
    {
      key: "attention",
      label: "Self-Attention",
      color: COLORS.accent,
      desc: "Q, K, V matrisleri hesaplanÄ±r",
    },
    {
      key: "ffn",
      label: "Feed Forward",
      color: COLORS.accentPink,
      desc: "Derinlemesine iÅŸleme",
    },
    {
      key: "output",
      label: "Output",
      color: COLORS.accentRed,
      desc: "Sonraki token tahmini",
    },
  ];

  const generateEmbedding = (token, dim) => {
    const seed = token.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
    return Array.from({ length: dim }, (_, i) =>
      parseFloat((Math.sin(seed * (i + 1) * 0.1) * 0.5 + Math.cos(seed * (i + 1) * 0.3) * 0.5).toFixed(3))
    );
  };

  return (
    <div>
      <h2
        style={{
          color: COLORS.white,
          fontSize: 28,
          marginBottom: 8,
          fontWeight: 700,
        }}
      >
        Transformer Mimarisi
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        "Attention is All You Need" - Transformer mimarisinin temel bileÅŸenlerini keÅŸfedin.
      </p>

      <Card title="ðŸ“ Girdi Metni">
        <input
          type="text"
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          style={{
            width: "100%",
            padding: "12px 16px",
            background: COLORS.surfaceLight,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 8,
            color: COLORS.text,
            fontSize: 16,
            fontFamily: "inherit",
            outline: "none",
            boxSizing: "border-box",
          }}
          placeholder="Bir cÃ¼mle yazÄ±n..."
        />
      </Card>

      {/* Pipeline stages */}
      <Card title="ðŸ”„ Transformer Pipeline">
        <div
          style={{
            display: "flex",
            gap: 4,
            marginBottom: 20,
            flexWrap: "wrap",
          }}
        >
          <Button active={showStage === "all"} onClick={() => setShowStage("all")}>
            TÃ¼mÃ¼
          </Button>
          {stages.map((s) => (
            <Button
              key={s.key}
              active={showStage === s.key}
              onClick={() => setShowStage(s.key)}
              color={s.color}
            >
              {s.label}
            </Button>
          ))}
        </div>

        {/* Tokenization */}
        {(showStage === "all" || showStage === "tokenization") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentBlue, margin: "0 0 8px 0", fontSize: 14 }}>
              1. Tokenization
            </h4>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {tokens.map((t, i) => (
                <div
                  key={i}
                  style={{
                    background: `${COLORS.accentBlue}22`,
                    border: `1px solid ${COLORS.accentBlue}44`,
                    borderRadius: 6,
                    padding: "6px 12px",
                    color: COLORS.accentBlue,
                    fontSize: 14,
                    fontWeight: 500,
                  }}
                >
                  <span style={{ color: COLORS.textMuted, fontSize: 10, marginRight: 4 }}>
                    [{i}]
                  </span>
                  {t}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Embedding */}
        {(showStage === "all" || showStage === "embedding") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentPurple, margin: "0 0 8px 0", fontSize: 14 }}>
              2. Embedding (d={embedDim})
            </h4>
            <Slider
              label="Embedding Boyutu"
              value={embedDim}
              onChange={(v) => setEmbedDim(Math.round(v))}
              min={2}
              max={8}
              step={1}
            />
            <InfoBox type={embedDim <= 3 ? "warning" : "info"}>
              <strong>dâ‚– = {embedDim}</strong> â†’ Attention'da Ã· âˆš{embedDim} = Ã· {Math.sqrt(embedDim).toFixed(2)} ile Ã¶lÃ§eklenir.{" "}
              {embedDim <= 3
                ? "KÃ¼Ã§Ã¼k dâ‚– â†’ daha keskin attention daÄŸÄ±lÄ±mÄ± (bir token baskÄ±n olur)"
                : embedDim >= 6
                ? "BÃ¼yÃ¼k dâ‚– â†’ daha yumuÅŸak attention daÄŸÄ±lÄ±mÄ± (dikkat daha eÅŸit daÄŸÄ±lÄ±r)"
                : "Orta dâ‚– â†’ dengeli attention daÄŸÄ±lÄ±mÄ±"}
              {" "}â€” Embedding boyutunu deÄŸiÅŸtirip attention heatmap'teki deÄŸiÅŸimi gÃ¶zlemleyin!
            </InfoBox>
            <div style={{ overflowX: "auto" }}>
              <table style={{ borderCollapse: "collapse", fontSize: 12 }}>
                <thead>
                  <tr>
                    <th style={{ padding: "4px 8px", color: COLORS.textMuted }}>Token</th>
                    {Array.from({ length: embedDim }, (_, i) => (
                      <th
                        key={i}
                        style={{
                          padding: "4px 8px",
                          color: COLORS.accentPurple,
                        }}
                      >
                        d{i}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tokens.map((t, i) => {
                    const emb = generateEmbedding(t, embedDim);
                    return (
                      <tr key={i}>
                        <td
                          style={{
                            padding: "4px 8px",
                            color: COLORS.text,
                            fontWeight: 500,
                          }}
                        >
                          {t}
                        </td>
                        {emb.map((v, j) => (
                          <td
                            key={j}
                            style={{
                              padding: "4px 8px",
                              color: v > 0 ? COLORS.accent : COLORS.accentRed,
                              fontFamily: "monospace",
                              textAlign: "center",
                            }}
                          >
                            {v}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Positional Encoding */}
        {(showStage === "all" || showStage === "positional") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentOrange, margin: "0 0 8px 0", fontSize: 14 }}>
              3. Positional Encoding
            </h4>
            <InfoBox type="warning">
              PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) â€” Her token'a konum bilgisi eklenir
            </InfoBox>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {tokens.map((t, i) => (
                <div
                  key={i}
                  style={{
                    background: COLORS.surfaceLight,
                    borderRadius: 6,
                    padding: "8px 12px",
                    textAlign: "center",
                  }}
                >
                  <div style={{ color: COLORS.text, fontSize: 13 }}>{t}</div>
                  <div style={{ color: COLORS.accentOrange, fontSize: 10, marginTop: 2 }}>
                    pos={i}
                  </div>
                  <div style={{ color: COLORS.textMuted, fontSize: 9 }}>
                    [{Math.sin(i * 0.1).toFixed(2)}, {Math.cos(i * 0.1).toFixed(2)}, ...]
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Self Attention */}
        {(showStage === "all" || showStage === "attention") &&
          attentionWeights.length > 0 && (
            <div style={{ marginBottom: 20 }}>
              <h4 style={{ color: COLORS.accent, margin: "0 0 8px 0", fontSize: 14 }}>
                4. Multi-Head Self-Attention
              </h4>
              <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                {[0, 1, 2, 3].map((h) => (
                  <Button
                    key={h}
                    active={selectedHead === h}
                    onClick={() => setSelectedHead(h)}
                    color={COLORS.accent}
                  >
                    Head {h + 1}
                  </Button>
                ))}
              </div>
              {/* Attention heatmap */}
              <div style={{ overflowX: "auto" }}>
                <table style={{ borderCollapse: "collapse" }}>
                  <thead>
                    <tr>
                      <th style={{ padding: 4 }}></th>
                      {tokens.map((t, i) => (
                        <th
                          key={i}
                          style={{
                            padding: "4px 6px",
                            color: COLORS.textDim,
                            fontSize: 11,
                            maxWidth: 60,
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {t}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tokens.map((t, i) => (
                      <tr
                        key={i}
                        onClick={() => setSelectedAttnRow(selectedAttnRow === i ? null : i)}
                        style={{
                          cursor: "pointer",
                          background: selectedAttnRow === i ? `${COLORS.accent}11` : "transparent",
                          transition: "background 0.2s",
                        }}
                      >
                        <td
                          style={{
                            padding: "4px 8px",
                            color: selectedAttnRow === i ? COLORS.accent : COLORS.textDim,
                            fontSize: 11,
                            fontWeight: 500,
                          }}
                        >
                          {t} {selectedAttnRow === i ? "â–¼" : "â–¶"}
                        </td>
                        {tokens.map((_, j) => {
                          const w =
                            attentionWeights[selectedHead]?.[i]?.[j] || 0;
                          return (
                            <td
                              key={j}
                              style={{
                                padding: 4,
                                textAlign: "center",
                              }}
                            >
                              <div
                                style={{
                                  width: 36,
                                  height: 28,
                                  borderRadius: 4,
                                  background: `rgba(0,212,170,${w})`,
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "center",
                                  fontSize: 9,
                                  color:
                                    w > 0.3 ? COLORS.bg : COLORS.textMuted,
                                  fontFamily: "monospace",
                                }}
                              >
                                {(w * 100).toFixed(0)}
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ color: COLORS.textMuted, fontSize: 10, marginTop: 4 }}>
                  ðŸ’¡ Bir satÄ±ra tÄ±klayarak softmax hesaplama adÄ±mlarÄ±nÄ± gÃ¶rÃ¼n
                </div>
              </div>

              {/* Softmax Calculation Breakdown */}
              {selectedAttnRow !== null && rawScores[selectedHead]?.[selectedAttnRow] && (() => {
                const row = rawScores[selectedHead][selectedAttnRow];
                const dk = embedDim;
                const sqrtDk = Math.sqrt(dk);
                const scaled = row.map((r) => r / sqrtDk);
                const maxVal = Math.max(...scaled);
                const shifted = scaled.map((s) => s - maxVal);
                const exps = shifted.map((s) => Math.exp(s));
                const sumExp = exps.reduce((a, b) => a + b, 0);
                const softmaxed = exps.map((e) => e / sumExp);
                const tokenName = tokens[selectedAttnRow];

                return (
                  <div
                    style={{
                      background: `${COLORS.accent}08`,
                      border: `1px solid ${COLORS.accent}33`,
                      borderRadius: 10,
                      padding: 20,
                      marginTop: 16,
                    }}
                  >
                    <h4 style={{ color: COLORS.accent, margin: "0 0 16px 0", fontSize: 15 }}>
                      ðŸ“ Softmax Hesaplama: "{tokenName}" token'Ä± iÃ§in
                    </h4>

                    {/* Step 1: Raw Scores */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="AdÄ±m 1" color={COLORS.accentBlue} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          QÂ·Káµ€ Ham SkorlarÄ± (Query Ã— Key)
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {tokens.map((t, j) => (
                          <div
                            key={j}
                            style={{
                              background: COLORS.surfaceLight,
                              borderRadius: 6,
                              padding: "8px 14px",
                              textAlign: "center",
                              minWidth: 70,
                            }}
                          >
                            <div style={{ color: COLORS.textMuted, fontSize: 10, marginBottom: 2 }}>{t}</div>
                            <div style={{ color: row[j] >= 0 ? COLORS.accentBlue : COLORS.accentRed, fontSize: 15, fontWeight: 700, fontFamily: "monospace" }}>
                              {row[j].toFixed(2)}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Step 2: Scale */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="AdÄ±m 2" color={COLORS.accentPurple} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          âˆšdâ‚– ile Ã–lÃ§ekleme (Ã· âˆš{dk} = Ã· {sqrtDk.toFixed(1)})
                        </span>
                      </div>
                      <InfoBox>
                        Neden Ã¶lÃ§ekliyoruz? BÃ¼yÃ¼k deÄŸerler softmax'ta bir token'Ä±n tÃ¼m dikkati almasÄ±na neden olur.
                        âˆšdâ‚– ile bÃ¶lmek gradyanlarÄ±n stabil kalmasÄ±nÄ± saÄŸlar.
                      </InfoBox>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {tokens.map((t, j) => (
                          <div
                            key={j}
                            style={{
                              background: COLORS.surfaceLight,
                              borderRadius: 6,
                              padding: "8px 14px",
                              textAlign: "center",
                              minWidth: 70,
                            }}
                          >
                            <div style={{ color: COLORS.textMuted, fontSize: 10, marginBottom: 2 }}>{t}</div>
                            <div style={{ color: COLORS.accentPurple, fontSize: 13, fontFamily: "monospace", marginBottom: 2 }}>
                              {row[j].toFixed(2)} Ã· {sqrtDk.toFixed(1)}
                            </div>
                            <div style={{ color: COLORS.text, fontSize: 15, fontWeight: 700, fontFamily: "monospace" }}>
                              = {scaled[j].toFixed(3)}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Step 3: Exponentiate */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="AdÄ±m 3" color={COLORS.accentOrange} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          e Ã¼ssÃ¼ alma (eË£)
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {tokens.map((t, j) => (
                          <div
                            key={j}
                            style={{
                              background: COLORS.surfaceLight,
                              borderRadius: 6,
                              padding: "8px 14px",
                              textAlign: "center",
                              minWidth: 70,
                            }}
                          >
                            <div style={{ color: COLORS.textMuted, fontSize: 10, marginBottom: 2 }}>{t}</div>
                            <div style={{ color: COLORS.accentOrange, fontSize: 13, fontFamily: "monospace", marginBottom: 2 }}>
                              e^({scaled[j].toFixed(2)})
                            </div>
                            <div style={{ color: COLORS.text, fontSize: 15, fontWeight: 700, fontFamily: "monospace" }}>
                              = {exps[j].toFixed(4)}
                            </div>
                          </div>
                        ))}
                      </div>
                      <div style={{ marginTop: 8, background: COLORS.surfaceLight, borderRadius: 6, padding: "8px 14px", display: "inline-block" }}>
                        <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Î£ eË£ = </span>
                        <span style={{ color: COLORS.accentOrange, fontSize: 14, fontWeight: 700, fontFamily: "monospace" }}>
                          {exps.map((e) => e.toFixed(4)).join(" + ")} = {sumExp.toFixed(4)}
                        </span>
                      </div>
                    </div>

                    {/* Step 4: Normalize */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="AdÄ±m 4" color={COLORS.accent} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          Normalize et (eË£áµ¢ Ã· Î£eË£) â†’ OlasÄ±lÄ±k daÄŸÄ±lÄ±mÄ±
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {tokens.map((t, j) => {
                          const pct = softmaxed[j] * 100;
                          const isMax = pct === Math.max(...softmaxed.map((s) => s * 100));
                          return (
                            <div
                              key={j}
                              style={{
                                background: isMax ? `${COLORS.accent}22` : COLORS.surfaceLight,
                                border: isMax ? `2px solid ${COLORS.accent}` : `1px solid ${COLORS.border}`,
                                borderRadius: 8,
                                padding: "10px 16px",
                                textAlign: "center",
                                minWidth: 80,
                              }}
                            >
                              <div style={{ color: isMax ? COLORS.accent : COLORS.textDim, fontSize: 11, marginBottom: 4, fontWeight: isMax ? 600 : 400 }}>{t}</div>
                              <div style={{ color: COLORS.textMuted, fontSize: 11, fontFamily: "monospace", marginBottom: 4 }}>
                                {exps[j].toFixed(3)} Ã· {sumExp.toFixed(3)}
                              </div>
                              <div style={{ color: isMax ? COLORS.accent : COLORS.text, fontSize: 22, fontWeight: 800, fontFamily: "monospace" }}>
                                {pct.toFixed(1)}%
                              </div>
                              {/* Mini bar */}
                              <div style={{ width: "100%", height: 4, background: COLORS.bg, borderRadius: 2, marginTop: 6, overflow: "hidden" }}>
                                <div style={{ width: `${pct}%`, height: "100%", background: COLORS.accent, borderRadius: 2, transition: "width 0.3s" }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* Verification */}
                    <div
                      style={{
                        background: COLORS.surfaceLight,
                        borderRadius: 8,
                        padding: 14,
                        fontSize: 12,
                        color: COLORS.text,
                        lineHeight: 1.8,
                      }}
                    >
                      <strong style={{ color: COLORS.accent }}>âœ… DoÄŸrulama:</strong>{" "}
                      {softmaxed.map((s) => (s * 100).toFixed(1) + "%").join(" + ")} ={" "}
                      <strong>{(softmaxed.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%</strong>
                      <span style={{ color: COLORS.textMuted }}> (toplam her zaman %100)</span>
                      <br />
                      <strong style={{ color: COLORS.accentOrange }}>ðŸŽ¯ SonuÃ§:</strong>{" "}
                      "{tokenName}" token'Ä± en Ã§ok{" "}
                      <strong style={{ color: COLORS.accent }}>
                        "{tokens[softmaxed.indexOf(Math.max(...softmaxed))]}"
                      </strong>{" "}
                      token'Ä±na dikkat ediyor (%{(Math.max(...softmaxed) * 100).toFixed(1)})
                    </div>
                  </div>
                );
              })()}
              <InfoBox type="success">
                Attention(Q,K,V) = softmax(QKáµ€ / âˆšdâ‚–) Ã— V â€” Her token diÄŸer token'lara ne
                kadar "dikkat" ettiÄŸini Ã¶ÄŸrenir
              </InfoBox>
            </div>
          )}

        {/* FFN & Output */}
        {(showStage === "all" || showStage === "ffn") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentPink, margin: "0 0 8px 0", fontSize: 14 }}>
              5. Feed-Forward Network
            </h4>
            <InfoBox>
              FFN(x) = max(0, xWâ‚ + bâ‚)Wâ‚‚ + bâ‚‚ â€” Her pozisyon baÄŸÄ±msÄ±z olarak iÅŸlenir (genellikle
              4Ã—d_model geniÅŸliÄŸinde)
            </InfoBox>
          </div>
        )}
        {(showStage === "all" || showStage === "output") && (
          <div>
            <h4 style={{ color: COLORS.accentRed, margin: "0 0 8px 0", fontSize: 14 }}>
              6. Ã‡Ä±ktÄ± â€” Sonraki Token Tahmini
            </h4>
            <InfoBox>
              Model, girdideki tÃ¼m token'larÄ± iÅŸledikten sonra sonraki en olasÄ± token'larÄ± tahmin eder.
              OlasÄ±lÄ±klar softmax ile hesaplanÄ±r.
            </InfoBox>
            {(() => {
              // Generate contextual predictions based on input
              const lastToken = tokens[tokens.length - 1] || "";
              const contextPredictions = {
                "sevimlidir": ["hayvanlar", "kediler", "onlar", "ve", "Ã§ok"],
                "gÃ¼zel": ["bir", "gÃ¼n", "olacak", "deÄŸil", "mi"],
                "kedi": ["Ã§ok", "bir", "yavru", "siyah", "ve"],
                "hava": ["gÃ¼zel", "soÄŸuk", "sÄ±cak", "kÃ¶tÃ¼", "bulutlu"],
                "Ã§ok": ["gÃ¼zel", "iyi", "fazla", "bÃ¼yÃ¼k", "Ã¶nemli"],
                "iyi": ["bir", "gÃ¼nler", "olacak", "deÄŸil", "ve"],
              };
              // Find best match or generate from last token
              const seed = lastToken.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
              const defaults = ["ve", "bir", "olan", "iÃ§in", "da"];
              const candidates = contextPredictions[lastToken.toLowerCase()] || defaults;
              // Generate probabilities
              const rawProbs = candidates.map((_, i) => Math.exp(-i * 0.7 + (Math.sin(seed + i) * 0.3)));
              const sumProbs = rawProbs.reduce((a, b) => a + b, 0);
              const probs = rawProbs.map(p => p / sumProbs);

              return (
                <div>
                  <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 8 }}>
                    "{tokens.join(" ")}" â†’ sonraki token ne olabilir?
                  </div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
                    {candidates.map((w, i) => (
                      <div
                        key={i}
                        style={{
                          background: i === 0 ? `${COLORS.accent}15` : COLORS.surfaceLight,
                          border: i === 0 ? `1px solid ${COLORS.accent}44` : `1px solid ${COLORS.border}`,
                          borderRadius: 8,
                          padding: "8px 14px",
                          textAlign: "center",
                          minWidth: 70,
                        }}
                      >
                        <div style={{ color: COLORS.text, fontSize: 14, fontWeight: i === 0 ? 600 : 400 }}>{w}</div>
                        <div style={{
                          width: "100%", height: 3, background: COLORS.bg, borderRadius: 2, margin: "6px 0 4px",
                        }}>
                          <div style={{ width: `${probs[i] * 100}%`, height: "100%", background: i === 0 ? COLORS.accent : COLORS.accentRed, borderRadius: 2 }} />
                        </div>
                        <div style={{
                          color: i === 0 ? COLORS.accent : COLORS.accentRed,
                          fontSize: 12, fontWeight: 700, fontFamily: "monospace",
                        }}>
                          {(probs[i] * 100).toFixed(1)}%
                        </div>
                      </div>
                    ))}
                  </div>
                  <div style={{ color: COLORS.textMuted, fontSize: 11 }}>
                    En yÃ¼ksek olasÄ±lÄ±klÄ± token seÃ§ilir (greedy) veya olasÄ±lÄ±k daÄŸÄ±lÄ±mÄ±ndan Ã¶rneklenir (sampling, temperature)
                  </div>
                </div>
              );
            })()}
          </div>
        )}
      </Card>
    </div>
  );
}

// ============================================================
// TAB 3: TOKENIZATION
// ============================================================
function TokenizationTab() {
  const [text, setText] = useState("BugÃ¼n hava Ã§ok gÃ¼zel. DÄ±ÅŸarÄ± Ã§Ä±kalÄ±m.");
  const [method, setMethod] = useState("word");
  const [customVocab, setCustomVocab] = useState("");

  const tokenize = (text, method) => {
    switch (method) {
      case "word":
        return text.match(/[\wÃ§ÄŸÄ±Ã¶ÅŸÃ¼Ã‡ÄžÄ°Ã–ÅžÃœ]+|[^\s\wÃ§ÄŸÄ±Ã¶ÅŸÃ¼Ã‡ÄžÄ°Ã–ÅžÃœ]+/g) || [];
      case "char":
        return text.split("");
      case "subword":
        // Simple BPE-like simulation
        const words = text.split(/\s+/);
        const result = [];
        words.forEach((w) => {
          if (w.length <= 3) {
            result.push(w);
          } else {
            // Split into subwords
            const mid = Math.ceil(w.length / 2);
            result.push(w.slice(0, mid));
            result.push("##" + w.slice(mid));
          }
        });
        return result;
      case "sentence":
        return text.match(/[^.!?]+[.!?]*/g)?.map((s) => s.trim()) || [text];
      default:
        return [text];
    }
  };

  const toks = tokenize(text, method);
  const colors = [
    COLORS.accentBlue,
    COLORS.accent,
    COLORS.accentPurple,
    COLORS.accentOrange,
    COLORS.accentPink,
    COLORS.accentRed,
  ];

  // Self-attention demo
  const [saText, setSaText] = useState("Kedi sÃ¼t iÃ§ti Ã§Ã¼nkÃ¼ o Ã§ok susadÄ±");
  const [saSelected, setSaSelected] = useState(null);

  const saTokens = saText.split(/\s+/).filter(Boolean);

  // Generate deterministic attention weights based on token content
  const generateAttentionWeights = (tokens, selectedIdx) => {
    if (selectedIdx === null || selectedIdx >= tokens.length) return [];
    const n = tokens.length;
    const selected = tokens[selectedIdx];
    const weights = [];

    for (let j = 0; j < n; j++) {
      const target = tokens[j];
      // Seed from character codes for determinism
      const seed = (selected.split("").reduce((a, c) => a + c.charCodeAt(0), 0) * 7 +
                    target.split("").reduce((a, c) => a + c.charCodeAt(0), 0) * 13 +
                    selectedIdx * 31 + j * 17);

      let score = 0;

      // Self-attention: token attends to itself moderately
      if (selectedIdx === j) {
        score = 0.15 + (Math.sin(seed * 0.1) * 0.1);
      }
      // Adjacent tokens get higher attention
      else if (Math.abs(selectedIdx - j) === 1) {
        score = 0.3 + (Math.sin(seed * 0.2) * 0.15);
      }
      // Further tokens get less
      else {
        score = 0.1 + Math.abs(Math.sin(seed * 0.3)) * 0.25;
      }

      // Boost: similar length tokens (proxy for syntactic similarity)
      if (Math.abs(selected.length - target.length) <= 1 && selectedIdx !== j) {
        score += 0.1;
      }

      weights.push(Math.max(0.02, score));
    }

    // Normalize to sum to 1
    const sum = weights.reduce((a, b) => a + b, 0);
    return weights.map(w => w / sum);
  };

  const saWeights = saSelected !== null ? generateAttentionWeights(saTokens, saSelected) : [];

  // Tokenizer methods comparison
  const [expandedMethod, setExpandedMethod] = useState(null);
  const tokenizerMethods = [
    {
      name: "BPE (Byte Pair Encoding)",
      desc: "En sÄ±k geÃ§en karakter Ã§iftlerini birleÅŸtirerek alt kelimeler oluÅŸturur",
      used: "GPT-2, GPT-3, GPT-4",
      color: COLORS.accentBlue,
      example: {
        input: "Ã¶ÄŸrenme",
        steps: [
          { step: "BaÅŸlangÄ±Ã§", tokens: ["Ã¶", "ÄŸ", "r", "e", "n", "m", "e"], note: "Her karakter ayrÄ± token" },
          { step: "BirleÅŸtir: e+n â†’ en", tokens: ["Ã¶", "ÄŸ", "r", "en", "m", "e"], note: "'en' Ã§ifti en sÄ±k â†’ birleÅŸtir" },
          { step: "BirleÅŸtir: m+e â†’ me", tokens: ["Ã¶", "ÄŸ", "r", "en", "me"], note: "'me' Ã§ifti sÄ±k â†’ birleÅŸtir" },
          { step: "BirleÅŸtir: en+me â†’ enme", tokens: ["Ã¶", "ÄŸ", "r", "enme"], note: "Alt kelime oluÅŸtu" },
          { step: "BirleÅŸtir: Ã¶+ÄŸ â†’ Ã¶ÄŸ", tokens: ["Ã¶ÄŸ", "r", "enme"], note: "Vocab'a eklenir" },
          { step: "SonuÃ§", tokens: ["Ã¶ÄŸ", "r", "enme"], note: "3 token â€” vocab boyutuna gÃ¶re durur" },
        ],
      },
    },
    {
      name: "WordPiece",
      desc: "BPE'ye benzer, ancak birleÅŸtirme kararÄ± olasÄ±lÄ±k hesabÄ±na dayanÄ±r",
      used: "BERT, DistilBERT",
      color: COLORS.accentPurple,
      example: {
        input: "oynuyorum",
        steps: [
          { step: "Kelime baÅŸÄ±", tokens: ["oynuyorum"], note: "Kelime vocab'da var mÄ±? â†’ HayÄ±r" },
          { step: "ParÃ§ala", tokens: ["oynu", "##yorum"], note: "## = kelime devamÄ± iÅŸareti" },
          { step: "Kontrol", tokens: ["oynu", "##yorum"], note: "'oynu' vocab'da? HayÄ±r â†’ daha bÃ¶l" },
          { step: "Alt parÃ§ala", tokens: ["oy", "##nu", "##yorum"], note: "'oy' vocab'da? Evet âœ“" },
          { step: "SonuÃ§", tokens: ["oy", "##nu", "##yorum"], note: "Likelihood en yÃ¼ksek bÃ¶lme seÃ§ilir" },
        ],
      },
    },
    {
      name: "SentencePiece",
      desc: "Dil baÄŸÄ±msÄ±z Ã§alÄ±ÅŸÄ±r, boÅŸluklarÄ± da token olarak ele alÄ±r",
      used: "T5, ALBERT, XLNet",
      color: COLORS.accent,
      example: {
        input: "Merhaba dÃ¼nya",
        steps: [
          { step: "Ham metin", tokens: ["M", "e", "r", "h", "a", "b", "a", "â–", "d", "Ã¼", "n", "y", "a"], note: "â– = boÅŸluk da token olarak iÅŸlenir" },
          { step: "BPE/Unigram", tokens: ["â–Mer", "haba", "â–dÃ¼n", "ya"], note: "Dil baÄŸÄ±msÄ±z â€” Ã¶n iÅŸlem gerekmez" },
          { step: "SonuÃ§", tokens: ["â–Mer", "haba", "â–dÃ¼n", "ya"], note: "4 token â€” Ã‡ince, Japonca, TÃ¼rkÃ§e hepsi aynÄ± ÅŸekilde" },
        ],
      },
    },
    {
      name: "Unigram LM",
      desc: "OlasÄ± token listesinden en iyi kombinasyonu seÃ§er",
      used: "XLNet, ALBERT",
      color: COLORS.accentOrange,
      example: {
        input: "gÃ¼neÅŸli",
        steps: [
          { step: "OlasÄ± bÃ¶lmeler", tokens: ["gÃ¼neÅŸli"], note: "TÃ¼m olasÄ± alt kelime kombinasyonlarÄ± hesaplanÄ±r" },
          { step: "SeÃ§enek 1", tokens: ["gÃ¼neÅŸ", "li"], note: "P = 0.72 â€” En yÃ¼ksek olasÄ±lÄ±k âœ“" },
          { step: "SeÃ§enek 2", tokens: ["gÃ¼n", "eÅŸ", "li"], note: "P = 0.45" },
          { step: "SeÃ§enek 3", tokens: ["g", "Ã¼", "n", "e", "ÅŸ", "l", "i"], note: "P = 0.08 â€” Karakter bazlÄ±, dÃ¼ÅŸÃ¼k olasÄ±lÄ±k" },
          { step: "SonuÃ§", tokens: ["gÃ¼neÅŸ", "li"], note: "En yÃ¼ksek likelihood'a sahip bÃ¶lme seÃ§ilir" },
        ],
      },
    },
    {
      name: "NLTK / spaCy",
      desc: "Kural tabanlÄ± klasik tokenizer'lardÄ±r",
      used: "AraÅŸtÄ±rma ve basit NLP projeleri",
      color: COLORS.accentPink,
      example: {
        input: "Dr. AyÅŸe'nin kedisi",
        steps: [
          { step: "Kural: BoÅŸluk", tokens: ["Dr.", "AyÅŸe'nin", "kedisi"], note: "Basit split â€” ama nokta sorunu!" },
          { step: "Kural: Noktalama", tokens: ["Dr.", "AyÅŸe", "'", "nin", "kedisi"], note: "KÄ±saltma kuralÄ±: Dr. bÃ¶lÃ¼nmez" },
          { step: "Kural: Ek ayÄ±rma", tokens: ["Dr.", "AyÅŸe", "'nin", "kedisi"], note: "TÃ¼rkÃ§e ek kurallarÄ± uygulanÄ±r" },
          { step: "SonuÃ§", tokens: ["Dr.", "AyÅŸe", "'nin", "kedisi"], note: "Kural bazlÄ± â€” dile Ã¶zgÃ¼ kurallar gerekir" },
        ],
      },
    },
  ];

  return (
    <div>
      <h2
        style={{
          color: COLORS.white,
          fontSize: 28,
          marginBottom: 8,
          fontWeight: 700,
        }}
      >
        Tokenization & Self-Attention
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        FarklÄ± tokenization yÃ¶ntemlerini deneyin ve Self-Attention mekanizmasÄ±nÄ± keÅŸfedin.
      </p>

      {/* Tokenization Demo */}
      <Card title="âœ‚ï¸ Tokenization Demosu">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={3}
          style={{
            width: "100%",
            padding: "12px 16px",
            background: COLORS.surfaceLight,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 8,
            color: COLORS.text,
            fontSize: 15,
            fontFamily: "inherit",
            resize: "vertical",
            outline: "none",
            marginBottom: 12,
            boxSizing: "border-box",
          }}
        />

        <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
          {[
            { key: "word", label: "Word Token" },
            { key: "char", label: "Character Token" },
            { key: "subword", label: "Subword Token" },
            { key: "sentence", label: "Sentence Token" },
          ].map((m) => (
            <Button
              key={m.key}
              active={method === m.key}
              onClick={() => setMethod(m.key)}
            >
              {m.label}
            </Button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 12 }}>
          {toks.map((t, i) => (
            <span
              key={i}
              style={{
                background: `${colors[i % colors.length]}22`,
                border: `1px solid ${colors[i % colors.length]}44`,
                color: colors[i % colors.length],
                padding: "4px 10px",
                borderRadius: 6,
                fontSize: 14,
                fontFamily: "monospace",
              }}
            >
              {t === " " ? "â–«" : t}
            </span>
          ))}
        </div>

        <div
          style={{
            display: "flex",
            gap: 20,
            background: COLORS.surfaceLight,
            borderRadius: 8,
            padding: 12,
          }}
        >
          <div>
            <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Token SayÄ±sÄ±:</span>{" "}
            <span style={{ color: COLORS.accent, fontWeight: 700 }}>{toks.length}</span>
          </div>
          <div>
            <span style={{ color: COLORS.textMuted, fontSize: 12 }}>YÃ¶ntem:</span>{" "}
            <span style={{ color: COLORS.accentBlue, fontWeight: 500 }}>
              {method === "word"
                ? "Kelime BazlÄ±"
                : method === "char"
                ? "Karakter BazlÄ±"
                : method === "subword"
                ? "Alt Kelime BazlÄ±"
                : "CÃ¼mle BazlÄ±"}
            </span>
          </div>
        </div>
      </Card>

      {/* Tokenizer Methods */}
      <Card title="ðŸ”§ PopÃ¼ler Tokenizer YÃ¶ntemleri">
        <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 12 }}>
          Bir yÃ¶nteme tÄ±klayarak adÄ±m adÄ±m Ã¶rneÄŸini gÃ¶rÃ¼n
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          {tokenizerMethods.map((m, i) => {
            const isExpanded = expandedMethod === i;
            return (
              <div
                key={i}
                onClick={() => setExpandedMethod(isExpanded ? null : i)}
                style={{
                  background: isExpanded ? `${m.color}11` : COLORS.surfaceLight,
                  borderRadius: 8,
                  padding: 16,
                  borderLeft: `3px solid ${m.color}`,
                  cursor: "pointer",
                  transition: "all 0.2s",
                  gridColumn: isExpanded ? "1 / -1" : "auto",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <div style={{ color: m.color, fontWeight: 600, marginBottom: 4, fontSize: 14 }}>
                    {m.name}
                  </div>
                  <span style={{ color: COLORS.textMuted, fontSize: 12 }}>{isExpanded ? "â–¼" : "â–¶"}</span>
                </div>
                <div style={{ color: COLORS.text, fontSize: 12, lineHeight: 1.5, marginBottom: 6 }}>
                  {m.desc}
                </div>
                <Badge text={m.used} color={m.color} />

                {isExpanded && m.example && (
                  <div style={{ marginTop: 16 }} onClick={(e) => e.stopPropagation()}>
                    <div style={{
                      background: COLORS.bg, borderRadius: 8, padding: 14, marginBottom: 12,
                    }}>
                      <div style={{ color: COLORS.textMuted, fontSize: 11, marginBottom: 4 }}>Girdi:</div>
                      <div style={{ color: COLORS.text, fontSize: 18, fontWeight: 600, fontFamily: "monospace" }}>
                        "{m.example.input}"
                      </div>
                    </div>

                    <div style={{ display: "flex", flexDirection: "column", gap: 0 }}>
                      {m.example.steps.map((s, si) => (
                        <div key={si} style={{ display: "flex", gap: 12 }}>
                          {/* Timeline */}
                          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", width: 24 }}>
                            <div style={{
                              width: 20, height: 20, borderRadius: "50%", flexShrink: 0,
                              background: si === m.example.steps.length - 1 ? m.color : COLORS.border,
                              display: "flex", alignItems: "center", justifyContent: "center",
                              fontSize: 10, fontWeight: 700, color: si === m.example.steps.length - 1 ? COLORS.bg : COLORS.textMuted,
                            }}>
                              {si + 1}
                            </div>
                            {si < m.example.steps.length - 1 && (
                              <div style={{ width: 2, flex: 1, minHeight: 12, background: COLORS.border }} />
                            )}
                          </div>
                          {/* Content */}
                          <div style={{ flex: 1, paddingBottom: 12 }}>
                            <div style={{ color: m.color, fontSize: 12, fontWeight: 600, marginBottom: 4 }}>
                              {s.step}
                            </div>
                            <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 4 }}>
                              {s.tokens.map((t, ti) => (
                                <span
                                  key={ti}
                                  style={{
                                    background: `${m.color}22`,
                                    border: `1px solid ${m.color}44`,
                                    color: m.color,
                                    padding: "2px 8px",
                                    borderRadius: 4,
                                    fontSize: 13,
                                    fontFamily: "monospace",
                                    fontWeight: 500,
                                  }}
                                >
                                  {t}
                                </span>
                              ))}
                            </div>
                            <div style={{ color: COLORS.textMuted, fontSize: 11 }}>{s.note}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </Card>

      {/* Self Attention Demo */}
      <Card title="ðŸŽ¯ Self-Attention MekanizmasÄ±">
        <InfoBox type="info">
          Bir token iÅŸlenirken, cÃ¼mledeki diÄŸer token'lara ne kadar "dikkat" ettiÄŸini gÃ¶sterir.
          Bir token'a tÄ±klayÄ±n!
        </InfoBox>
        <input
          type="text"
          value={saText}
          onChange={(e) => {
            setSaText(e.target.value);
            setSaSelected(null);
          }}
          style={{
            width: "100%",
            padding: "10px 14px",
            background: COLORS.surfaceLight,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 8,
            color: COLORS.text,
            fontSize: 15,
            fontFamily: "inherit",
            outline: "none",
            marginBottom: 16,
            boxSizing: "border-box",
          }}
        />
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 16 }}>
          {saTokens.map((t, i) => {
            const isSelected = saSelected === i;
            const attnVal = saWeights[i] || 0;
            return (
              <div
                key={i}
                onClick={() => setSaSelected(saSelected === i ? null : i)}
                style={{
                  padding: "10px 18px",
                  borderRadius: 8,
                  cursor: "pointer",
                  background: isSelected
                    ? `${COLORS.accent}33`
                    : saSelected !== null
                    ? `rgba(0,212,170,${attnVal * 1.5})`
                    : COLORS.surfaceLight,
                  border: isSelected
                    ? `2px solid ${COLORS.accent}`
                    : `1px solid ${COLORS.border}`,
                  color: COLORS.text,
                  fontSize: 16,
                  fontWeight: isSelected ? 700 : 400,
                  transition: "all 0.2s",
                  position: "relative",
                }}
              >
                {t}
                {saSelected !== null && !isSelected && saWeights.length > 0 && (
                  <div
                    style={{
                      position: "absolute",
                      top: -8,
                      right: -4,
                      background: COLORS.accent,
                      color: COLORS.bg,
                      fontSize: 9,
                      padding: "1px 5px",
                      borderRadius: 10,
                      fontWeight: 700,
                    }}
                  >
                    {(attnVal * 100).toFixed(0)}%
                  </div>
                )}
              </div>
            );
          })}
        </div>
        {saSelected !== null && (
          <div
            style={{
              background: COLORS.surfaceLight,
              borderRadius: 8,
              padding: 12,
              fontSize: 13,
              color: COLORS.text,
            }}
          >
            <strong style={{ color: COLORS.accent }}>"{saTokens[saSelected]}"</strong> token'Ä±
            iÅŸlenirken, cÃ¼mledeki diÄŸer token'lara olan dikkat aÄŸÄ±rlÄ±klarÄ± yukarÄ±da gÃ¶sterilmektedir.
          </div>
        )}
      </Card>
    </div>
  );
}

// ============================================================
// TAB 4: LLM ARCHITECTURE
// ============================================================
function LLMTab() {
  const [activeStage, setActiveStage] = useState("pretrain");
  const [apiKey, setApiKey] = useState("");
  const [prompt, setPrompt] = useState("");
  const [response, setResponse] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState("claude");
  const [evalCriteria, setEvalCriteria] = useState("cost");

  // Pre-training simulation
  const defaultSentences = [
    { text: "BugÃ¼n hava Ã§ok ___", options: ["gÃ¼zel", "kÃ¶tÃ¼", "soÄŸuk", "sÄ±cak", "gÃ¼neÅŸli"], correct: 0 },
    { text: "Kediler Ã§ok ___ hayvanlardÄ±r", options: ["sevimli", "tehlikeli", "bÃ¼yÃ¼k", "hÄ±zlÄ±", "aÄŸÄ±r"], correct: 0 },
    { text: "TÃ¼rkiye'nin baÅŸkenti ___", options: ["Ankara", "Ä°stanbul", "Ä°zmir", "Bursa", "Antalya"], correct: 0 },
    { text: "Sabah kahvaltÄ±da ___ iÃ§erim", options: ["Ã§ay", "su", "kahve", "sÃ¼t", "ayran"], correct: 0 },
    { text: "GÃ¼neÅŸ ___ doÄŸar", options: ["doÄŸudan", "batÄ±dan", "kuzeyden", "gÃ¼neyden", "yukarÄ±dan"], correct: 0 },
    { text: "YaÄŸmur yaÄŸÄ±nca ___ kullanÄ±rÄ±z", options: ["ÅŸemsiye", "gÃ¼neÅŸ gÃ¶zlÃ¼ÄŸÃ¼", "mayo", "terlik", "eldiven"], correct: 0 },
    { text: "Kitap okumak ___ geliÅŸtirir", options: ["zihni", "kaslarÄ±", "boyu", "hÄ±zÄ±", "aÄŸÄ±rlÄ±ÄŸÄ±"], correct: 0 },
    { text: "KÄ±ÅŸ mevsiminde hava ___ olur", options: ["soÄŸuk", "sÄ±cak", "Ä±lÄ±k", "nemli", "kuru"], correct: 0 },
  ];
  const [ptSentences, setPtSentences] = useState(defaultSentences);
  const [ptIndex, setPtIndex] = useState(0);
  const [ptPredictions, setPtPredictions] = useState(() => {
    const r = Array.from({ length: 5 }, () => Math.random());
    const s = r.reduce((a, b) => a + b, 0);
    return r.map(v => v / s);
  });
  const [ptEpoch, setPtEpoch] = useState(0);
  const [ptCorrect, setPtCorrect] = useState(0);
  const [ptSelected, setPtSelected] = useState(null);
  const [ptRevealed, setPtRevealed] = useState(false);
  const [ptCustomSentence, setPtCustomSentence] = useState("");
  const [ptCustomOptions, setPtCustomOptions] = useState("");
  const [ptCustomCorrect, setPtCustomCorrect] = useState(0);
  const [ptShowCustom, setPtShowCustom] = useState(false);

  const currentPtSentence = ptSentences[ptIndex % ptSentences.length];

  // Fine-tuning simulation
  const ftTaskSets = {
    sentiment: {
      name: "Duygu Analizi",
      examples: [
        { input: "Bu film harika!", label: "Pozitif" },
        { input: "Ã‡ok kÃ¶tÃ¼ bir deneyim", label: "Negatif" },
        { input: "Fiyat makul ama kalite dÃ¼ÅŸÃ¼k", label: "Karma" },
        { input: "MÃ¼kemmel mÃ¼ÅŸteri hizmeti", label: "Pozitif" },
        { input: "ÃœrÃ¼n beklediÄŸim gibi deÄŸil", label: "Negatif" },
      ],
      testPlaceholder: "Bir yorum yazÄ±p modeli test edin...",
      defaultTest: "Bu restoran gerÃ§ekten Ã§ok lezzetli",
      predict: (text) => {
        if (text.match(/gÃ¼zel|harika|mÃ¼kemmel|iyi|lezzetli|sÃ¼per|baÅŸarÄ±lÄ±|seviyorum|muhteÅŸem|enfes|beÄŸendim|tavsiye/i)) return "Pozitif";
        if (text.match(/kÃ¶tÃ¼|berbat|rezalet|fena|korkunÃ§|nefret|beÄŸenmedim|piÅŸman|kÄ±rÄ±k|bozuk|yetersiz/i)) return "Negatif";
        return "Karma";
      },
    },
    ner: {
      name: "VarlÄ±k Ä°smi TanÄ±ma (NER)",
      examples: [
        { input: "Ahmet dÃ¼n Ä°stanbul'a gitti", label: "Ahmetâ†’KÄ°ÅžÄ°, Ä°stanbulâ†’YER" },
        { input: "Apple yeni iPhone'u tanÄ±ttÄ±", label: "Appleâ†’ÅžÄ°RKET, iPhoneâ†’ÃœRÃœN" },
        { input: "TÃ¼rkiye Cumhuriyeti 1923'te kuruldu", label: "TÃ¼rkiye Cumhuriyetiâ†’ORG, 1923â†’TARÄ°H" },
        { input: "Dr. AyÅŸe YÄ±lmaz hastanede Ã§alÄ±ÅŸÄ±yor", label: "AyÅŸe YÄ±lmazâ†’KÄ°ÅžÄ°" },
        { input: "Tesla'nÄ±n hisseleri %5 yÃ¼kseldi", label: "Teslaâ†’ÅžÄ°RKET" },
      ],
      testPlaceholder: "Bir cÃ¼mle yazÄ±p varlÄ±klarÄ± bulun...",
      defaultTest: "Elon Musk dÃ¼n Berlin'de konuÅŸma yaptÄ±",
      predict: (text) => {
        const entities = [];
        const words = text.split(/\s+/);
        words.forEach(w => {
          const clean = w.replace(/[^a-zA-ZÃ§ÄŸÄ±Ã¶ÅŸÃ¼Ã‡ÄžÄ°Ã–ÅžÃœ]/g, "");
          if (clean && clean[0] === clean[0].toUpperCase() && clean.length > 1) {
            entities.push(`${clean}â†’KÄ°ÅžÄ°/YER`);
          }
        });
        return entities.length > 0 ? entities.join(", ") : "VarlÄ±k bulunamadÄ±";
      },
    },
    summarize: {
      name: "Metin Ã–zetleme",
      examples: [
        { input: "Yapay zeka, insan zekasÄ±nÄ± taklit eden sistemlerdir. Makine Ã¶ÄŸrenmesi, derin Ã¶ÄŸrenme ve doÄŸal dil iÅŸleme gibi alt dallarÄ± vardÄ±r.", label: "Ã–zet: YZ insan zekasÄ±nÄ± taklit eder; ML, DL, NLP alt dallarÄ±dÄ±r." },
        { input: "Python, 1991'de Guido van Rossum tarafÄ±ndan geliÅŸtirilmiÅŸ bir programlama dilidir. Basit sÃ¶zdizimi ile bilinir.", label: "Ã–zet: Python, 1991'de geliÅŸtirilen basit sÃ¶zdizimli bir dildir." },
        { input: "Ä°klim deÄŸiÅŸikliÄŸi sera gazlarÄ±nÄ±n artmasÄ±yla hÄ±zlanmaktadÄ±r. KÃ¼resel sÄ±caklÄ±klar son 100 yÄ±lda 1Â°C arttÄ±.", label: "Ã–zet: Sera gazlarÄ± iklim deÄŸiÅŸikliÄŸini hÄ±zlandÄ±rÄ±yor, sÄ±caklÄ±k 1Â°C arttÄ±." },
        { input: "Blockchain, merkezi olmayan ve ÅŸeffaf bir kayÄ±t tutma teknolojisidir. Bitcoin'in temelini oluÅŸturur.", label: "Ã–zet: Blockchain merkezi olmayan ÅŸeffaf kayÄ±t teknolojisidir." },
        { input: "Elektrikli araÃ§lar fosil yakÄ±tlara alternatif olarak geliÅŸtirilmektedir. Batarya teknolojisi hÄ±zla ilerliyor.", label: "Ã–zet: EV'ler fosil yakÄ±t alternatifi, batarya teknolojisi geliÅŸiyor." },
      ],
      testPlaceholder: "Ã–zetlenecek bir metin yazÄ±n...",
      defaultTest: "Transformer mimarisi 2017'de Google tarafÄ±ndan tanÄ±tÄ±ldÄ±. Attention mekanizmasÄ± ile Ã§alÄ±ÅŸÄ±r ve NLP'de devrim yarattÄ±.",
      predict: (text) => {
        const words = text.split(/\s+/);
        if (words.length <= 5) return text;
        return "Ã–zet: " + words.slice(0, Math.ceil(words.length * 0.4)).join(" ") + "...";
      },
    },
  };
  const [ftTask, setFtTask] = useState("sentiment");
  const [ftTrained, setFtTrained] = useState(0);
  const [ftTestInput, setFtTestInput] = useState(ftTaskSets.sentiment.defaultTest);
  const [ftAccuracy, setFtAccuracy] = useState(0.5);
  const [ftLoss, setFtLoss] = useState(1.2);
  const [ftCustomInput, setFtCustomInput] = useState("");
  const [ftCustomLabel, setFtCustomLabel] = useState("");
  const [ftExtraExamples, setFtExtraExamples] = useState([]);

  const currentFtTask = ftTaskSets[ftTask];
  const allFtExamples = [...currentFtTask.examples, ...ftExtraExamples];

  // RLHF simulation
  const rlhfScenarios = [
    {
      question: "Python'da bir listeyi nasÄ±l sÄ±ralarÄ±m?",
      responses: [
        { id: "A", text: "sorted() fonksiyonu kullanabilirsiniz. Ã–rnek:\n\nliste = [3, 1, 4, 1, 5]\nsirali = sorted(liste)\nprint(sirali)  # [1, 1, 3, 4, 5]\n\nYerinde sÄ±ralama iÃ§in liste.sort() da kullanÄ±labilir.\nsorted() orijinal listeyi deÄŸiÅŸtirmez, yeni liste dÃ¶ndÃ¼rÃ¼r.", quality: "high" },
        { id: "B", text: "sort() kullan.", quality: "low" },
        { id: "C", text: "Python'da sÄ±ralama iÃ§in sorted() veya .sort() metodu kullanÄ±lÄ±r. sorted() yeni liste dÃ¶ndÃ¼rÃ¼r, .sort() yerinde sÄ±ralar.", quality: "medium" },
      ],
    },
    {
      question: "Makine Ã¶ÄŸrenmesi ile derin Ã¶ÄŸrenme arasÄ±ndaki fark nedir?",
      responses: [
        { id: "A", text: "Makine Ã¶ÄŸrenmesi (ML), veriden Ã¶rÃ¼ntÃ¼ Ã¶ÄŸrenen algoritmalar genel kategorisidir.\n\nDerin Ã¶ÄŸrenme (DL), ML'nin bir alt dalÄ±dÄ±r ve Ã§ok katmanlÄ± sinir aÄŸlarÄ± kullanÄ±r.\n\nTemel farklar:\n- ML: Ã–zellik mÃ¼hendisliÄŸi gerektirir\n- DL: Ã–zellikleri otomatik Ã¶ÄŸrenir\n- DL daha fazla veri ve hesaplama gÃ¼cÃ¼ gerektirir\n- DL gÃ¶rÃ¼ntÃ¼, ses, metin gibi yapÄ±landÄ±rÄ±lmamÄ±ÅŸ veride Ã¼stÃ¼ndÃ¼r", quality: "high" },
        { id: "B", text: "Derin Ã¶ÄŸrenme daha iyidir.", quality: "low" },
        { id: "C", text: "ML algoritmalar kullanÄ±r, DL sinir aÄŸlarÄ± kullanÄ±r. DL, ML'nin alt dalÄ±dÄ±r ve daha fazla veri gerektirir.", quality: "medium" },
      ],
    },
    {
      question: "REST API nedir ve nasÄ±l Ã§alÄ±ÅŸÄ±r?",
      responses: [
        { id: "A", text: "REST (Representational State Transfer), web servisleri iÃ§in bir mimari stildir.\n\nTemel prensipler:\n- Stateless: Her istek baÄŸÄ±msÄ±zdÄ±r\n- HTTP metotlarÄ±: GET (oku), POST (oluÅŸtur), PUT (gÃ¼ncelle), DELETE (sil)\n- URL tabanlÄ± kaynak adresleme\n\nÃ–rnek:\nGET /api/users â†’ TÃ¼m kullanÄ±cÄ±larÄ± getir\nPOST /api/users â†’ Yeni kullanÄ±cÄ± oluÅŸtur\nGET /api/users/1 â†’ ID=1 kullanÄ±cÄ±yÄ± getir", quality: "high" },
        { id: "B", text: "API'dir, veri alÄ±ÅŸveriÅŸi yapar.", quality: "low" },
        { id: "C", text: "REST, HTTP protokolÃ¼ Ã¼zerinden Ã§alÄ±ÅŸan bir web servis mimarisidir. GET, POST, PUT, DELETE metotlarÄ±nÄ± kullanÄ±r ve stateless'tÄ±r.", quality: "medium" },
      ],
    },
  ];
  const [rlhfScenarioIdx, setRlhfScenarioIdx] = useState(0);
  const [rlhfRanking, setRlhfRanking] = useState([]);
  const [rlhfRewardTrained, setRlhfRewardTrained] = useState(false);
  const [rlhfModelScore, setRlhfModelScore] = useState(null);
  const [rlhfPpoStep, setRlhfPpoStep] = useState(0);

  const currentRlhf = rlhfScenarios[rlhfScenarioIdx % rlhfScenarios.length];

  const stages = {
    pretrain: {
      title: "Pre-training (Ã–n EÄŸitim)",
      color: COLORS.accentBlue,
      desc: 'BÃ¼yÃ¼k metin verisi Ã¼zerinde "sonraki kelimeyi tahmin et" gÃ¶revi ile eÄŸitilir. Etiketli veriye gerek yoktur.',
      details: [
        "BÃ¼yÃ¼k metin verisi (internet, kitaplar, vs.)",
        "Ã–z-denetimli Ã¶ÄŸrenme (self-supervised)",
        'GÃ¶rev: "Sonraki kelimeyi tahmin et"',
        "Milyarlarca parametre Ã¶ÄŸrenilir",
        "Ã‡Ä±ktÄ±: Temel model (foundation model)",
      ],
    },
    finetune: {
      title: "Fine-tuning (Ä°nce Ayar)",
      color: COLORS.accentPurple,
      desc: "Ã–n eÄŸitimden sonra, belirli gÃ¶revler iÃ§in daha kÃ¼Ã§Ã¼k ve Ã¶zel veri setleriyle modele ince ayar yapÄ±lÄ±r.",
      details: [
        "Ã–zel/etiketli veri seti kullanÄ±lÄ±r",
        "Denetimli Ã¶ÄŸrenme (supervised learning)",
        "Belirli bir gÃ¶reve Ã¶zelleÅŸtirilir",
        "Daha az veri ve hesaplama gerektirir",
        "Ã–rn: Soru-Cevap, Ã¶zetleme, Ã§eviri",
      ],
    },
    rlhf: {
      title: "RLHF (Ä°nsan Geri Bildirimi ile PekiÅŸtirmeli Ã–ÄŸrenme)",
      color: COLORS.accent,
      desc: "Ä°nsan deÄŸerlendiriciler modelin Ã§Ä±ktÄ±larÄ±nÄ± sÄ±ralar, model bu geri bildirimle hizalanÄ±r.",
      details: [
        "1. Model birden fazla yanÄ±t Ã¼retir",
        "2. Ä°nsan deÄŸerlendiriciler en iyiyi seÃ§er",
        "3. Ã–dÃ¼l modeli eÄŸitilir",
        "4. PPO ile model gÃ¼ncellenir",
        "SonuÃ§: Daha yararlÄ±, gÃ¼venli cevaplar",
      ],
    },
  };

  const evalData = {
    cost: {
      title: "Maliyet",
      icon: "ðŸ’°",
      models: [
        { name: "GPT-4o", score: 6, note: "Orta-yÃ¼ksek" },
        { name: "Claude 3.5", score: 5, note: "Orta" },
        { name: "Gemini 1.5", score: 4, note: "DÃ¼ÅŸÃ¼k-orta" },
        { name: "LLaMA 3", score: 9, note: "Ãœcretsiz (aÃ§Ä±k kaynak)" },
        { name: "Mistral", score: 8, note: "DÃ¼ÅŸÃ¼k" },
      ],
    },
    privacy: {
      title: "Gizlilik",
      icon: "ðŸ”’",
      models: [
        { name: "GPT-4o", score: 6, note: "Cloud tabanlÄ±" },
        { name: "Claude 3.5", score: 7, note: "Ä°yi veri politikasÄ±" },
        { name: "Gemini 1.5", score: 5, note: "Google ekosistemi" },
        { name: "LLaMA 3", score: 10, note: "Yerel Ã§alÄ±ÅŸtÄ±rÄ±labilir" },
        { name: "Mistral", score: 9, note: "Yerel Ã§alÄ±ÅŸtÄ±rÄ±labilir" },
      ],
    },
    performance: {
      title: "Performans",
      icon: "ðŸ“Š",
      models: [
        { name: "GPT-4o", score: 9, note: "En yÃ¼ksek" },
        { name: "Claude 3.5", score: 9, note: "Ã‡ok yÃ¼ksek" },
        { name: "Gemini 1.5", score: 8, note: "YÃ¼ksek" },
        { name: "LLaMA 3", score: 7, note: "Ä°yi" },
        { name: "Mistral", score: 7, note: "Ä°yi" },
      ],
    },
    context: {
      title: "BaÄŸlam UzunluÄŸu",
      icon: "ðŸ“",
      models: [
        { name: "GPT-4o", score: 8, note: "128K token" },
        { name: "Claude 3.5", score: 9, note: "200K token" },
        { name: "Gemini 1.5", score: 10, note: "1M+ token" },
        { name: "LLaMA 3", score: 6, note: "8K-128K" },
        { name: "Mistral", score: 5, note: "32K token" },
      ],
    },
    speed: {
      title: "HÄ±z",
      icon: "âš¡",
      models: [
        { name: "GPT-4o", score: 9, note: "Ã‡ok hÄ±zlÄ±" },
        { name: "Claude 3.5", score: 7, note: "HÄ±zlÄ±" },
        { name: "Gemini 1.5", score: 8, note: "HÄ±zlÄ±" },
        { name: "LLaMA 3", score: 6, note: "DonanÄ±ma baÄŸlÄ±" },
        { name: "Mistral", score: 8, note: "Ã‡ok hÄ±zlÄ±" },
      ],
    },
  };

  const callAPI = async () => {
    if (!apiKey || !prompt) return;
    setLoading(true);
    setResponse("");
    try {
      const res = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": apiKey,
          "anthropic-version": "2023-06-01",
          "anthropic-dangerous-direct-browser-access": "true",
        },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1024,
          messages: [{ role: "user", content: prompt }],
        }),
      });
      const data = await res.json();
      if (data.content) {
        setResponse(data.content.map((c) => c.text || "").join("\n"));
      } else if (data.error) {
        setResponse(`Hata: ${data.error.message}`);
      }
    } catch (err) {
      setResponse(`Hata: ${err.message}`);
    }
    setLoading(false);
  };

  const current = stages[activeStage];
  const currentEval = evalData[evalCriteria];

  return (
    <div>
      <h2
        style={{
          color: COLORS.white,
          fontSize: 28,
          marginBottom: 8,
          fontWeight: 700,
        }}
      >
        LLM Mimarisi & DeÄŸerlendirme
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        BÃ¼yÃ¼k Dil Modellerinin eÄŸitim sÃ¼reÃ§leri ve deÄŸerlendirme kriterleri.
      </p>

      {/* Training Pipeline */}
      <Card title="ðŸŽ“ LLM EÄŸitim Pipeline">
        <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
          {Object.entries(stages).map(([key, s]) => (
            <Button
              key={key}
              active={activeStage === key}
              onClick={() => setActiveStage(key)}
              color={s.color}
              style={{ flex: 1 }}
            >
              {s.title.split("(")[0].trim()}
            </Button>
          ))}
        </div>

        <div
          style={{
            background: `${current.color}11`,
            border: `1px solid ${current.color}33`,
            borderRadius: 10,
            padding: 20,
          }}
        >
          <h3 style={{ color: current.color, margin: "0 0 8px 0", fontSize: 18 }}>
            {current.title}
          </h3>
          <p style={{ color: COLORS.text, fontSize: 14, lineHeight: 1.6, margin: "0 0 16px 0" }}>
            {current.desc}
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {current.details.map((d, i) => (
              <div
                key={i}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <div
                  style={{
                    width: 6,
                    height: 6,
                    borderRadius: "50%",
                    background: current.color,
                    flexShrink: 0,
                  }}
                />
                <span style={{ color: COLORS.text, fontSize: 13 }}>{d}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Visual Pipeline */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            marginTop: 20,
            overflowX: "auto",
            paddingBottom: 8,
          }}
        >
          {[
            { label: "BÃ¼yÃ¼k Veri", color: COLORS.textMuted },
            { label: "â†’" },
            { label: "Pre-training", color: COLORS.accentBlue },
            { label: "â†’" },
            { label: "Temel Model", color: COLORS.textMuted },
            { label: "â†’" },
            { label: "Fine-tuning", color: COLORS.accentPurple },
            { label: "â†’" },
            { label: "RLHF", color: COLORS.accent },
            { label: "â†’" },
            { label: "HizalanmÄ±ÅŸ Model", color: COLORS.accentOrange },
          ].map((item, i) =>
            item.label === "â†’" ? (
              <span key={i} style={{ color: COLORS.textMuted, fontSize: 18 }}>
                â†’
              </span>
            ) : (
              <div
                key={i}
                style={{
                  background: item.color ? `${item.color}22` : "transparent",
                  border: `1px solid ${item.color || COLORS.border}44`,
                  borderRadius: 8,
                  padding: "6px 14px",
                  color: item.color || COLORS.text,
                  fontSize: 12,
                  fontWeight: 500,
                  whiteSpace: "nowrap",
                }}
              >
                {item.label}
              </div>
            )
          )}
        </div>
      </Card>

      {/* ===== INTERACTIVE SIMULATIONS ===== */}

      {/* Pre-training Simulation */}
      {activeStage === "pretrain" && (
        <Card title="ðŸŽ® Pre-training SimÃ¼lasyonu: Sonraki Kelimeyi Tahmin Et">
          <InfoBox type="info">
            Pre-training sÄ±rasÄ±nda model, cÃ¼mledeki maskelenmiÅŸ kelimeyi tahmin etmeye Ã§alÄ±ÅŸÄ±r.
            Siz de modelin rolÃ¼ne geÃ§in! Her cÃ¼mlenin kendine ait doÄŸru cevabÄ± vardÄ±r.
          </InfoBox>

          {/* Sentence display */}
          <div style={{
            background: COLORS.surfaceLight,
            borderRadius: 10,
            padding: 20,
            marginBottom: 16,
            textAlign: "center",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>
                CÃ¼mle {(ptIndex % ptSentences.length) + 1} / {ptSentences.length}
              </div>
              <Badge text={`Epoch ${ptEpoch}`} color={COLORS.accentBlue} />
            </div>
            <div style={{ color: COLORS.text, fontSize: 20, fontWeight: 600, lineHeight: 1.6 }}>
              {currentPtSentence.text.split("___")[0]}
              <span style={{
                background: ptRevealed ? (ptSelected === currentPtSentence.correct ? `${COLORS.accent}33` : `${COLORS.accentRed}33`) : `${COLORS.accentBlue}33`,
                border: `2px dashed ${ptRevealed ? (ptSelected === currentPtSentence.correct ? COLORS.accent : COLORS.accentRed) : COLORS.accentBlue}`,
                borderRadius: 6,
                padding: "2px 16px",
                color: ptRevealed ? (ptSelected === currentPtSentence.correct ? COLORS.accent : COLORS.accentRed) : COLORS.accentBlue,
                margin: "0 4px",
              }}>
                {ptRevealed && ptSelected !== null ? currentPtSentence.options[ptSelected] : "???"}
              </span>
              {currentPtSentence.text.split("___")[1] || ""}
            </div>
            {ptRevealed && ptSelected !== currentPtSentence.correct && (
              <div style={{ color: COLORS.accent, fontSize: 14, marginTop: 8 }}>
                DoÄŸru cevap: <strong>{currentPtSentence.options[currentPtSentence.correct]}</strong>
              </div>
            )}
          </div>

          {/* Options */}
          <div style={{ marginBottom: 16 }}>
            <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8 }}>
              Model tahminleri (olasÄ±lÄ±k daÄŸÄ±lÄ±mÄ±):
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {currentPtSentence.options.map((opt, i) => {
                const prob = ptPredictions[i] || 0;
                const isSelected = ptSelected === i;
                const isCorrectAnswer = i === currentPtSentence.correct;
                return (
                  <div
                    key={i}
                    onClick={() => {
                      if (!ptRevealed) {
                        setPtSelected(i);
                        setPtRevealed(true);
                        setPtEpoch(e => e + 1);
                        if (i === currentPtSentence.correct) setPtCorrect(c => c + 1);
                      }
                    }}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 12,
                      padding: "10px 16px",
                      borderRadius: 8,
                      cursor: ptRevealed ? "default" : "pointer",
                      background: ptRevealed && isCorrectAnswer
                        ? `${COLORS.accent}15`
                        : ptRevealed && isSelected && !isCorrectAnswer
                        ? `${COLORS.accentRed}15`
                        : COLORS.surfaceLight,
                      border: ptRevealed && isCorrectAnswer
                        ? `2px solid ${COLORS.accent}`
                        : ptRevealed && isSelected && !isCorrectAnswer
                        ? `2px solid ${COLORS.accentRed}`
                        : `1px solid ${COLORS.border}`,
                      transition: "all 0.2s",
                    }}
                  >
                    <div style={{ color: COLORS.text, fontSize: 15, fontWeight: 500, width: 90 }}>
                      {opt}
                    </div>
                    <div style={{
                      flex: 1, height: 20, background: COLORS.bg,
                      borderRadius: 4, overflow: "hidden",
                    }}>
                      <div style={{
                        width: `${prob * 100}%`,
                        height: "100%",
                        background: ptRevealed && isCorrectAnswer ? COLORS.accent : COLORS.accentBlue,
                        borderRadius: 4,
                        transition: "width 0.5s ease",
                      }} />
                    </div>
                    <div style={{
                      color: COLORS.accentBlue, fontSize: 14, fontWeight: 700,
                      fontFamily: "monospace", width: 50, textAlign: "right",
                    }}>
                      {(prob * 100).toFixed(1)}%
                    </div>
                    {ptRevealed && isCorrectAnswer && <span style={{ color: COLORS.accent, fontSize: 14 }}>âœ“</span>}
                    {ptRevealed && isSelected && !isCorrectAnswer && <span style={{ color: COLORS.accentRed, fontSize: 14 }}>âœ—</span>}
                  </div>
                );
              })}
            </div>
          </div>

          {ptRevealed && (
            <div style={{ marginBottom: 16 }}>
              <InfoBox type={ptSelected === currentPtSentence.correct ? "success" : "warning"}>
                {ptSelected === currentPtSentence.correct
                  ? "âœ… DoÄŸru! Model de zamanla bu tahminini gÃ¼Ã§lendirir."
                  : `âŒ DoÄŸru cevap "${currentPtSentence.options[currentPtSentence.correct]}". Model hatasÄ±ndan Ã¶ÄŸrenir â€” sonraki epoch'ta doÄŸru cevabÄ±n olasÄ±lÄ±ÄŸÄ± artacak.`}
                <br />
                <strong>Backpropagation:</strong> Hata gradyanÄ± hesaplanÄ±r â†’ AÄŸÄ±rlÄ±klar gÃ¼ncellenir â†’ "{currentPtSentence.options[currentPtSentence.correct]}" olasÄ±lÄ±ÄŸÄ± artar.
              </InfoBox>
              <Button
                onClick={() => {
                  setPtRevealed(false);
                  setPtSelected(null);
                  setPtIndex(idx => idx + 1);
                  const r = Array.from({ length: currentPtSentence.options.length }, () => Math.random());
                  const s = r.reduce((a, b) => a + b, 0);
                  setPtPredictions(r.map(v => v / s));
                }}
                active
                style={{ background: `${COLORS.accentBlue}22` }}
              >
                â–¶ Sonraki CÃ¼mle (Epoch {ptEpoch + 1})
              </Button>
            </div>
          )}

          {/* Stats */}
          <div style={{ display: "flex", gap: 16, marginBottom: 20 }}>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 12, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Epoch</div>
              <div style={{ color: COLORS.accentBlue, fontSize: 22, fontWeight: 700 }}>{ptEpoch}</div>
            </div>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 12, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>DoÄŸru / Toplam</div>
              <div style={{ color: COLORS.accent, fontSize: 22, fontWeight: 700 }}>{ptCorrect}/{ptEpoch}</div>
            </div>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 12, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>DoÄŸruluk</div>
              <div style={{ color: ptEpoch > 0 && ptCorrect / ptEpoch > 0.6 ? COLORS.accent : COLORS.accentOrange, fontSize: 22, fontWeight: 700 }}>
                {ptEpoch > 0 ? ((ptCorrect / ptEpoch) * 100).toFixed(0) : 0}%
              </div>
            </div>
          </div>

          {/* Controls: Reset + Add Custom */}
          <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
            <Button
              onClick={() => {
                setPtIndex(0);
                setPtEpoch(0);
                setPtCorrect(0);
                setPtSelected(null);
                setPtRevealed(false);
                setPtSentences(defaultSentences);
                const r = Array.from({ length: 5 }, () => Math.random());
                const s = r.reduce((a, b) => a + b, 0);
                setPtPredictions(r.map(v => v / s));
              }}
              color={COLORS.accentOrange}
            >
              ðŸ”„ SÄ±fÄ±rla
            </Button>
            <Button
              onClick={() => setPtShowCustom(!ptShowCustom)}
              active={ptShowCustom}
              color={COLORS.accentPurple}
            >
              âž• Ã–zel CÃ¼mle Ekle
            </Button>
          </div>

          {/* Custom sentence form */}
          {ptShowCustom && (
            <div style={{
              background: `${COLORS.accentPurple}11`,
              border: `1px solid ${COLORS.accentPurple}33`,
              borderRadius: 10,
              padding: 16,
            }}>
              <div style={{ color: COLORS.accentPurple, fontSize: 14, fontWeight: 600, marginBottom: 12 }}>
                Ã–zel CÃ¼mle Ekle
              </div>
              <div style={{ marginBottom: 10 }}>
                <label style={{ color: COLORS.textDim, fontSize: 12, display: "block", marginBottom: 4 }}>
                  CÃ¼mle (___ ile boÅŸluk belirtin):
                </label>
                <input
                  type="text"
                  value={ptCustomSentence}
                  onChange={(e) => setPtCustomSentence(e.target.value)}
                  placeholder="Ã–rn: Ä°stanbul'da en Ã§ok ___ yenir"
                  style={{
                    width: "100%", padding: "10px 14px", background: COLORS.surfaceLight,
                    border: `1px solid ${COLORS.border}`, borderRadius: 8, color: COLORS.text,
                    fontSize: 14, fontFamily: "inherit", outline: "none", boxSizing: "border-box",
                  }}
                />
              </div>
              <div style={{ marginBottom: 10 }}>
                <label style={{ color: COLORS.textDim, fontSize: 12, display: "block", marginBottom: 4 }}>
                  SeÃ§enekler (virgÃ¼lle ayÄ±rÄ±n, ilk seÃ§enek doÄŸru cevap):
                </label>
                <input
                  type="text"
                  value={ptCustomOptions}
                  onChange={(e) => setPtCustomOptions(e.target.value)}
                  placeholder="Ã–rn: balÄ±k, pizza, hamburger, dÃ¶ner, lahmacun"
                  style={{
                    width: "100%", padding: "10px 14px", background: COLORS.surfaceLight,
                    border: `1px solid ${COLORS.border}`, borderRadius: 8, color: COLORS.text,
                    fontSize: 14, fontFamily: "inherit", outline: "none", boxSizing: "border-box",
                  }}
                />
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <Button
                  onClick={() => {
                    const opts = ptCustomOptions.split(",").map(o => o.trim()).filter(Boolean);
                    if (ptCustomSentence.includes("___") && opts.length >= 2) {
                      setPtSentences(prev => [...prev, {
                        text: ptCustomSentence,
                        options: opts.slice(0, 5),
                        correct: 0,
                      }]);
                      setPtCustomSentence("");
                      setPtCustomOptions("");
                      setPtShowCustom(false);
                    }
                  }}
                  active
                  disabled={!ptCustomSentence.includes("___") || ptCustomOptions.split(",").filter(o => o.trim()).length < 2}
                  color={COLORS.accentPurple}
                  style={{ background: `${COLORS.accentPurple}22` }}
                >
                  âœ… Ekle
                </Button>
                <span style={{ color: COLORS.textMuted, fontSize: 11 }}>
                  Toplam {ptSentences.length} cÃ¼mle mevcut
                </span>
              </div>
            </div>
          )}
        </Card>
      )}

      {/* Fine-tuning Simulation */}
      {activeStage === "finetune" && (
        <Card title={`ðŸŽ® Fine-tuning SimÃ¼lasyonu: ${currentFtTask.name}`}>
          <InfoBox type="info">
            Temel model, Ã¶zel etiketli veri ile belirli bir gÃ¶reve ince ayar yapÄ±lÄ±r.
            FarklÄ± gÃ¶rev tÃ¼rlerini seÃ§in ve eÄŸitim sÃ¼recini gÃ¶zlemleyin.
          </InfoBox>

          {/* Task selector */}
          <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
            {Object.entries(ftTaskSets).map(([key, task]) => (
              <Button
                key={key}
                active={ftTask === key}
                onClick={() => {
                  setFtTask(key);
                  setFtTrained(0);
                  setFtAccuracy(0.5);
                  setFtLoss(1.2);
                  setFtTestInput(task.defaultTest);
                  setFtExtraExamples([]);
                }}
                color={COLORS.accentPurple}
              >
                {task.name}
              </Button>
            ))}
          </div>

          {/* Training examples */}
          <div style={{ marginBottom: 20 }}>
            <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8, fontWeight: 500 }}>
              EÄŸitim Verisi ({ftTrained}/{allFtExamples.length} eÄŸitildi):
            </div>
            {allFtExamples.map((ex, i) => {
              const isTrained = i < ftTrained;
              return (
                <div
                  key={i}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 12,
                    padding: "10px 16px",
                    marginBottom: 6,
                    borderRadius: 8,
                    background: isTrained ? `${COLORS.accent}08` : COLORS.surfaceLight,
                    border: `1px solid ${isTrained ? COLORS.accent + "44" : COLORS.border}`,
                    opacity: isTrained ? 0.7 : 1,
                  }}
                >
                  <div style={{
                    width: 24, height: 24, borderRadius: "50%",
                    background: isTrained ? COLORS.accent : COLORS.border,
                    display: "flex", alignItems: "center", justifyContent: "center",
                    fontSize: 12, color: isTrained ? COLORS.bg : COLORS.textMuted,
                    flexShrink: 0,
                  }}>
                    {isTrained ? "âœ“" : i + 1}
                  </div>
                  <div style={{ flex: 1, color: COLORS.text, fontSize: 13 }}>"{ex.input}"</div>
                  <Badge
                    text={ex.label}
                    color={ex.label.includes("Pozitif") || ex.label.includes("Ã–zet") ? COLORS.accent : ex.label.includes("Negatif") ? COLORS.accentRed : COLORS.accentOrange}
                  />
                </div>
              );
            })}

            <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
              <Button
                onClick={() => {
                  if (ftTrained < allFtExamples.length) {
                    setFtTrained(t => t + 1);
                    setFtAccuracy(a => Math.min(0.98, a + 0.09 + Math.random() * 0.03));
                    setFtLoss(l => Math.max(0.05, l - 0.2 - Math.random() * 0.1));
                  }
                }}
                active
                disabled={ftTrained >= allFtExamples.length}
                style={{ background: `${COLORS.accentPurple}22` }}
                color={COLORS.accentPurple}
              >
                {ftTrained >= allFtExamples.length ? "âœ… TÃ¼m Ã¶rnekler eÄŸitildi!" : `â–¶ Ã–rnek ${ftTrained + 1}'i EÄŸit`}
              </Button>
              <Button
                onClick={() => {
                  setFtTrained(0);
                  setFtAccuracy(0.5);
                  setFtLoss(1.2);
                  setFtExtraExamples([]);
                }}
                color={COLORS.accentOrange}
              >
                ðŸ”„ SÄ±fÄ±rla
              </Button>
            </div>
          </div>

          {/* Add custom example */}
          <div style={{
            background: COLORS.surfaceLight,
            borderRadius: 8,
            padding: 14,
            marginBottom: 16,
          }}>
            <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8, fontWeight: 500 }}>
              âž• Ã–zel EÄŸitim Verisi Ekle:
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <input
                type="text"
                value={ftCustomInput}
                onChange={(e) => setFtCustomInput(e.target.value)}
                placeholder="Metin..."
                style={{
                  flex: 1, padding: "8px 12px", background: COLORS.bg,
                  border: `1px solid ${COLORS.border}`, borderRadius: 6, color: COLORS.text,
                  fontSize: 13, fontFamily: "inherit", outline: "none",
                }}
              />
              <input
                type="text"
                value={ftCustomLabel}
                onChange={(e) => setFtCustomLabel(e.target.value)}
                placeholder="Etiket..."
                style={{
                  width: 120, padding: "8px 12px", background: COLORS.bg,
                  border: `1px solid ${COLORS.border}`, borderRadius: 6, color: COLORS.text,
                  fontSize: 13, fontFamily: "inherit", outline: "none",
                }}
              />
              <Button
                onClick={() => {
                  if (ftCustomInput && ftCustomLabel) {
                    setFtExtraExamples(prev => [...prev, { input: ftCustomInput, label: ftCustomLabel }]);
                    setFtCustomInput("");
                    setFtCustomLabel("");
                  }
                }}
                active
                disabled={!ftCustomInput || !ftCustomLabel}
                color={COLORS.accentPurple}
              >
                Ekle
              </Button>
            </div>
          </div>

          {/* Metrics */}
          <div style={{ display: "flex", gap: 16, marginBottom: 20 }}>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 14, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Accuracy</div>
              <div style={{ color: COLORS.accent, fontSize: 24, fontWeight: 700 }}>{(ftAccuracy * 100).toFixed(1)}%</div>
              <div style={{ width: "100%", height: 4, background: COLORS.bg, borderRadius: 2, marginTop: 6 }}>
                <div style={{ width: `${ftAccuracy * 100}%`, height: "100%", background: COLORS.accent, borderRadius: 2, transition: "width 0.5s" }} />
              </div>
            </div>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 14, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Loss</div>
              <div style={{ color: ftLoss > 0.5 ? COLORS.accentRed : COLORS.accent, fontSize: 24, fontWeight: 700 }}>{ftLoss.toFixed(4)}</div>
              <div style={{ width: "100%", height: 4, background: COLORS.bg, borderRadius: 2, marginTop: 6 }}>
                <div style={{ width: `${Math.max(0, (1 - ftLoss) * 100)}%`, height: "100%", background: COLORS.accentPurple, borderRadius: 2, transition: "width 0.5s" }} />
              </div>
            </div>
          </div>

          {/* Test */}
          <div style={{
            background: `${COLORS.accentPurple}11`,
            border: `1px solid ${COLORS.accentPurple}33`,
            borderRadius: 10, padding: 16,
          }}>
            <div style={{ color: COLORS.accentPurple, fontSize: 14, fontWeight: 600, marginBottom: 8 }}>
              ðŸ§ª Fine-tuned Modeli Test Et
            </div>
            <input
              type="text"
              value={ftTestInput}
              onChange={(e) => setFtTestInput(e.target.value)}
              style={{
                width: "100%", padding: "10px 14px", background: COLORS.surfaceLight,
                border: `1px solid ${COLORS.border}`, borderRadius: 8, color: COLORS.text,
                fontSize: 14, fontFamily: "inherit", outline: "none", marginBottom: 10, boxSizing: "border-box",
              }}
              placeholder={currentFtTask.testPlaceholder}
            />
            <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
              <div style={{ color: COLORS.textDim, fontSize: 13 }}>Tahmin:</div>
              {ftTrained === 0 ? (
                <Badge text="Model henÃ¼z eÄŸitilmedi" color={COLORS.textMuted} />
              ) : (
                <>
                  <div style={{ color: COLORS.text, fontSize: 14, fontWeight: 500 }}>
                    {currentFtTask.predict(ftTestInput)}
                  </div>
                  <span style={{ color: COLORS.textMuted, fontSize: 12 }}>(GÃ¼ven: {(ftAccuracy * 100).toFixed(0)}%)</span>
                </>
              )}
            </div>
          </div>
        </Card>
      )}

      {/* RLHF Simulation */}
      {activeStage === "rlhf" && (
        <Card title="ðŸŽ® RLHF SimÃ¼lasyonu: Ä°nsan Geri Bildirimi">
          <InfoBox type="info">
            Model aynÄ± soruya birden fazla yanÄ±t Ã¼retir. Siz insan deÄŸerlendirici olarak yanÄ±tlarÄ± sÄ±ralayÄ±n.
            Bu sÄ±ralama ile Ã¶dÃ¼l modeli eÄŸitilir, sonra PPO algoritmasÄ± modeli gÃ¼nceller.
          </InfoBox>

          {/* Scenario selector */}
          <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
            {rlhfScenarios.map((s, i) => (
              <Button
                key={i}
                active={rlhfScenarioIdx === i}
                onClick={() => {
                  setRlhfScenarioIdx(i);
                  setRlhfRanking([]);
                  setRlhfRewardTrained(false);
                  setRlhfModelScore(null);
                  setRlhfPpoStep(0);
                }}
                color={COLORS.accent}
              >
                Senaryo {i + 1}
              </Button>
            ))}
          </div>

          <div style={{
            background: COLORS.surfaceLight, borderRadius: 10, padding: 16, marginBottom: 16,
          }}>
            <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 4 }}>KullanÄ±cÄ± Sorusu:</div>
            <div style={{ color: COLORS.text, fontSize: 16, fontWeight: 500 }}>"{currentRlhf.question}"</div>
          </div>

          <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8, fontWeight: 500 }}>
            AdÄ±m 1: Model yanÄ±tlarÄ±nÄ± en iyiden en kÃ¶tÃ¼ye sÄ±ralayÄ±n (tÄ±klayarak)
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 16 }}>
            {currentRlhf.responses.map((r) => {
              const rank = rlhfRanking.indexOf(r.id);
              const isRanked = rank !== -1;
              return (
                <div
                  key={r.id}
                  onClick={() => {
                    if (!rlhfRewardTrained) {
                      setRlhfRanking(prev => {
                        if (prev.includes(r.id)) return prev.filter(id => id !== r.id);
                        return [...prev, r.id];
                      });
                    }
                  }}
                  style={{
                    background: isRanked
                      ? rank === 0 ? `${COLORS.accent}11` : rank === 1 ? `${COLORS.accentOrange}11` : `${COLORS.accentRed}11`
                      : COLORS.surfaceLight,
                    border: `1px solid ${isRanked
                      ? rank === 0 ? COLORS.accent + "44" : rank === 1 ? COLORS.accentOrange + "44" : COLORS.accentRed + "44"
                      : COLORS.border}`,
                    borderRadius: 10, padding: 16,
                    cursor: rlhfRewardTrained ? "default" : "pointer",
                    transition: "all 0.2s",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <div style={{
                        width: 28, height: 28, borderRadius: "50%",
                        background: isRanked ? (rank === 0 ? COLORS.accent : rank === 1 ? COLORS.accentOrange : COLORS.accentRed) : COLORS.border,
                        display: "flex", alignItems: "center", justifyContent: "center",
                        fontSize: 13, fontWeight: 700, color: isRanked ? COLORS.bg : COLORS.textMuted,
                      }}>
                        {isRanked ? rank + 1 : r.id}
                      </div>
                      <span style={{ color: COLORS.text, fontSize: 14, fontWeight: 600 }}>YanÄ±t {r.id}</span>
                    </div>
                    {isRanked && (
                      <Badge
                        text={rank === 0 ? "ðŸ¥‡ En Ä°yi" : rank === 1 ? "ðŸ¥ˆ Orta" : "ðŸ¥‰ En KÃ¶tÃ¼"}
                        color={rank === 0 ? COLORS.accent : rank === 1 ? COLORS.accentOrange : COLORS.accentRed}
                      />
                    )}
                  </div>
                  <div style={{
                    color: COLORS.text, fontSize: 13, lineHeight: 1.7, whiteSpace: "pre-wrap",
                    fontFamily: "monospace", background: COLORS.bg, borderRadius: 6, padding: 12,
                  }}>
                    {r.text}
                  </div>
                </div>
              );
            })}
          </div>

          {rlhfRanking.length > 0 && !rlhfRewardTrained && (
            <div style={{ marginBottom: 16 }}>
              <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8 }}>
                SÄ±ralama: {rlhfRanking.map((id, i) => `${i + 1}. YanÄ±t ${id}`).join(" â†’ ")}
                {rlhfRanking.length < 3 && ` (${3 - rlhfRanking.length} daha seÃ§in)`}
              </div>
              {rlhfRanking.length === 3 && (
                <Button onClick={() => {
                  setRlhfRewardTrained(true);
                  const scores = {};
                  rlhfRanking.forEach((id, i) => { scores[id] = i === 0 ? 0.92 : i === 1 ? 0.55 : 0.15; });
                  setRlhfModelScore(scores);
                }} active style={{ background: `${COLORS.accent}22` }}>
                  ðŸ§  AdÄ±m 2'ye GeÃ§: Ã–dÃ¼l Modelini EÄŸit
                </Button>
              )}
            </div>
          )}

          {rlhfRewardTrained && rlhfModelScore && (
            <div style={{
              background: `${COLORS.accent}08`, border: `1px solid ${COLORS.accent}33`,
              borderRadius: 10, padding: 20,
            }}>
              {/* Step 2: Reward Model */}
              <h4 style={{ color: COLORS.accent, margin: "0 0 12px 0", fontSize: 15 }}>
                AdÄ±m 2: Ã–dÃ¼l Modeli (Reward Model)
              </h4>
              <InfoBox type="success">
                Ä°nsan sÄ±ralamanÄ±z bir Ã¶dÃ¼l fonksiyonuna dÃ¶nÃ¼ÅŸtÃ¼rÃ¼ldÃ¼: R(yanÄ±t) â†’ puan.
                Bu fonksiyon artÄ±k herhangi bir yanÄ±tÄ± otomatik puanlayabilir.
              </InfoBox>

              {currentRlhf.responses.map((r) => {
                const score = rlhfModelScore[r.id] || 0;
                return (
                  <div key={r.id} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
                    <div style={{ width: 80, color: COLORS.text, fontSize: 13, fontWeight: 500 }}>YanÄ±t {r.id}</div>
                    <div style={{ flex: 1, height: 24, background: COLORS.surfaceLight, borderRadius: 6, overflow: "hidden" }}>
                      <div style={{
                        width: `${score * 100}%`, height: "100%",
                        background: score > 0.7 ? COLORS.accent : score > 0.4 ? COLORS.accentOrange : COLORS.accentRed,
                        borderRadius: 6, transition: "width 0.8s ease",
                      }} />
                    </div>
                    <div style={{ width: 60, textAlign: "right", color: score > 0.7 ? COLORS.accent : COLORS.accentOrange, fontWeight: 700, fontFamily: "monospace" }}>
                      R={score.toFixed(2)}
                    </div>
                  </div>
                );
              })}

              {/* Step 3: PPO - Interactive */}
              <div style={{ marginTop: 20 }}>
                <h4 style={{ color: COLORS.accentPurple, margin: "0 0 12px 0", fontSize: 15 }}>
                  AdÄ±m 3: PPO (Proximal Policy Optimization) ile Model GÃ¼ncelleme
                </h4>
                <InfoBox>
                  PPO, modelin politikasÄ±nÄ± (Ï€) adÄ±m adÄ±m gÃ¼nceler. Ã–dÃ¼l modelinden gelen sinyali kullanarak modeli
                  yÃ¼ksek puanlÄ± yanÄ±tlar Ã¼retmeye yÃ¶nlendirir, ancak orijinal modelden Ã§ok sapmamasÄ±nÄ± da saÄŸlar (KL penalty).
                </InfoBox>

                {/* PPO Steps Interactive */}
                <div style={{ display: "flex", flexDirection: "column", gap: 0, marginBottom: 16 }}>
                  {[
                    {
                      step: 1,
                      title: "Model YanÄ±t Ãœretir (Sampling)",
                      detail: "Mevcut politika Ï€_Î¸ ile yeni bir yanÄ±t Ã¼retilir. Her token iÃ§in olasÄ±lÄ±k daÄŸÄ±lÄ±mÄ± hesaplanÄ±r ve token seÃ§ilir.",
                      formula: "y ~ Ï€_Î¸(y|x)",
                      color: COLORS.accentBlue,
                    },
                    {
                      step: 2,
                      title: "Ã–dÃ¼l Modeli Puanlar (Reward)",
                      detail: "Ãœretilen yanÄ±t Ã¶dÃ¼l modeline verilir. Ã–dÃ¼l modeli R(x, y) skoru dÃ¶ndÃ¼rÃ¼r. YÃ¼ksek puan = insanlarÄ±n tercih edeceÄŸi yanÄ±t.",
                      formula: "r = R(x, y) - Î² Ã— KL[Ï€_Î¸ || Ï€_ref]",
                      color: COLORS.accentPurple,
                    },
                    {
                      step: 3,
                      title: "Avantaj Hesaplama (Advantage)",
                      detail: "Her token iÃ§in 'bu token ne kadar iyi bir seÃ§imdi?' sorusuna cevap verilir. Ã–dÃ¼l ile baseline (beklenen Ã¶dÃ¼l) arasÄ±ndaki fark hesaplanÄ±r.",
                      formula: "A_t = R_t - V(s_t)  (GAE kullanÄ±lÄ±r)",
                      color: COLORS.accent,
                    },
                    {
                      step: 4,
                      title: "Politika GÃ¼ncelleme (Clipped Objective)",
                      detail: "PPO'nun anahtarÄ±: gÃ¼ncelleme Ã§ok bÃ¼yÃ¼k olmasÄ±n diye 'clip' mekanizmasÄ± uygulanÄ±r. Bu, modelin bir adÄ±mda Ã§ok fazla deÄŸiÅŸmesini engeller â€” kararlÄ± eÄŸitim saÄŸlar.",
                      formula: "L = min(r_t Ã— A_t, clip(r_t, 1-Îµ, 1+Îµ) Ã— A_t)",
                      color: COLORS.accentOrange,
                    },
                    {
                      step: 5,
                      title: "KL Divergence KontrolÃ¼",
                      detail: "GÃ¼ncellenmiÅŸ model (Ï€_Î¸) ile orijinal model (Ï€_ref) arasÄ±ndaki fark Ã¶lÃ§Ã¼lÃ¼r. Ã‡ok sapma varsa Î² penalty artÄ±rÄ±lÄ±r â€” model 'akÄ±llÄ±ca sapma' yapar, 'Ã§Ä±lgÄ±nca' deÄŸil.",
                      formula: "KL[Ï€_Î¸ || Ï€_ref] < Î´  (hedef aralÄ±kta tut)",
                      color: COLORS.accentPink,
                    },
                  ].map((s) => {
                    const isActive = rlhfPpoStep >= s.step;
                    const isCurrent = rlhfPpoStep === s.step - 1;
                    return (
                      <div key={s.step} style={{ display: "flex", gap: 12 }}>
                        {/* Timeline line */}
                        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", width: 32 }}>
                          <div style={{
                            width: 28, height: 28, borderRadius: "50%", flexShrink: 0,
                            background: isActive ? s.color : COLORS.border,
                            display: "flex", alignItems: "center", justifyContent: "center",
                            fontSize: 12, fontWeight: 700, color: isActive ? COLORS.bg : COLORS.textMuted,
                            transition: "all 0.3s",
                          }}>
                            {isActive ? "âœ“" : s.step}
                          </div>
                          {s.step < 5 && <div style={{ width: 2, flex: 1, minHeight: 20, background: isActive ? s.color + "44" : COLORS.border }} />}
                        </div>
                        {/* Content */}
                        <div style={{
                          flex: 1, paddingBottom: 16,
                          opacity: isActive || isCurrent ? 1 : 0.4,
                          transition: "opacity 0.3s",
                        }}>
                          <div style={{ color: isActive ? s.color : COLORS.textDim, fontWeight: 600, fontSize: 14, marginBottom: 4 }}>
                            {s.title}
                          </div>
                          {(isActive || isCurrent) && (
                            <>
                              <div style={{ color: COLORS.text, fontSize: 12, lineHeight: 1.6, marginBottom: 6 }}>
                                {s.detail}
                              </div>
                              <div style={{
                                background: COLORS.bg, borderRadius: 6, padding: "6px 12px",
                                fontFamily: "monospace", fontSize: 12, color: s.color, display: "inline-block",
                              }}>
                                {s.formula}
                              </div>
                            </>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div style={{ display: "flex", gap: 8 }}>
                  <Button
                    onClick={() => setRlhfPpoStep(p => Math.min(5, p + 1))}
                    active
                    disabled={rlhfPpoStep >= 5}
                    style={{ background: `${COLORS.accentPurple}22` }}
                    color={COLORS.accentPurple}
                  >
                    {rlhfPpoStep >= 5 ? "âœ… PPO TamamlandÄ±" : `â–¶ PPO AdÄ±m ${rlhfPpoStep + 1}`}
                  </Button>
                  {rlhfPpoStep > 0 && (
                    <Button onClick={() => setRlhfPpoStep(0)} color={COLORS.accentOrange}>
                      ðŸ”„ PPO SÄ±fÄ±rla
                    </Button>
                  )}
                </div>

                {rlhfPpoStep >= 5 && (
                  <div style={{
                    marginTop: 16, padding: 14, background: COLORS.surfaceLight, borderRadius: 8,
                    fontSize: 13, color: COLORS.text, lineHeight: 1.7, border: `1px solid ${COLORS.accent}33`,
                  }}>
                    <strong style={{ color: COLORS.accent }}>ðŸŽ¯ SonuÃ§:</strong> Bir PPO iterasyonu tamamlandÄ±.
                    Model artÄ±k YanÄ±t {rlhfRanking[0]} tarzÄ±nda â€” detaylÄ±, Ã¶rnekli, aÃ§Ä±klayÄ±cÄ± â€” yanÄ±tlar Ã¼retmeye yÃ¶nlendirildi.
                    KÄ±sa ve yetersiz yanÄ±tlar (YanÄ±t {rlhfRanking[2]}) cezalandÄ±rÄ±ldÄ±.
                    <br /><br />
                    <strong style={{ color: COLORS.accentPurple }}>GerÃ§ek eÄŸitimde:</strong> Bu dÃ¶ngÃ¼ binlerce farklÄ± soru ve yanÄ±t Ã§ifti iÃ§in tekrarlanÄ±r.
                    Her iterasyonda model biraz daha "insan tercihlerine" hizalanÄ±r.
                    KL penalty sayesinde model yaratÄ±cÄ±lÄ±ÄŸÄ±nÄ± kaybetmeden gÃ¼venli ve yararlÄ± Ã§Ä±ktÄ±lar Ã¼retmeyi Ã¶ÄŸrenir.
                  </div>
                )}
              </div>

              <div style={{ display: "flex", gap: 8, marginTop: 16 }}>
                <Button
                  onClick={() => {
                    setRlhfRanking([]);
                    setRlhfRewardTrained(false);
                    setRlhfModelScore(null);
                    setRlhfPpoStep(0);
                  }}
                  color={COLORS.accentOrange}
                >
                  ðŸ”„ Tekrar SÄ±rala
                </Button>
                <Button
                  onClick={() => {
                    setRlhfScenarioIdx(idx => (idx + 1) % rlhfScenarios.length);
                    setRlhfRanking([]);
                    setRlhfRewardTrained(false);
                    setRlhfModelScore(null);
                    setRlhfPpoStep(0);
                  }}
                  active
                  color={COLORS.accent}
                  style={{ background: `${COLORS.accent}22` }}
                >
                  â–¶ Sonraki Senaryo
                </Button>
              </div>
            </div>
          )}
        </Card>
      )}
      <Card title="ðŸ“Š LLM DeÄŸerlendirme Kriterleri">
        <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
          {Object.entries(evalData).map(([key, ev]) => (
            <Button
              key={key}
              active={evalCriteria === key}
              onClick={() => setEvalCriteria(key)}
              color={COLORS.accentOrange}
            >
              {ev.icon} {ev.title}
            </Button>
          ))}
        </div>

        <div>
          {currentEval.models.map((m, i) => (
            <div
              key={i}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                marginBottom: 12,
              }}
            >
              <div
                style={{
                  width: 90,
                  color: COLORS.text,
                  fontSize: 13,
                  fontWeight: 500,
                  flexShrink: 0,
                }}
              >
                {m.name}
              </div>
              <div
                style={{
                  flex: 1,
                  background: COLORS.surfaceLight,
                  borderRadius: 6,
                  height: 28,
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    width: `${m.score * 10}%`,
                    height: "100%",
                    background: `linear-gradient(90deg, ${COLORS.accentOrange}, ${COLORS.accent})`,
                    borderRadius: 6,
                    display: "flex",
                    alignItems: "center",
                    paddingLeft: 8,
                    fontSize: 11,
                    color: COLORS.bg,
                    fontWeight: 600,
                    transition: "width 0.5s ease",
                  }}
                >
                  {m.note}
                </div>
              </div>
              <div
                style={{
                  width: 30,
                  textAlign: "right",
                  color: COLORS.accent,
                  fontWeight: 700,
                  fontSize: 14,
                }}
              >
                {m.score}
              </div>
            </div>
          ))}
        </div>
      </Card>

      {/* API Playground */}
      <Card title="ðŸ§ª LLM API Playground">
        <InfoBox type="warning">
          API key'inizi girerek gerÃ§ek bir LLM ile etkileÅŸim kurabilirsiniz. Key yerel olarak
          kalÄ±r, sunucuya gÃ¶nderilmez.
        </InfoBox>
        <div style={{ marginBottom: 12 }}>
          <input
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder="Anthropic API Key (sk-ant-...)"
            style={{
              width: "100%",
              padding: "10px 14px",
              background: COLORS.surfaceLight,
              border: `1px solid ${COLORS.border}`,
              borderRadius: 8,
              color: COLORS.text,
              fontSize: 14,
              fontFamily: "inherit",
              outline: "none",
              boxSizing: "border-box",
            }}
          />
        </div>
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={4}
          placeholder="Prompt yazÄ±n..."
          style={{
            width: "100%",
            padding: "12px 14px",
            background: COLORS.surfaceLight,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 8,
            color: COLORS.text,
            fontSize: 14,
            fontFamily: "inherit",
            resize: "vertical",
            outline: "none",
            marginBottom: 12,
            boxSizing: "border-box",
          }}
        />
        <Button
          onClick={callAPI}
          active
          disabled={loading || !apiKey || !prompt}
          style={{ marginBottom: 12, background: `${COLORS.accent}22` }}
        >
          {loading ? "â³ YanÄ±t bekleniyor..." : "ðŸš€ GÃ¶nder"}
        </Button>
        {response && (
          <div
            style={{
              background: COLORS.surfaceLight,
              borderRadius: 8,
              padding: 16,
              color: COLORS.text,
              fontSize: 14,
              lineHeight: 1.7,
              whiteSpace: "pre-wrap",
              maxHeight: 300,
              overflow: "auto",
              border: `1px solid ${COLORS.accent}33`,
            }}
          >
            {response}
          </div>
        )}
      </Card>
    </div>
  );
}

// ============================================================
// TAB 5: PROMPT ENGINEERING
// ============================================================
function PromptTab() {
  const [activeFramework, setActiveFramework] = useState("5step");
  const [promptParts, setPromptParts] = useState({
    role: "Sen 10 yÄ±llÄ±k deneyimli bir Senior Data Scientist'sin.",
    context:
      "50.000 mÃ¼ÅŸteri, 12 aylÄ±k veri. Churn oranÄ± %15 (dengesiz). Ã–zellikler: kullanÄ±m, ÅŸikayet, sÃ¶zleÅŸme, yaÅŸ.",
    task: "En uygun 3 ML modelini Ã¶ner. Her biri iÃ§in neden uygun, hiperparametre, dengesiz veri stratejisi.",
    rules: "Python + scikit-learn. Tablo formatÄ±. Jargon kullan ama aÃ§Ä±kla. Ensemble dahil et.",
    example:
      "Model: XGBoost\nNeden: Dengesiz veri + tabular data'da SOTA performans\nHiperparametre: scale_pos_weight=5.6, max_depth=6\nStrateji: SMOTE + class_weight ayarÄ±",
  });

  const [fourDParts, setFourDParts] = useState({
    delegation: "Churn tahmini iÃ§in model Ã¶nerisi istiyorum. AI'a ver: Model karÅŸÄ±laÅŸtÄ±rma tablosu, hiperparametre Ã¶nerisi, EDA kodu. Kendin yap: Veri kalitesi kontrolÃ¼, domain bilgisi, final model kararÄ±, etik deÄŸerlendirme.",
    description: "Sen telekom sektÃ¶rÃ¼nde Senior Data Scientist'sin. 50K mÃ¼ÅŸteri, %15 churn oranÄ±, dengesiz veri. En uygun 3 ML modelini Ã¶ner. Her biri iÃ§in neden uygun, hiperparametreler, dengesiz veri stratejisi. Python + scikit-learn, tablo formatÄ±nda.",
    discernment: "Ã‡Ä±ktÄ±yÄ± eleÅŸtirel oku: scale_pos_weight hesabÄ± matematiksel olarak doÄŸru mu? Hiperparametreler makul aralÄ±kta mÄ±? Ã–nerilen kÃ¼tÃ¼phaneler gerÃ§ekten scikit-learn uyumlu mu? SonuÃ§larÄ± kÃ¼Ã§Ã¼k veri alt kÃ¼mesiyle test et.",
    diligence: "DoÄŸrulama checklist: Hiperparametre deÄŸerleri dokÃ¼mantasyonla uyumlu mu? scale_pos_weight hesabÄ± doÄŸru mu? Ã–nerilen stratejiler kÃ¼Ã§Ã¼k veri ile test edildi mi? Cross-validation ile sonuÃ§lar doÄŸrulandÄ± mÄ±?",
  });

  const [ccscr, setCcscr] = useState({
    context: "Bir startup CEO'suna sunum yapÄ±yorsun",
    constraints: "Maksimum 300 kelime, basit dil",
    structure: "Bullet point listesi",
    control: "Profesyonel ama samimi ton",
    reliability: "RakamlarÄ± kaynaklarla destekle",
  });

  // API integration for prompt testing - multi provider multi model
  const [anthropicKey, setAnthropicKey] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [testResults, setTestResults] = useState({});
  const [testing, setTesting] = useState(false);
  const [activeTestModels, setActiveTestModels] = useState(["sonnet"]);

  // Template presets
  const promptTemplates = [
    {
      name: "ðŸ”¬ Data Science - Churn Analizi",
      parts: {
        role: "Sen 10 yÄ±llÄ±k deneyimli bir Senior Data Scientist'sin. Telekom sektÃ¶rÃ¼nde churn analizi uzmanÄ±sÄ±n.",
        context: "50.000 mÃ¼ÅŸteri, 12 aylÄ±k veri. Churn oranÄ± %15 (dengesiz). Ã–zellikler: kullanÄ±m, ÅŸikayet, sÃ¶zleÅŸme, yaÅŸ.",
        task: "En uygun 3 ML modelini Ã¶ner. Her biri iÃ§in neden uygun, hiperparametre, dengesiz veri stratejisi.",
        rules: "Python + scikit-learn. Tablo formatÄ±. Jargon kullan ama aÃ§Ä±kla. Ensemble dahil et.",
        example: "Model: XGBoost\nNeden: Dengesiz veri + tabular data'da SOTA performans\nHiperparametre: scale_pos_weight=5.6, max_depth=6\nStrateji: SMOTE + class_weight ayarÄ±",
      },
    },
    {
      name: "ðŸ“ Ä°Ã§erik Ãœretimi - Blog YazÄ±sÄ±",
      parts: {
        role: "Sen SEO konusunda uzman bir iÃ§erik yazarÄ±sÄ±n. Teknoloji alanÄ±nda 5+ yÄ±l deneyimin var.",
        context: "Hedef kitle: Yapay zeka ile ilgilenen TÃ¼rk yazÄ±lÄ±mcÄ±lar. Platform: Medium. AmaÃ§: Organik trafik artÄ±rma.",
        task: "Transformer mimarisi hakkÄ±nda 1500 kelimelik bir blog yazÄ±sÄ± yaz. Teknik ama anlaÅŸÄ±lÄ±r olsun.",
        rules: "H2/H3 baÅŸlÄ±klar kullan. Her bÃ¶lÃ¼m 200-300 kelime. Kod Ã¶rnekleri ekle. TÃ¼rkÃ§e terimlerle Ä°ngilizce karÅŸÄ±lÄ±klarÄ±nÄ± birlikte ver.",
        example: "## Attention MekanizmasÄ± Nedir?\nAttention (dikkat) mekanizmasÄ±, bir modelin girdi dizisindeki farklÄ± kÄ±sÄ±mlara...\n```python\nimport torch\nattention = torch.nn.MultiheadAttention(embed_dim=512, num_heads=8)\n```",
      },
    },
    {
      name: "ðŸ’¼ Ä°ÅŸ Analizi - SWOT",
      parts: {
        role: "Sen McKinsey'de 15 yÄ±l Ã§alÄ±ÅŸmÄ±ÅŸ bir strateji danÄ±ÅŸmanÄ±sÄ±n.",
        context: "MÃ¼ÅŸteri: TÃ¼rk e-ticaret startup'Ä±, 2 yÄ±llÄ±k, 50 Ã§alÄ±ÅŸan, yÄ±llÄ±k 10M TL ciro. Rakipler: Trendyol, Hepsiburada.",
        task: "DetaylÄ± bir SWOT analizi yap ve her kategori iÃ§in 3 stratejik aksiyon Ã¶ner.",
        rules: "Tablo formatÄ±nda sun. Her madde 1-2 cÃ¼mle. Rakamlarla destekle. Ã–nceliklendirme yap (P1/P2/P3).",
        example: "| GÃ¼Ã§lÃ¼ YÃ¶nler | AÃ§Ä±klama | Aksiyon |\n|---|---|---|\n| NiÅŸ pazar | Belirli segmentte %30 pazar payÄ± | P1: Bu segmentte derinleÅŸme stratejisi |",
      },
    },
    {
      name: "ðŸŽ“ EÄŸitim - Ders PlanÄ±",
      parts: {
        role: "Sen 20 yÄ±llÄ±k deneyimli bir eÄŸitim tasarÄ±mcÄ±sÄ±sÄ±n. Bloom taksonomisine hakimsin.",
        context: "Hedef: Ãœniversite 3. sÄ±nÄ±f bilgisayar mÃ¼hendisliÄŸi Ã¶ÄŸrencileri. Konu: Makine Ã–ÄŸrenmesi. SÃ¼re: 14 hafta, haftada 3 saat.",
        task: "14 haftalÄ±k detaylÄ± bir ders planÄ± oluÅŸtur. Her hafta iÃ§in Ã¶ÄŸrenme Ã§Ä±ktÄ±larÄ±, konular ve deÄŸerlendirme yÃ¶ntemlerini belirle.",
        rules: "Bloom taksonomisi seviyelerini belirt. UygulamalÄ± Ã¶devler ekle. DeÄŸerlendirme aÄŸÄ±rlÄ±klarÄ±nÄ± ver. KaynaklarÄ± listele.",
        example: "Hafta 1: GiriÅŸ ve Temel Kavramlar\nÃ–ÄŸrenme Ã‡Ä±ktÄ±sÄ±: ML, DL, AI arasÄ±ndaki farklarÄ± aÃ§Ä±klayabilir (Bloom: Anlama)\nKonular: ML tarihÃ§esi, tÃ¼rleri (denetimli/denetimsiz/pekiÅŸtirmeli)\nÃ–dev: 3 farklÄ± ML uygulamasÄ± araÅŸtÄ±rma raporu\nDeÄŸerlendirme: %5",
      },
    },
    {
      name: "ðŸ”§ DevOps - CI/CD Pipeline",
      parts: {
        role: "Sen AWS Certified DevOps Engineer'sÄ±n. Kubernetes ve Terraform uzmanÄ±sÄ±n.",
        context: "Proje: Python/FastAPI microservice. Repo: GitHub. Cloud: AWS EKS. Ortamlar: dev, staging, production.",
        task: "GitHub Actions ile CI/CD pipeline tasarla. Test, build, deploy aÅŸamalarÄ±nÄ± detaylandÄ±r.",
        rules: "YAML formatÄ±nda yaz. Her stage iÃ§in timeout ve retry politikasÄ± belirle. Secrets management ekle. Rollback stratejisi tanÄ±mla.",
        example: "name: CI/CD Pipeline\non:\n  push:\n    branches: [main, develop]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - name: Run tests\n        run: pytest --cov=app tests/",
      },
    },
  ];

  const buildPrompt = () => {
    if (activeFramework === "5step") {
      return `${promptParts.role}\n\nBaÄŸlam: ${promptParts.context}\n\nGÃ¶rev: ${promptParts.task}\n\nKurallar: ${promptParts.rules}\n\nÃ–rnek:\n${promptParts.example}`;
    } else if (activeFramework === "ccscr") {
      return `BaÄŸlam: ${ccscr.context}\nKÄ±sÄ±tlamalar: ${ccscr.constraints}\nYapÄ±: ${ccscr.structure}\nKontrol: ${ccscr.control}\nGÃ¼venilirlik: ${ccscr.reliability}`;
    } else {
      return `Delegation (GÃ¶rev DaÄŸÄ±lÄ±mÄ±):\n${fourDParts.delegation}\n\nDescription (Prompt Kalitesi):\n${fourDParts.description}\n\nDiscernment (DeÄŸerlendirme):\n${fourDParts.discernment}\n\nDiligence (DoÄŸrulama):\n${fourDParts.diligence}`;
    }
  };

  const modelConfigs = {
    sonnet: { name: "Claude Sonnet 4", model: "claude-sonnet-4-20250514", provider: "anthropic", color: COLORS.accent, icon: "âš¡", desc: "HÄ±zlÄ± ve dengeli" },
    haiku: { name: "Claude Haiku 3.5", model: "claude-haiku-4-5-20251001", provider: "anthropic", color: "#06b6d4", icon: "ðŸƒ", desc: "En hÄ±zlÄ±, dÃ¼ÅŸÃ¼k maliyet" },
    opus: { name: "Claude Opus 4", model: "claude-opus-4-20250514", provider: "anthropic", color: COLORS.accentPurple, icon: "ðŸ§ ", desc: "En gÃ¼Ã§lÃ¼" },
    gpt4o: { name: "GPT-4o", model: "gpt-4o", provider: "openai", color: "#10a37f", icon: "ðŸŸ¢", desc: "OpenAI en gÃ¼Ã§lÃ¼" },
    gpt4omini: { name: "GPT-4o Mini", model: "gpt-4o-mini", provider: "openai", color: "#6ee7b7", icon: "ðŸ’š", desc: "OpenAI hÄ±zlÄ± ve ucuz" },
  };

  const testPrompt = async (modelKey) => {
    const cfg = modelConfigs[modelKey];
    const key = cfg.provider === "anthropic" ? anthropicKey : openaiKey;
    if (!key) {
      setTestResults(prev => ({ ...prev, [modelKey]: { text: `âŒ ${cfg.provider === "anthropic" ? "Anthropic" : "OpenAI"} API key girilmedi`, time: null } }));
      return;
    }
    setTesting(true);
    setTestResults(prev => ({ ...prev, [modelKey]: { text: "â³ YanÄ±t bekleniyor...", time: null } }));
    const prompt = buildPrompt();
    const startTime = Date.now();

    try {
      let result = "";
      let tokens = null;

      if (cfg.provider === "anthropic") {
        const res = await fetch("https://api.anthropic.com/v1/messages", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "anthropic-dangerous-direct-browser-access": "true",
          },
          body: JSON.stringify({ model: cfg.model, max_tokens: 1024, messages: [{ role: "user", content: prompt }] }),
        });
        const data = await res.json();
        result = data.content ? data.content.map(c => c.text || "").join("\n") : `Hata: ${data.error?.message || "Bilinmeyen hata"}`;
        tokens = data.usage?.output_tokens || null;
      } else if (cfg.provider === "openai") {
        const res = await fetch("https://api.openai.com/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Authorization": `Bearer ${key}` },
          body: JSON.stringify({ model: cfg.model, max_tokens: 1024, messages: [{ role: "user", content: prompt }] }),
        });
        const data = await res.json();
        result = data.choices?.[0]?.message?.content || `Hata: ${data.error?.message || "Bilinmeyen hata"}`;
        tokens = data.usage?.completion_tokens || null;
      }

      const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
      setTestResults(prev => ({ ...prev, [modelKey]: { text: result, time: elapsed, tokens } }));
    } catch (err) {
      setTestResults(prev => ({ ...prev, [modelKey]: { text: `Hata: ${err.message}`, time: null } }));
    }
    setTesting(false);
  };

  const testSelectedModels = async () => {
    for (const m of activeTestModels) {
      await testPrompt(m);
    }
  };

  return (
    <div>
      <h2
        style={{
          color: COLORS.white,
          fontSize: 28,
          marginBottom: 8,
          fontWeight: 700,
        }}
      >
        Prompt Engineering
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        FarklÄ± prompt framework'leri ile etkili promptlar oluÅŸturun ve test edin.
      </p>

      {/* Framework selector */}
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        <Button
          active={activeFramework === "5step"}
          onClick={() => setActiveFramework("5step")}
          color={COLORS.accent}
          style={{ flex: 1 }}
        >
          5 AdÄ±m Prompt Mimarisi
        </Button>
        <Button
          active={activeFramework === "ccscr"}
          onClick={() => setActiveFramework("ccscr")}
          color={COLORS.accentPurple}
          style={{ flex: 1 }}
        >
          CCSCR Framework
        </Button>
        <Button
          active={activeFramework === "4d"}
          onClick={() => setActiveFramework("4d")}
          color={COLORS.accentOrange}
          style={{ flex: 1 }}
        >
          4D Framework
        </Button>
      </div>

      {/* 5 Step Framework */}
      {activeFramework === "5step" && (
        <Card title="ðŸ“ 5 AdÄ±m Prompt Mimarisi">
          {/* Template selector */}
          <div style={{ marginBottom: 20 }}>
            <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8, fontWeight: 500 }}>
              ðŸ“‹ HazÄ±r Åžablonlar:
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {promptTemplates.map((t, i) => (
                <Button
                  key={i}
                  onClick={() => setPromptParts(t.parts)}
                  color={COLORS.accentBlue}
                  style={{ fontSize: 12 }}
                >
                  {t.name}
                </Button>
              ))}
            </div>
          </div>

          {[
            {
              key: "role",
              label: "1. Rol Ver",
              color: COLORS.accentBlue,
              placeholder: "Ã–rn: Sen deneyimli bir veri bilimcisin...",
            },
            {
              key: "context",
              label: "2. BaÄŸlam Ver",
              color: COLORS.accentPurple,
              placeholder: "Veri seti, problem, durum...",
            },
            {
              key: "task",
              label: "3. GÃ¶revi TanÄ±mla",
              color: COLORS.accent,
              placeholder: "Ne yapmasÄ±nÄ± istiyorsun?",
            },
            {
              key: "rules",
              label: "4. Kurallar Koy",
              color: COLORS.accentOrange,
              placeholder: "Format, dil, kÄ±sÄ±tlamalar...",
            },
            {
              key: "example",
              label: "5. Ã–rnek Ver (Few-shot)",
              color: COLORS.accentPink,
              placeholder: "Beklenen Ã§Ä±ktÄ± Ã¶rneÄŸi...",
            },
          ].map((item) => (
            <div key={item.key} style={{ marginBottom: 16 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  marginBottom: 6,
                }}
              >
                <div
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: "50%",
                    background: item.color,
                  }}
                />
                <label style={{ color: item.color, fontWeight: 600, fontSize: 14 }}>
                  {item.label}
                </label>
              </div>
              <textarea
                value={promptParts[item.key]}
                onChange={(e) =>
                  setPromptParts({ ...promptParts, [item.key]: e.target.value })
                }
                rows={item.key === "example" ? 4 : 2}
                placeholder={item.placeholder}
                style={{
                  width: "100%",
                  padding: "10px 14px",
                  background: COLORS.surfaceLight,
                  border: `1px solid ${item.color}33`,
                  borderRadius: 8,
                  color: COLORS.text,
                  fontSize: 13,
                  fontFamily: "inherit",
                  resize: "vertical",
                  outline: "none",
                  boxSizing: "border-box",
                }}
              />
            </div>
          ))}
        </Card>
      )}

      {/* CCSCR Framework */}
      {activeFramework === "ccscr" && (
        <Card title="ðŸŽ¯ CCSCR Prompt Framework">
          {[
            {
              key: "context",
              label: "Context",
              sub: "Senaryo + AmaÃ§ + Roller",
              color: "#7c3aed",
            },
            {
              key: "constraints",
              label: "Constraints",
              sub: "Uzunluk, format, stil",
              color: "#059669",
            },
            {
              key: "structure",
              label: "Structure",
              sub: "JSON? Bullet? SayÄ±lÄ± liste?",
              color: "#dc2626",
            },
            {
              key: "control",
              label: "Control",
              sub: "Tone + Style",
              color: "#0369a1",
            },
            {
              key: "reliability",
              label: "Reliability",
              sub: "Kaynak + GÃ¼ven seviyesi",
              color: "#ca8a04",
            },
          ].map((item) => (
            <div key={item.key} style={{ marginBottom: 16 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  marginBottom: 6,
                }}
              >
                <div
                  style={{
                    background: item.color,
                    color: "white",
                    padding: "3px 10px",
                    borderRadius: 4,
                    fontSize: 12,
                    fontWeight: 700,
                  }}
                >
                  {item.label}
                </div>
                <span style={{ color: COLORS.textMuted, fontSize: 12 }}>{item.sub}</span>
              </div>
              <textarea
                value={ccscr[item.key]}
                onChange={(e) => setCcscr({ ...ccscr, [item.key]: e.target.value })}
                rows={2}
                style={{
                  width: "100%",
                  padding: "10px 14px",
                  background: COLORS.surfaceLight,
                  border: `1px solid ${item.color}33`,
                  borderRadius: 8,
                  color: COLORS.text,
                  fontSize: 13,
                  fontFamily: "inherit",
                  resize: "vertical",
                  outline: "none",
                  boxSizing: "border-box",
                }}
              />
            </div>
          ))}
        </Card>
      )}

      {/* 4D Framework */}
      {activeFramework === "4d" && (
        <Card title="ðŸ”· 4D Framework">
          <InfoBox type="info">
            4D Framework, AI ile Ã§alÄ±ÅŸÄ±rken sorumlu ve etkili kullanÄ±m iÃ§in 4 adÄ±mlÄ± bir yaklaÅŸÄ±mdÄ±r.
          </InfoBox>
          {[
            { key: "delegation", label: "D1 â€” Delegation (GÃ¶rev DaÄŸÄ±lÄ±mÄ±)", sub: "Hangi gÃ¶rev AI'a uygun? Hangisini kendin yapmalÄ±sÄ±n?", color: "#ef4444",
              tips: ["AI'a ver: Tekrarlayan, ÅŸablon tabanlÄ± iÅŸler", "Kendin yap: Karar verme, etik deÄŸerlendirme, domain bilgisi"] },
            { key: "description", label: "D2 â€” Description (Prompt Kalitesi)", sub: "Net, detaylÄ± talimat yaz â€” iyi prompt = iyi Ã§Ä±ktÄ±", color: "#3b82f6",
              tips: ["Rol, baÄŸlam, gÃ¶rev, kural, Ã¶rnek ver", "KÃ¶tÃ¼ prompt: 'Model Ã¶ner' â†’ Ä°yi prompt: DetaylÄ± baÄŸlam + format"] },
            { key: "discernment", label: "D3 â€” Discernment (DeÄŸerlendirme)", sub: "Ã‡Ä±ktÄ±yÄ± eleÅŸtirel oku â€” kÃ¶rÃ¼ kÃ¶rÃ¼ne gÃ¼venme", color: "#22c55e",
              tips: ["Matematiksel hesaplarÄ± doÄŸrula", "Hiperparametrelerin makul olup olmadÄ±ÄŸÄ±nÄ± kontrol et"] },
            { key: "diligence", label: "D4 â€” Diligence (Sorumlu KullanÄ±m)", sub: "DoÄŸrula, hallÃ¼sinasyon kontrolÃ¼ yap", color: "#f59e0b",
              tips: ["DoÄŸrulama checklist oluÅŸtur", "KÃ¼Ã§Ã¼k veri ile test et, cross-validation uygula"] },
          ].map((item) => (
            <div key={item.key} style={{ marginBottom: 20 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6 }}>
                <div style={{
                  background: item.color, color: "white", padding: "4px 10px",
                  borderRadius: 6, fontSize: 12, fontWeight: 700, whiteSpace: "nowrap",
                }}>
                  {item.label.split("â€”")[0].trim()}
                </div>
                <div>
                  <div style={{ color: item.color, fontWeight: 600, fontSize: 14 }}>
                    {item.label.split("â€”")[1]?.trim()}
                  </div>
                  <div style={{ color: COLORS.textMuted, fontSize: 11 }}>{item.sub}</div>
                </div>
              </div>
              <div style={{ display: "flex", gap: 6, marginBottom: 8, flexWrap: "wrap" }}>
                {item.tips.map((tip, ti) => (
                  <div key={ti} style={{
                    background: `${item.color}11`, border: `1px solid ${item.color}22`,
                    borderRadius: 6, padding: "4px 10px", fontSize: 11, color: COLORS.text,
                  }}>
                    {tip}
                  </div>
                ))}
              </div>
              <textarea
                value={fourDParts[item.key]}
                onChange={(e) =>
                  setFourDParts({ ...fourDParts, [item.key]: e.target.value })
                }
                rows={3}
                style={{
                  width: "100%", padding: "10px 14px", background: COLORS.surfaceLight,
                  border: `1px solid ${item.color}33`, borderRadius: 8, color: COLORS.text,
                  fontSize: 13, fontFamily: "inherit", resize: "vertical", outline: "none",
                  boxSizing: "border-box",
                }}
              />
            </div>
          ))}
        </Card>
      )}

      {/* Generated prompt preview */}
      <Card title="ðŸ“‹ OluÅŸturulan Prompt">
        <div
          style={{
            background: COLORS.surfaceLight,
            borderRadius: 8,
            padding: 16,
            color: COLORS.text,
            fontSize: 13,
            lineHeight: 1.7,
            whiteSpace: "pre-wrap",
            fontFamily: "monospace",
            maxHeight: 200,
            overflow: "auto",
            border: `1px solid ${COLORS.border}`,
          }}
        >
          {buildPrompt()}
        </div>
      </Card>

      {/* Test with multiple models */}
      <Card title="ðŸ§ª Prompt'u Test Et â€” Model KarÅŸÄ±laÅŸtÄ±rma">
        <InfoBox type="info">
          AynÄ± prompt'u farklÄ± modellerle test edin. Her provider iÃ§in ayrÄ± API key girin.
        </InfoBox>

        {/* API Keys */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 20 }}>
          <div style={{
            background: COLORS.surfaceLight, borderRadius: 10, padding: 14,
            border: `1px solid ${anthropicKey ? COLORS.accent + "44" : COLORS.border}`,
          }}>
            <div style={{ color: COLORS.accent, fontSize: 13, fontWeight: 600, marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
              ðŸŸ  Anthropic API Key
            </div>
            <input
              type="password"
              value={anthropicKey}
              onChange={(e) => setAnthropicKey(e.target.value)}
              placeholder="sk-ant-..."
              style={{
                width: "100%", padding: "8px 12px", background: COLORS.bg,
                border: `1px solid ${COLORS.border}`, borderRadius: 6,
                color: COLORS.text, fontSize: 13, fontFamily: "inherit", outline: "none", boxSizing: "border-box",
              }}
            />
            {anthropicKey && <div style={{ color: COLORS.accent, fontSize: 10, marginTop: 4 }}>âœ“ Key girildi</div>}
          </div>
          <div style={{
            background: COLORS.surfaceLight, borderRadius: 10, padding: 14,
            border: `1px solid ${openaiKey ? "#10a37f44" : COLORS.border}`,
          }}>
            <div style={{ color: "#10a37f", fontSize: 13, fontWeight: 600, marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
              ðŸŸ¢ OpenAI API Key
            </div>
            <input
              type="password"
              value={openaiKey}
              onChange={(e) => setOpenaiKey(e.target.value)}
              placeholder="sk-..."
              style={{
                width: "100%", padding: "8px 12px", background: COLORS.bg,
                border: `1px solid ${COLORS.border}`, borderRadius: 6,
                color: COLORS.text, fontSize: 13, fontFamily: "inherit", outline: "none", boxSizing: "border-box",
              }}
            />
            {openaiKey && <div style={{ color: "#10a37f", fontSize: 10, marginTop: 4 }}>âœ“ Key girildi</div>}
          </div>
        </div>

        {/* Model selector - grouped by provider */}
        <div style={{ marginBottom: 16 }}>
          <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8 }}>Test edilecek modelleri seÃ§in:</div>

          {/* Anthropic models */}
          <div style={{ marginBottom: 8 }}>
            <div style={{ color: COLORS.textMuted, fontSize: 11, marginBottom: 6 }}>Anthropic Claude</div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {Object.entries(modelConfigs).filter(([_, c]) => c.provider === "anthropic").map(([key, cfg]) => {
                const isSelected = activeTestModels.includes(key);
                return (
                  <div
                    key={key}
                    onClick={() => setActiveTestModels(prev => prev.includes(key) ? prev.filter(k => k !== key) : [...prev, key])}
                    style={{
                      padding: "8px 14px", borderRadius: 8, cursor: "pointer",
                      background: isSelected ? `${cfg.color}22` : COLORS.surfaceLight,
                      border: `2px solid ${isSelected ? cfg.color : COLORS.border}`,
                      transition: "all 0.2s", minWidth: 130, opacity: anthropicKey ? 1 : 0.5,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <span style={{ fontSize: 14 }}>{cfg.icon}</span>
                      <span style={{ color: isSelected ? cfg.color : COLORS.textDim, fontWeight: 600, fontSize: 12 }}>{cfg.name}</span>
                    </div>
                    <div style={{ color: COLORS.textMuted, fontSize: 10 }}>{cfg.desc}</div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* OpenAI models */}
          <div>
            <div style={{ color: COLORS.textMuted, fontSize: 11, marginBottom: 6 }}>OpenAI GPT</div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {Object.entries(modelConfigs).filter(([_, c]) => c.provider === "openai").map(([key, cfg]) => {
                const isSelected = activeTestModels.includes(key);
                return (
                  <div
                    key={key}
                    onClick={() => setActiveTestModels(prev => prev.includes(key) ? prev.filter(k => k !== key) : [...prev, key])}
                    style={{
                      padding: "8px 14px", borderRadius: 8, cursor: "pointer",
                      background: isSelected ? `${cfg.color}22` : COLORS.surfaceLight,
                      border: `2px solid ${isSelected ? cfg.color : COLORS.border}`,
                      transition: "all 0.2s", minWidth: 130, opacity: openaiKey ? 1 : 0.5,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <span style={{ fontSize: 14 }}>{cfg.icon}</span>
                      <span style={{ color: isSelected ? cfg.color : COLORS.textDim, fontWeight: 600, fontSize: 12 }}>{cfg.name}</span>
                    </div>
                    <div style={{ color: COLORS.textMuted, fontSize: 10 }}>{cfg.desc}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
          <Button
            onClick={testSelectedModels}
            active
            disabled={testing || activeTestModels.length === 0 || (!anthropicKey && !openaiKey)}
            style={{ background: `${COLORS.accent}22` }}
          >
            {testing ? "â³ Test ediliyor..." : `ðŸš€ ${activeTestModels.length} Model ile Test Et`}
          </Button>
          <Button onClick={() => setTestResults({})} color={COLORS.accentOrange}>
            ðŸ—‘ï¸ Temizle
          </Button>
        </div>

        {/* Results comparison */}
        {Object.keys(testResults).length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {Object.entries(testResults).map(([modelKey, result]) => {
              const cfg = modelConfigs[modelKey];
              return (
                <div
                  key={modelKey}
                  style={{
                    background: COLORS.surfaceLight,
                    borderRadius: 10,
                    border: `1px solid ${cfg.color}33`,
                    overflow: "hidden",
                  }}
                >
                  <div style={{
                    padding: "8px 14px",
                    background: `${cfg.color}15`,
                    borderBottom: `1px solid ${cfg.color}22`,
                    display: "flex", alignItems: "center", justifyContent: "space-between",
                  }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{ fontSize: 14 }}>{cfg.icon}</span>
                      <span style={{ color: cfg.color, fontWeight: 600, fontSize: 13 }}>{cfg.name}</span>
                    </div>
                    <div style={{ display: "flex", gap: 12 }}>
                      {result.time && (
                        <span style={{ color: COLORS.textMuted, fontSize: 11 }}>â± {result.time}s</span>
                      )}
                      {result.tokens && (
                        <span style={{ color: COLORS.textMuted, fontSize: 11 }}>ðŸ“ {result.tokens} token</span>
                      )}
                    </div>
                  </div>
                  <div style={{
                    padding: 14, color: COLORS.text, fontSize: 13,
                    lineHeight: 1.7, whiteSpace: "pre-wrap", maxHeight: 300, overflow: "auto",
                  }}>
                    {result.text}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Card>

      {/* Iteration Mindset */}
      <Card title="ðŸ”„ Ä°terasyon Mindset">
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {[
            { label: "Prompt Ver", sub: "Output al", color: COLORS.accentBlue },
            { label: "Analiz Et", sub: "Error analysis", color: COLORS.accent },
            { label: "GÃ¼ncelle", sub: "Ä°yileÅŸtir, detaylandÄ±r", color: COLORS.accentOrange },
            { label: "Tekrar Ã‡alÄ±ÅŸtÄ±r", sub: "Sonucu karÅŸÄ±laÅŸtÄ±r", color: COLORS.accentPurple },
          ].map((item, i) => (
            <div
              key={i}
              style={{
                flex: 1,
                minWidth: 140,
                background: `${item.color}22`,
                border: `1px solid ${item.color}44`,
                borderRadius: 10,
                padding: 16,
                textAlign: "center",
              }}
            >
              <div
                style={{
                  color: item.color,
                  fontWeight: 700,
                  fontSize: 14,
                  marginBottom: 4,
                }}
              >
                {i + 1}. {item.label}
              </div>
              <div style={{ color: COLORS.textDim, fontSize: 12 }}>{item.sub}</div>
              {i < 3 && (
                <div
                  style={{
                    color: COLORS.textMuted,
                    fontSize: 18,
                    marginTop: 4,
                  }}
                >
                  â†“
                </div>
              )}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

// ============================================================
// MAIN APP
// ============================================================
const tabs = [
  { key: "deep", label: "Derin Ã–ÄŸrenme", icon: "ðŸ§ ", component: DeepLearningTab },
  { key: "transformer", label: "Transformer", icon: "âš¡", component: TransformerTab },
  { key: "tokenization", label: "Tokenization", icon: "âœ‚ï¸", component: TokenizationTab },
  { key: "llm", label: "LLM", icon: "ðŸ¤–", component: LLMTab },
  { key: "prompt", label: "Prompt", icon: "ðŸ“", component: PromptTab },
  { key: "face", label: "YÃ¼z Analizi", icon: "ðŸ“¸", component: FaceAnalysisTab },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("deep");
  const ActiveComponent = tabs.find((t) => t.key === activeTab)?.component || DeepLearningTab;

  return (
    <div
      style={{
        minHeight: "100vh",
        background: COLORS.bg,
        fontFamily:
          "'DM Sans', 'Satoshi', -apple-system, BlinkMacSystemFont, sans-serif",
        color: COLORS.text,
      }}
    >
      <link
        href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap"
        rel="stylesheet"
      />

      {/* Header */}
      <header
        style={{
          background: `linear-gradient(135deg, ${COLORS.surface} 0%, ${COLORS.bg} 100%)`,
          borderBottom: `1px solid ${COLORS.border}`,
          padding: "16px 32px",
          position: "sticky",
          top: 0,
          zIndex: 100,
          backdropFilter: "blur(12px)",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            maxWidth: 1200,
            margin: "0 auto",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div
              style={{
                width: 36,
                height: 36,
                borderRadius: 10,
                background: `linear-gradient(135deg, ${COLORS.accent}, ${COLORS.accentBlue})`,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: 18,
              }}
            >
              ðŸ§¬
            </div>
            <div>
              <h1
                style={{
                  margin: 0,
                  fontSize: 18,
                  fontWeight: 700,
                  color: COLORS.white,
                  letterSpacing: "-0.02em",
                }}
              >
                Generative AI Workshop
              </h1>
              <p style={{ margin: 0, fontSize: 11, color: COLORS.textMuted }}>
                Ä°nteraktif Ã–ÄŸrenme Platformu
              </p>
            </div>
          </div>

          {/* Tab navigation */}
          <nav style={{ display: "flex", gap: 4 }}>
            {tabs.map((tab) => (
              <button
                key={tab.key}
                onClick={() => setActiveTab(tab.key)}
                style={{
                  padding: "8px 16px",
                  borderRadius: 8,
                  border: "none",
                  background:
                    activeTab === tab.key ? `${COLORS.accent}22` : "transparent",
                  color: activeTab === tab.key ? COLORS.accent : COLORS.textMuted,
                  cursor: "pointer",
                  fontSize: 13,
                  fontWeight: activeTab === tab.key ? 600 : 400,
                  transition: "all 0.2s",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  fontFamily: "inherit",
                  borderBottom:
                    activeTab === tab.key
                      ? `2px solid ${COLORS.accent}`
                      : "2px solid transparent",
                }}
              >
                <span style={{ fontSize: 15 }}>{tab.icon}</span>
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Main content */}
      <main
        style={{
          maxWidth: 1200,
          margin: "0 auto",
          padding: "24px 32px 64px",
        }}
      >
        <ActiveComponent />
      </main>
    </div>
  );
}


