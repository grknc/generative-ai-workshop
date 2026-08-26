import { useState, useEffect, useRef, useCallback } from "react";
import FaceAnalysisTab from "./face-analysis-tab";
import { COLORS, applyColorTheme } from "./colors";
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

  // Forward pass: z = w0*x0 + w1*x1 + bias → activation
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

  // Aktivasyon fonksiyonu veya hedef sınıf değişince farklı bir eğitim hedefi
  // başlar — loss grafiğinin yanıltıcı bir sıçrama göstermemesi için epoch/loss
  // geçmişi bu değişikliği tetikleyen olayda sıfırlanır (bkz. Aktivasyon
  // Fonksiyonu ve Hedef Sınıf butonlarındaki onClick).
  const resetTraining = () => {
    setEpoch(0);
    setLossHistory([]);
  };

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
        Derin Öğrenme Mimarisi
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        İleri yayılım (forward propagation) ve geri yayılım (backpropagation) süreçlerini
        interaktif olarak keşfedin.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Neural Network Visualization */}
        <Card title="🧠 Sinir Ağı Yapısı">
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
                  Sınıf {i + 1}
                </text>
              </g>
            ))}
            {/* Labels */}
            <text x={80} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Girdi Katmanı
            </text>
            <text x={250} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Gizli Katman
            </text>
            <text x={420} y={290} textAnchor="middle" fill={COLORS.textDim} fontSize={11}>
              Çıktı Katmanı
            </text>
          </svg>
        </Card>

        {/* Controls */}
        <div>
          <Card title="⚙️ Parametreler">
            <Slider
              label="Girdi 1 (x₁)"
              value={inputs[0]}
              onChange={(v) => setInputs([v, inputs[1]])}
              min={-2}
              max={2}
              step={0.1}
            />
            <Slider
              label="Girdi 2 (x₂)"
              value={inputs[1]}
              onChange={(v) => setInputs([inputs[0], v])}
              min={-2}
              max={2}
              step={0.1}
            />
            <Slider
              label="Öğrenme Oranı (α)"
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
                  onClick={() => {
                    if (activationFn !== "relu") {
                      setActivationFn("relu");
                      resetTraining();
                    }
                  }}
                >
                  ReLU
                </Button>
                <Button
                  active={activationFn === "sigmoid"}
                  onClick={() => {
                    if (activationFn !== "sigmoid") {
                      setActivationFn("sigmoid");
                      resetTraining();
                    }
                  }}
                >
                  Sigmoid
                </Button>
              </div>
            </div>

            <div style={{ marginBottom: 12 }}>
              <span style={{ color: COLORS.textDim, fontSize: 13 }}>Hedef Sınıf:</span>
              <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                {[0, 1, 2].map((i) => (
                  <Button
                    key={i}
                    active={target[i] === 1}
                    onClick={() => {
                      if (target[i] !== 1) {
                        setTarget([0, 0, 0].map((_, j) => (j === i ? 1 : 0)));
                        resetTraining();
                      }
                    }}
                    color={COLORS.accentOrange}
                  >
                    Sınıf {i + 1}
                  </Button>
                ))}
              </div>
            </div>
          </Card>

          <Card title="🚀 Eğitim">
            <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
              <Button
                onClick={trainStep}
                active
                style={{ background: `${COLORS.accent}22` }}
              >
                ▶ Bir Adım
              </Button>
              <Button
                onClick={() => setAutoTrain(!autoTrain)}
                active={autoTrain}
                color={autoTrain ? COLORS.accentRed : COLORS.accent}
              >
                {autoTrain ? "⏸ Durdur" : "⏩ Otomatik Eğit"}
              </Button>
              <Button onClick={resetModel} color={COLORS.accentOrange}>
                🔄 Sıfırla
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
                  Loss Grafiği
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Forward & Backprop explanation */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        <Card title="➡️ İleri Yayılım (Forward Propagation)">
          <InfoBox type="info">
            <strong>Formül:</strong> z = w₁×x₁ + w₂×x₂ + b → a =
            {activationFn === "relu" ? " ReLU(z)" : " σ(z)"}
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
                  z = ({inputs[0].toFixed(2)} × {w[0].toFixed(3)}) + ({inputs[1].toFixed(2)} × {w[1].toFixed(3)}) + ({biases[i].toFixed(3)})
                </div>
                <div style={{ color: COLORS.text }}>
                  z = {(inputs[0] * w[0]).toFixed(4)} + {(inputs[1] * w[1]).toFixed(4)} + {biases[i].toFixed(4)} = <strong style={{ color: COLORS.accentBlue }}>{z.toFixed(4)}</strong>
                </div>
                <div style={{ color: z < 0 && activationFn === "relu" ? COLORS.accentRed : COLORS.accent }}>
                  {activationFn === "relu" ? "ReLU" : "σ"}({z.toFixed(4)}) = <strong>{a.toFixed(4)}</strong>
                  {activationFn === "relu" && z < 0 && " (negatif → 0)"}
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
              [{hidden.map(h => h.toFixed(3)).join(", ")}] → [{output.map(o => (o * 100).toFixed(1) + "%").join(", ")}]
            </div>
          </div>
        </Card>
        <Card title="⬅️ Geri Yayılım (Backpropagation)">
          <InfoBox type="warning">
            <strong>Formül:</strong> w_new = w_old - α × ∂L/∂w
          </InfoBox>
          <div style={{ fontSize: 13, color: COLORS.text, lineHeight: 1.8 }}>
            <div>
              <Badge text="Adım 1" color={COLORS.accentRed} /> Hata hesaplanır (Cross-Entropy
              Loss)
            </div>
            <div>
              <Badge text="Adım 2" color={COLORS.accentOrange} /> Gradyan hesaplanır (∂L/∂w)
            </div>
            <div>
              <Badge text="Adım 3" color={COLORS.accentPurple} /> Ağırlıklar güncellenir
            </div>
            <div>
              <Badge text="Adım 4" color={COLORS.accent} /> Döngü tekrarlanır (binlerce epoch)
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
                Sınıf {i + 1}: {o.toFixed(4)} - {target[i]} = <span style={{ color: Math.abs(o - target[i]) > 0.1 ? COLORS.accentRed : COLORS.accent }}>{(o - target[i]).toFixed(4)}</span>
              </div>
            ))}
            <div style={{ color: COLORS.accentOrange, marginTop: 4 }}>
              Loss = {loss.toFixed(6)}
            </div>
          </div>
        </Card>
      </div>

      {/* Weight matrix */}
      <Card title="📊 Ağırlık Matrisi (W)">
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
                {["x₁", "x₂"].map((h) => (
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

      <QuizSection questions={QUIZ_DATA.deep} />
    </div>
  );
}

// ============================================================
// TAB 2: TRANSFORMER
// ============================================================
const TRANSFORMER_CONCEPTS = {
  tokenization:
    "Token, modele verilmeden önce metnin bölündüğü en küçük birimdir (kelime, kelime parçası veya karakter olabilir). Model kelimeleri değil, bu token dizisini işler.",
  embedding:
    "Her token, anlamsal ilişkilerin öğrenilebilmesi için sabit boyutlu bir sayı vektörüne dönüştürülür. Anlamca yakın kelimelerin vektörleri de birbirine yakın olur.",
  positional:
    "Self-attention token sırasını doğrudan bilmez, tüm token'lara aynı anda bakar. Bu yüzden her token vektörüne konumunu belirten bir sinyal eklenir.",
  attention:
    "Her token, cümledeki diğer token'lara ne kadar \"dikkat\" etmesi gerektiğini öğrenir; bu sayede uzak kelimeler arasındaki ilişkiler de (örn. bir zamirin hangi isme atıfta bulunduğu) yakalanabilir. Tek bir attention hesaplaması genelde tek tür ilişkiyi öğrenir (örn. sadece özne-yüklem) — bu yüzden işlem paralel \"head\"lerde tekrarlanır: her head'in kendi Q/K/V ağırlıkları vardır ve zamanla farklı bir ilişki türüne (sözdizimsel, anlamsal, konumsal vb.) uzmanlaşır, sonunda tüm head'lerin çıktıları birleştirilir. Not: Bu demoda her head'in skorları gösterim amaçlı rastgele üretilir; gerçek bir modelde bu ağırlıklar eğitimle öğrenilir.",
  qkv:
    "Her token'dan üç vektör türetilir: Query (ne arıyorum?), Key (ben neyim?), Value (bilgim ne?). Attention skoru Query-Key benzerliğinden hesaplanır, sonuç Value'ları ağırlıklandırmak için kullanılır.",
  ffn:
    "Attention çıktısındaki her token vektörü, aynı küçük sinir ağından bağımsız olarak geçirilir (genelde 4× geniş gizli katman). Bu katman, attention'ın bulduğu ilişkileri daha karmaşık özelliklere dönüştürür.",
  output:
    "Son vektör, kelime dağarcığındaki her token için bir skora dönüştürülür (softmax). En olası token bir sonraki token olarak üretilir.",
};

function ConceptToggle({ termKey, expandedTerms, onToggle, color }) {
  const isOpen = expandedTerms.has(termKey);
  return (
    <button
      onClick={() => onToggle(termKey)}
      title={isOpen ? "Açıklamayı gizle" : "Kavramı açıkla"}
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        width: 18,
        height: 18,
        borderRadius: "50%",
        border: `1px solid ${isOpen ? color : COLORS.textMuted}`,
        background: isOpen ? `${color}22` : "transparent",
        color: isOpen ? color : COLORS.textMuted,
        fontSize: 11,
        fontWeight: 700,
        cursor: "pointer",
        marginLeft: 6,
        lineHeight: 1,
        padding: 0,
        fontFamily: "inherit",
        verticalAlign: "middle",
      }}
    >
      ⓘ
    </button>
  );
}

function TransformerTab() {
  const [inputText, setInputText] = useState("Kediler çok sevimli hayvanlar olduğu için onları herkes sever");
  const [tokens, setTokens] = useState([]);
  const [attentionWeights, setAttentionWeights] = useState([]);
  const [selectedHead, setSelectedHead] = useState(0);
  const [showStage, setShowStage] = useState("all");
  const [expandedTerms, setExpandedTerms] = useState(new Set());
  const toggleTerm = (key) =>
    setExpandedTerms((prev) => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });
  const [embedDim, setEmbedDim] = useState(4);
  const [rawScores, setRawScores] = useState([]);
  const [selectedAttnRow, setSelectedAttnRow] = useState(null);
  const [selectedEmbedToken, setSelectedEmbedToken] = useState(null);

  // Generate stable raw scores only when text changes
  useEffect(() => {
    const words = inputText.split(/\s+/).filter(Boolean);
    setTokens(words);
    setSelectedAttnRow(null);
    setSelectedEmbedToken(null);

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
      desc: "Metin token'lara ayrılır",
    },
    {
      key: "embedding",
      label: "Embedding",
      color: COLORS.accentPurple,
      desc: "Token'lar vektörlere dönüştürülür",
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
      desc: "Q, K, V matrisleri hesaplanır",
    },
    {
      key: "ffn",
      label: "Feed Forward",
      color: COLORS.accentPink,
      desc: "Derinlemesine işleme",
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
        "Attention is All You Need" - Transformer mimarisinin temel bileşenlerini keşfedin.
      </p>

      <Card title="📝 Girdi Metni">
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
          placeholder="Bir cümle yazın..."
        />
      </Card>

      {/* Pipeline stages */}
      <Card title="🔄 Transformer Pipeline">
        <div
          style={{
            display: "flex",
            gap: 4,
            marginBottom: 20,
            flexWrap: "wrap",
          }}
        >
          <Button active={showStage === "all"} onClick={() => setShowStage("all")}>
            Tümü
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
              <ConceptToggle
                termKey="tokenization"
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={COLORS.accentBlue}
              />
            </h4>
            {expandedTerms.has("tokenization") && (
              <InfoBox>{TRANSFORMER_CONCEPTS.tokenization}</InfoBox>
            )}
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
              <ConceptToggle
                termKey="embedding"
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={COLORS.accentPurple}
              />
            </h4>
            {expandedTerms.has("embedding") && (
              <InfoBox>{TRANSFORMER_CONCEPTS.embedding}</InfoBox>
            )}
            <Slider
              label="Embedding Boyutu"
              value={embedDim}
              onChange={(v) => setEmbedDim(Math.round(v))}
              min={2}
              max={8}
              step={1}
            />
            <InfoBox type={embedDim <= 3 ? "warning" : "info"}>
              <strong>dₖ = {embedDim}</strong> → Attention'da ÷ √{embedDim} = ÷ {Math.sqrt(embedDim).toFixed(2)} ile ölçeklenir.{" "}
              {embedDim <= 3
                ? "Küçük dₖ → daha keskin attention dağılımı (bir token baskın olur)"
                : embedDim >= 6
                ? "Büyük dₖ → daha yumuşak attention dağılımı (dikkat daha eşit dağılır)"
                : "Orta dₖ → dengeli attention dağılımı"}
              {" "}— Embedding boyutunu değiştirip attention heatmap'teki değişimi gözlemleyin!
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
                    const isSelected = selectedEmbedToken === i;
                    return (
                      <tr
                        key={i}
                        onClick={() =>
                          setSelectedEmbedToken(isSelected ? null : i)
                        }
                        style={{
                          cursor: "pointer",
                          background: isSelected
                            ? `${COLORS.accentPurple}11`
                            : "transparent",
                          transition: "background 0.2s",
                        }}
                      >
                        <td
                          style={{
                            padding: "4px 8px",
                            color: isSelected ? COLORS.accentPurple : COLORS.text,
                            fontWeight: 500,
                          }}
                        >
                          {t} {isSelected ? "▼" : "▶"}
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
              <div style={{ color: COLORS.textMuted, fontSize: 10, marginTop: 4 }}>
                💡 Bir token'a tıklayarak d0, d1, d2... değerlerinin nasıl hesaplandığını görün
              </div>
            </div>

            {/* Embedding Calculation Breakdown */}
            {selectedEmbedToken !== null && tokens[selectedEmbedToken] && (() => {
              const token = tokens[selectedEmbedToken];
              const chars = token.split("");
              const codes = chars.map((c) => c.charCodeAt(0));
              const seed = codes.reduce((a, c) => a + c, 0);
              const dims = Array.from({ length: embedDim }, (_, i) => {
                const sinPart = Math.sin(seed * (i + 1) * 0.1) * 0.5;
                const cosPart = Math.cos(seed * (i + 1) * 0.3) * 0.5;
                return { i, sinPart, cosPart, value: parseFloat((sinPart + cosPart).toFixed(3)) };
              });

              return (
                <div
                  style={{
                    background: `${COLORS.accentPurple}08`,
                    border: `1px solid ${COLORS.accentPurple}33`,
                    borderRadius: 10,
                    padding: 20,
                    marginTop: 16,
                  }}
                >
                  <h4 style={{ color: COLORS.accentPurple, margin: "0 0 16px 0", fontSize: 15 }}>
                    📐 Embedding Hesaplama: "{token}" token'ı için
                  </h4>

                  {/* Step 1: Character codes -> seed */}
                  <div style={{ marginBottom: 16 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                      <Badge text="Adım 1" color={COLORS.accentBlue} />
                      <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                        Karakter Kodları Toplamı (seed)
                      </span>
                    </div>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      {chars.map((c, k) => (
                        <div
                          key={k}
                          style={{
                            background: COLORS.surfaceLight,
                            borderRadius: 6,
                            padding: "8px 14px",
                            textAlign: "center",
                            minWidth: 50,
                          }}
                        >
                          <div style={{ color: COLORS.textMuted, fontSize: 10, marginBottom: 2 }}>
                            "{c}"
                          </div>
                          <div style={{ color: COLORS.accentBlue, fontSize: 15, fontWeight: 700, fontFamily: "monospace" }}>
                            {codes[k]}
                          </div>
                        </div>
                      ))}
                    </div>
                    <div style={{ marginTop: 8, background: COLORS.surfaceLight, borderRadius: 6, padding: "8px 14px", display: "inline-block" }}>
                      <span style={{ color: COLORS.textMuted, fontSize: 12 }}>seed = </span>
                      <span style={{ color: COLORS.accentBlue, fontSize: 14, fontWeight: 700, fontFamily: "monospace" }}>
                        {codes.join(" + ")} = {seed}
                      </span>
                    </div>
                  </div>

                  {/* Step 2: Per-dimension sin/cos calculation */}
                  <div style={{ marginBottom: 16 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                      <Badge text="Adım 2" color={COLORS.accentPurple} />
                      <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                        Her Boyut İçin sin/cos Hesabı
                      </span>
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                      {dims.map(({ i, sinPart, cosPart, value }) => (
                        <div
                          key={i}
                          style={{
                            background: COLORS.surfaceLight,
                            borderRadius: 6,
                            padding: "10px 14px",
                            display: "flex",
                            alignItems: "center",
                            gap: 12,
                            flexWrap: "wrap",
                          }}
                        >
                          <Badge text={`d${i}`} color={COLORS.accentPurple} />
                          <span style={{ color: COLORS.textDim, fontSize: 12, fontFamily: "monospace" }}>
                            sin({seed}×{i + 1}×0.1)×0.5 = {sinPart.toFixed(3)}
                          </span>
                          <span style={{ color: COLORS.textMuted, fontSize: 12 }}>+</span>
                          <span style={{ color: COLORS.textDim, fontSize: 12, fontFamily: "monospace" }}>
                            cos({seed}×{i + 1}×0.3)×0.5 = {cosPart.toFixed(3)}
                          </span>
                          <span style={{ color: COLORS.textMuted, fontSize: 12 }}>=</span>
                          <span
                            style={{
                              color: value > 0 ? COLORS.accent : COLORS.accentRed,
                              fontSize: 14,
                              fontWeight: 700,
                              fontFamily: "monospace",
                            }}
                          >
                            {value}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <InfoBox type="warning">
                    Not: Bu, gerçek bir modeldeki öğrenilmiş (trained) embedding tablosu değil —
                    aynı kelimenin her zaman aynı vektöre gitmesi için kullanılan deterministik bir
                    demo formülüdür. Gerçek bir modelde bu değerler, milyonlarca örnekle eğitim
                    sırasında öğrenilen serbest parametrelerdir (rastgele başlatılıp
                    backpropagation ile güncellenirler).
                  </InfoBox>
                </div>
              );
            })()}
          </div>
        )}

        {/* Positional Encoding */}
        {(showStage === "all" || showStage === "positional") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentOrange, margin: "0 0 8px 0", fontSize: 14 }}>
              3. Positional Encoding
              <ConceptToggle
                termKey="positional"
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={COLORS.accentOrange}
              />
            </h4>
            {expandedTerms.has("positional") && (
              <InfoBox>{TRANSFORMER_CONCEPTS.positional}</InfoBox>
            )}
            <InfoBox type="warning">
              PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) — Her token'a konum bilgisi eklenir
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
                <ConceptToggle
                  termKey="attention"
                  expandedTerms={expandedTerms}
                  onToggle={toggleTerm}
                  color={COLORS.accent}
                />
              </h4>
              {expandedTerms.has("attention") && (
                <InfoBox type="success">{TRANSFORMER_CONCEPTS.attention}</InfoBox>
              )}
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8 }}>
                <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Q, K, V nedir?</span>
                <ConceptToggle
                  termKey="qkv"
                  expandedTerms={expandedTerms}
                  onToggle={toggleTerm}
                  color={COLORS.accent}
                />
              </div>
              {expandedTerms.has("qkv") && (
                <InfoBox>{TRANSFORMER_CONCEPTS.qkv}</InfoBox>
              )}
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
                          {t} {selectedAttnRow === i ? "▼" : "▶"}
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
                  💡 Bir satıra tıklayarak softmax hesaplama adımlarını görün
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
                      📐 Softmax Hesaplama: "{tokenName}" token'ı için
                    </h4>

                    {/* Step 1: Raw Scores */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="Adım 1" color={COLORS.accentBlue} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          Q·Kᵀ Ham Skorları (Query × Key)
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
                        <Badge text="Adım 2" color={COLORS.accentPurple} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          √dₖ ile Ölçekleme (÷ √{dk} = ÷ {sqrtDk.toFixed(1)})
                        </span>
                      </div>
                      <InfoBox>
                        Neden ölçekliyoruz? Büyük değerler softmax'ta bir token'ın tüm dikkati almasına neden olur.
                        √dₖ ile bölmek gradyanların stabil kalmasını sağlar.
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
                              {row[j].toFixed(2)} ÷ {sqrtDk.toFixed(1)}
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
                        <Badge text="Adım 3" color={COLORS.accentOrange} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          e üssü alma (eˣ)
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
                        <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Σ eˣ = </span>
                        <span style={{ color: COLORS.accentOrange, fontSize: 14, fontWeight: 700, fontFamily: "monospace" }}>
                          {exps.map((e) => e.toFixed(4)).join(" + ")} = {sumExp.toFixed(4)}
                        </span>
                      </div>
                    </div>

                    {/* Step 4: Normalize */}
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <Badge text="Adım 4" color={COLORS.accent} />
                        <span style={{ color: COLORS.text, fontSize: 13, fontWeight: 500 }}>
                          Normalize et (eˣᵢ ÷ Σeˣ) → Olasılık dağılımı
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
                                {exps[j].toFixed(3)} ÷ {sumExp.toFixed(3)}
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
                      <strong style={{ color: COLORS.accent }}>✅ Doğrulama:</strong>{" "}
                      {softmaxed.map((s) => (s * 100).toFixed(1) + "%").join(" + ")} ={" "}
                      <strong>{(softmaxed.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%</strong>
                      <span style={{ color: COLORS.textMuted }}> (toplam her zaman %100)</span>
                      <br />
                      <strong style={{ color: COLORS.accentOrange }}>🎯 Sonuç:</strong>{" "}
                      "{tokenName}" token'ı en çok{" "}
                      <strong style={{ color: COLORS.accent }}>
                        "{tokens[softmaxed.indexOf(Math.max(...softmaxed))]}"
                      </strong>{" "}
                      token'ına dikkat ediyor (%{(Math.max(...softmaxed) * 100).toFixed(1)})
                    </div>
                  </div>
                );
              })()}
              <InfoBox type="success">
                Attention(Q,K,V) = softmax(QKᵀ / √dₖ) × V — Her token diğer token'lara ne
                kadar "dikkat" ettiğini öğrenir
              </InfoBox>
            </div>
          )}

        {/* FFN & Output */}
        {(showStage === "all" || showStage === "ffn") && (
          <div style={{ marginBottom: 20 }}>
            <h4 style={{ color: COLORS.accentPink, margin: "0 0 8px 0", fontSize: 14 }}>
              5. Feed-Forward Network
              <ConceptToggle
                termKey="ffn"
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={COLORS.accentPink}
              />
            </h4>
            {expandedTerms.has("ffn") && (
              <InfoBox>{TRANSFORMER_CONCEPTS.ffn}</InfoBox>
            )}
            <InfoBox>
              FFN(x) = max(0, xW₁ + b₁)W₂ + b₂ — Her pozisyon bağımsız olarak işlenir (genellikle
              4×d_model genişliğinde)
            </InfoBox>
          </div>
        )}
        {(showStage === "all" || showStage === "output") && (
          <div>
            <h4 style={{ color: COLORS.accentRed, margin: "0 0 8px 0", fontSize: 14 }}>
              6. Çıktı — Sonraki Token Tahmini
              <ConceptToggle
                termKey="output"
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={COLORS.accentRed}
              />
            </h4>
            {expandedTerms.has("output") && (
              <InfoBox>{TRANSFORMER_CONCEPTS.output}</InfoBox>
            )}
            <InfoBox>
              Model, girdideki tüm token'ları işledikten sonra sonraki en olası token'ları tahmin eder.
              Olasılıklar softmax ile hesaplanır.
            </InfoBox>
            {(() => {
              // Generate contextual predictions based on input
              const lastToken = tokens[tokens.length - 1] || "";
              const contextPredictions = {
                "sevimlidir": ["hayvanlar", "kediler", "onlar", "ve", "çok"],
                "güzel": ["bir", "gün", "olacak", "değil", "mi"],
                "kedi": ["çok", "bir", "yavru", "siyah", "ve"],
                "hava": ["güzel", "soğuk", "sıcak", "kötü", "bulutlu"],
                "çok": ["güzel", "iyi", "fazla", "büyük", "önemli"],
                "iyi": ["bir", "günler", "olacak", "değil", "ve"],
              };
              // Find best match or generate from last token
              const seed = lastToken.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
              const defaults = ["ve", "bir", "olan", "için", "da"];
              const candidates = contextPredictions[lastToken.toLowerCase()] || defaults;
              // Generate probabilities
              const rawProbs = candidates.map((_, i) => Math.exp(-i * 0.7 + (Math.sin(seed + i) * 0.3)));
              const sumProbs = rawProbs.reduce((a, b) => a + b, 0);
              const probs = rawProbs.map(p => p / sumProbs);

              return (
                <div>
                  <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 8 }}>
                    "{tokens.join(" ")}" → sonraki token ne olabilir?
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
                    En yüksek olasılıklı token seçilir (greedy) veya olasılık dağılımından örneklenir (sampling, temperature)
                  </div>
                </div>
              );
            })()}
          </div>
        )}
      </Card>

      <QuizSection questions={QUIZ_DATA.transformer} />
    </div>
  );
}

// ============================================================
// TAB 3: TOKENIZATION
// ============================================================
function TokenizationTab() {
  const [text, setText] = useState("Bugün hava çok güzel. Dışarı çıkalım.");
  const [method, setMethod] = useState("word");
  const [customVocab, setCustomVocab] = useState("");

  const tokenize = (text, method) => {
    switch (method) {
      case "word":
        return text.match(/[\wçğıöşüÇĞİÖŞÜ]+|[^\s\wçğıöşüÇĞİÖŞÜ]+/g) || [];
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
  const [saText, setSaText] = useState("Kedi süt içti çünkü o çok susadı");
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
      desc: "En sık geçen karakter çiftlerini birleştirerek alt kelimeler oluşturur",
      used: "GPT-2, GPT-3, GPT-4",
      color: COLORS.accentBlue,
      example: {
        input: "öğrenme",
        steps: [
          { step: "Başlangıç", tokens: ["ö", "ğ", "r", "e", "n", "m", "e"], note: "Her karakter ayrı token" },
          { step: "Birleştir: e+n → en", tokens: ["ö", "ğ", "r", "en", "m", "e"], note: "'en' çifti en sık → birleştir" },
          { step: "Birleştir: m+e → me", tokens: ["ö", "ğ", "r", "en", "me"], note: "'me' çifti sık → birleştir" },
          { step: "Birleştir: en+me → enme", tokens: ["ö", "ğ", "r", "enme"], note: "Alt kelime oluştu" },
          { step: "Birleştir: ö+ğ → öğ", tokens: ["öğ", "r", "enme"], note: "Vocab'a eklenir" },
          { step: "Sonuç", tokens: ["öğ", "r", "enme"], note: "3 token — vocab boyutuna göre durur" },
        ],
      },
    },
    {
      name: "WordPiece",
      desc: "BPE'ye benzer, ancak birleştirme kararı olasılık hesabına dayanır",
      used: "BERT, DistilBERT",
      color: COLORS.accentPurple,
      example: {
        input: "oynuyorum",
        steps: [
          { step: "Kelime başı", tokens: ["oynuyorum"], note: "Kelime vocab'da var mı? → Hayır" },
          { step: "Parçala", tokens: ["oynu", "##yorum"], note: "## = kelime devamı işareti" },
          { step: "Kontrol", tokens: ["oynu", "##yorum"], note: "'oynu' vocab'da? Hayır → daha böl" },
          { step: "Alt parçala", tokens: ["oy", "##nu", "##yorum"], note: "'oy' vocab'da? Evet ✓" },
          { step: "Sonuç", tokens: ["oy", "##nu", "##yorum"], note: "Likelihood en yüksek bölme seçilir" },
        ],
      },
    },
    {
      name: "SentencePiece",
      desc: "Dil bağımsız çalışır, boşlukları da token olarak ele alır",
      used: "T5, ALBERT, XLNet",
      color: COLORS.accent,
      example: {
        input: "Merhaba dünya",
        steps: [
          { step: "Ham metin", tokens: ["M", "e", "r", "h", "a", "b", "a", "▁", "d", "ü", "n", "y", "a"], note: "▁ = boşluk da token olarak işlenir" },
          { step: "BPE/Unigram", tokens: ["▁Mer", "haba", "▁dün", "ya"], note: "Dil bağımsız — ön işlem gerekmez" },
          { step: "Sonuç", tokens: ["▁Mer", "haba", "▁dün", "ya"], note: "4 token — Çince, Japonca, Türkçe hepsi aynı şekilde" },
        ],
      },
    },
    {
      name: "Unigram LM",
      desc: "Olası token listesinden en iyi kombinasyonu seçer",
      used: "XLNet, ALBERT",
      color: COLORS.accentOrange,
      example: {
        input: "güneşli",
        steps: [
          { step: "Olası bölmeler", tokens: ["güneşli"], note: "Tüm olası alt kelime kombinasyonları hesaplanır" },
          { step: "Seçenek 1", tokens: ["güneş", "li"], note: "P = 0.72 — En yüksek olasılık ✓" },
          { step: "Seçenek 2", tokens: ["gün", "eş", "li"], note: "P = 0.45" },
          { step: "Seçenek 3", tokens: ["g", "ü", "n", "e", "ş", "l", "i"], note: "P = 0.08 — Karakter bazlı, düşük olasılık" },
          { step: "Sonuç", tokens: ["güneş", "li"], note: "En yüksek likelihood'a sahip bölme seçilir" },
        ],
      },
    },
    {
      name: "NLTK / spaCy",
      desc: "Kural tabanlı klasik tokenizer'lardır",
      used: "Araştırma ve basit NLP projeleri",
      color: COLORS.accentPink,
      example: {
        input: "Dr. Ayşe'nin kedisi",
        steps: [
          { step: "Kural: Boşluk", tokens: ["Dr.", "Ayşe'nin", "kedisi"], note: "Basit split — ama nokta sorunu!" },
          { step: "Kural: Noktalama", tokens: ["Dr.", "Ayşe", "'", "nin", "kedisi"], note: "Kısaltma kuralı: Dr. bölünmez" },
          { step: "Kural: Ek ayırma", tokens: ["Dr.", "Ayşe", "'nin", "kedisi"], note: "Türkçe ek kuralları uygulanır" },
          { step: "Sonuç", tokens: ["Dr.", "Ayşe", "'nin", "kedisi"], note: "Kural bazlı — dile özgü kurallar gerekir" },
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
        Farklı tokenization yöntemlerini deneyin ve Self-Attention mekanizmasını keşfedin.
      </p>

      {/* Tokenization Demo */}
      <Card title="✂️ Tokenization Demosu">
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
              {t === " " ? "▫" : t}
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
            <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Token Sayısı:</span>{" "}
            <span style={{ color: COLORS.accent, fontWeight: 700 }}>{toks.length}</span>
          </div>
          <div>
            <span style={{ color: COLORS.textMuted, fontSize: 12 }}>Yöntem:</span>{" "}
            <span style={{ color: COLORS.accentBlue, fontWeight: 500 }}>
              {method === "word"
                ? "Kelime Bazlı"
                : method === "char"
                ? "Karakter Bazlı"
                : method === "subword"
                ? "Alt Kelime Bazlı"
                : "Cümle Bazlı"}
            </span>
          </div>
        </div>
      </Card>

      {/* Tokenizer Methods */}
      <Card title="🔧 Popüler Tokenizer Yöntemleri">
        <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 12 }}>
          Bir yönteme tıklayarak adım adım örneğini görün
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
                  <span style={{ color: COLORS.textMuted, fontSize: 12 }}>{isExpanded ? "▼" : "▶"}</span>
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
      <Card title="🎯 Self-Attention Mekanizması">
        <InfoBox type="info">
          Bir token işlenirken, cümledeki diğer token'lara ne kadar "dikkat" ettiğini gösterir.
          Bir token'a tıklayın!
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
            <strong style={{ color: COLORS.accent }}>"{saTokens[saSelected]}"</strong> token'ı
            işlenirken, cümledeki diğer token'lara olan dikkat ağırlıkları yukarıda gösterilmektedir.
          </div>
        )}
      </Card>

      <QuizSection questions={QUIZ_DATA.tokenization} />
    </div>
  );
}

// ============================================================
// TAB 4: LLM ARCHITECTURE
// ============================================================
const LLM_CONCEPTS = [
  {
    key: "llm",
    label: "LLM (Büyük Dil Modeli) Nedir?",
    color: COLORS.accentBlue,
    text: "Devasa miktarda metin üzerinde eğitilmiş, milyarlarca parametreye sahip bir sinir ağıdır (genellikle Transformer mimarisiyle kurulur). Temel görevi, verilen bir metin dizisinden sonraki en olası kelimeyi/token'ı tahmin etmektir — ama bu basit görev, ölçek büyüdükçe metin üretme, soru cevaplama, özetleme, kod yazma gibi geniş bir yetenek yelpazesine dönüşür.",
  },
  {
    key: "contextWindow",
    label: "Context Window (Bağlam Penceresi) Nedir?",
    color: COLORS.accentPurple,
    text: "Modelin tek bir istekte aynı anda 'görebildiği' maksimum token (girdi + çıktı) miktarıdır. Örneğin 128K'lık bir bağlam penceresi, yaklaşık 100.000 kelimelik bir metni tek seferde işleyebileceği anlamına gelir. Konuşma geçmişi, dökümanlar, sistem promptu — hepsi bu pencereye dahildir; pencere dolarsa en eski içerik model tarafından 'görülemez' hale gelir.",
  },
  {
    key: "hallucination",
    label: "Halüsinasyon Nedir?",
    color: COLORS.accentRed,
    text: "Modelin, kendinden emin bir dille ama gerçekte yanlış, uydurma veya kaynağı olmayan bilgi üretmesidir (örn. var olmayan bir makaleyi kaynak göstermek). LLM'ler bir sonraki token'ı olasılıksal olarak tahmin eder — 'doğru' olanı değil 'en olası görüneni' üretir; bu yüzden çıktılar her zaman bağımsız olarak doğrulanmalıdır.",
  },
];

function LLMTab() {
  const [activeStage, setActiveStage] = useState("pretrain");
  const [expandedTerms, setExpandedTerms] = useState(new Set());
  const toggleTerm = (key) =>
    setExpandedTerms((prev) => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });
  const [apiKey, setApiKey] = useState("");
  const [prompt, setPrompt] = useState("");
  const [response, setResponse] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState("claude");
  const [evalCriteria, setEvalCriteria] = useState("cost");

  // Pre-training simulation
  const defaultSentences = [
    { text: "Bugün hava çok ___", options: ["güzel", "kötü", "soğuk", "sıcak", "güneşli"], correct: 0 },
    { text: "Kediler çok ___ hayvanlardır", options: ["sevimli", "tehlikeli", "büyük", "hızlı", "ağır"], correct: 0 },
    { text: "Türkiye'nin başkenti ___", options: ["Ankara", "İstanbul", "İzmir", "Bursa", "Antalya"], correct: 0 },
    { text: "Sabah kahvaltıda ___ içerim", options: ["çay", "su", "kahve", "süt", "ayran"], correct: 0 },
    { text: "Güneş ___ doğar", options: ["doğudan", "batıdan", "kuzeyden", "güneyden", "yukarıdan"], correct: 0 },
    { text: "Yağmur yağınca ___ kullanırız", options: ["şemsiye", "güneş gözlüğü", "mayo", "terlik", "eldiven"], correct: 0 },
    { text: "Kitap okumak ___ geliştirir", options: ["zihni", "kasları", "boyu", "hızı", "ağırlığı"], correct: 0 },
    { text: "Kış mevsiminde hava ___ olur", options: ["soğuk", "sıcak", "ılık", "nemli", "kuru"], correct: 0 },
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
        { input: "Çok kötü bir deneyim", label: "Negatif" },
        { input: "Fiyat makul ama kalite düşük", label: "Karma" },
        { input: "Mükemmel müşteri hizmeti", label: "Pozitif" },
        { input: "Ürün beklediğim gibi değil", label: "Negatif" },
      ],
      testPlaceholder: "Bir yorum yazıp modeli test edin...",
      defaultTest: "Bu restoran gerçekten çok lezzetli",
      predict: (text) => {
        if (text.match(/güzel|harika|mükemmel|iyi|lezzetli|süper|başarılı|seviyorum|muhteşem|enfes|beğendim|tavsiye/i)) return "Pozitif";
        if (text.match(/kötü|berbat|rezalet|fena|korkunç|nefret|beğenmedim|pişman|kırık|bozuk|yetersiz/i)) return "Negatif";
        return "Karma";
      },
    },
    ner: {
      name: "Varlık İsmi Tanıma (NER)",
      examples: [
        { input: "Ahmet dün İstanbul'a gitti", label: "Ahmet→KİŞİ, İstanbul→YER" },
        { input: "Apple yeni iPhone'u tanıttı", label: "Apple→ŞİRKET, iPhone→ÜRÜN" },
        { input: "Türkiye Cumhuriyeti 1923'te kuruldu", label: "Türkiye Cumhuriyeti→ORG, 1923→TARİH" },
        { input: "Dr. Ayşe Yılmaz hastanede çalışıyor", label: "Ayşe Yılmaz→KİŞİ" },
        { input: "Tesla'nın hisseleri %5 yükseldi", label: "Tesla→ŞİRKET" },
      ],
      testPlaceholder: "Bir cümle yazıp varlıkları bulun...",
      defaultTest: "Elon Musk dün Berlin'de konuşma yaptı",
      predict: (text) => {
        const entities = [];
        const words = text.split(/\s+/);
        words.forEach(w => {
          const clean = w.replace(/[^a-zA-ZçğıöşüÇĞİÖŞÜ]/g, "");
          if (clean && clean[0] === clean[0].toUpperCase() && clean.length > 1) {
            entities.push(`${clean}→KİŞİ/YER`);
          }
        });
        return entities.length > 0 ? entities.join(", ") : "Varlık bulunamadı";
      },
    },
    summarize: {
      name: "Metin Özetleme",
      examples: [
        { input: "Yapay zeka, insan zekasını taklit eden sistemlerdir. Makine öğrenmesi, derin öğrenme ve doğal dil işleme gibi alt dalları vardır.", label: "Özet: YZ insan zekasını taklit eder; ML, DL, NLP alt dallarıdır." },
        { input: "Python, 1991'de Guido van Rossum tarafından geliştirilmiş bir programlama dilidir. Basit sözdizimi ile bilinir.", label: "Özet: Python, 1991'de geliştirilen basit sözdizimli bir dildir." },
        { input: "İklim değişikliği sera gazlarının artmasıyla hızlanmaktadır. Küresel sıcaklıklar son 100 yılda 1°C arttı.", label: "Özet: Sera gazları iklim değişikliğini hızlandırıyor, sıcaklık 1°C arttı." },
        { input: "Blockchain, merkezi olmayan ve şeffaf bir kayıt tutma teknolojisidir. Bitcoin'in temelini oluşturur.", label: "Özet: Blockchain merkezi olmayan şeffaf kayıt teknolojisidir." },
        { input: "Elektrikli araçlar fosil yakıtlara alternatif olarak geliştirilmektedir. Batarya teknolojisi hızla ilerliyor.", label: "Özet: EV'ler fosil yakıt alternatifi, batarya teknolojisi gelişiyor." },
      ],
      testPlaceholder: "Özetlenecek bir metin yazın...",
      defaultTest: "Transformer mimarisi 2017'de Google tarafından tanıtıldı. Attention mekanizması ile çalışır ve NLP'de devrim yarattı.",
      predict: (text) => {
        const words = text.split(/\s+/);
        if (words.length <= 5) return text;
        return "Özet: " + words.slice(0, Math.ceil(words.length * 0.4)).join(" ") + "...";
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
      question: "Python'da bir listeyi nasıl sıralarım?",
      responses: [
        { id: "A", text: "sorted() fonksiyonu kullanabilirsiniz. Örnek:\n\nliste = [3, 1, 4, 1, 5]\nsirali = sorted(liste)\nprint(sirali)  # [1, 1, 3, 4, 5]\n\nYerinde sıralama için liste.sort() da kullanılabilir.\nsorted() orijinal listeyi değiştirmez, yeni liste döndürür.", quality: "high" },
        { id: "B", text: "sort() kullan.", quality: "low" },
        { id: "C", text: "Python'da sıralama için sorted() veya .sort() metodu kullanılır. sorted() yeni liste döndürür, .sort() yerinde sıralar.", quality: "medium" },
      ],
    },
    {
      question: "Makine öğrenmesi ile derin öğrenme arasındaki fark nedir?",
      responses: [
        { id: "A", text: "Makine öğrenmesi (ML), veriden örüntü öğrenen algoritmalar genel kategorisidir.\n\nDerin öğrenme (DL), ML'nin bir alt dalıdır ve çok katmanlı sinir ağları kullanır.\n\nTemel farklar:\n- ML: Özellik mühendisliği gerektirir\n- DL: Özellikleri otomatik öğrenir\n- DL daha fazla veri ve hesaplama gücü gerektirir\n- DL görüntü, ses, metin gibi yapılandırılmamış veride üstündür", quality: "high" },
        { id: "B", text: "Derin öğrenme daha iyidir.", quality: "low" },
        { id: "C", text: "ML algoritmalar kullanır, DL sinir ağları kullanır. DL, ML'nin alt dalıdır ve daha fazla veri gerektirir.", quality: "medium" },
      ],
    },
    {
      question: "REST API nedir ve nasıl çalışır?",
      responses: [
        { id: "A", text: "REST (Representational State Transfer), web servisleri için bir mimari stildir.\n\nTemel prensipler:\n- Stateless: Her istek bağımsızdır\n- HTTP metotları: GET (oku), POST (oluştur), PUT (güncelle), DELETE (sil)\n- URL tabanlı kaynak adresleme\n\nÖrnek:\nGET /api/users → Tüm kullanıcıları getir\nPOST /api/users → Yeni kullanıcı oluştur\nGET /api/users/1 → ID=1 kullanıcıyı getir", quality: "high" },
        { id: "B", text: "API'dir, veri alışverişi yapar.", quality: "low" },
        { id: "C", text: "REST, HTTP protokolü üzerinden çalışan bir web servis mimarisidir. GET, POST, PUT, DELETE metotlarını kullanır ve stateless'tır.", quality: "medium" },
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
      title: "Pre-training (Ön Eğitim)",
      color: COLORS.accentBlue,
      desc: 'Büyük metin verisi üzerinde "sonraki kelimeyi tahmin et" görevi ile eğitilir. Etiketli veriye gerek yoktur.',
      details: [
        "Büyük metin verisi (internet, kitaplar, vs.)",
        "Öz-denetimli öğrenme (self-supervised)",
        'Görev: "Sonraki kelimeyi tahmin et"',
        "Milyarlarca parametre öğrenilir",
        "Çıktı: Temel model (foundation model)",
      ],
    },
    finetune: {
      title: "Fine-tuning (İnce Ayar)",
      color: COLORS.accentPurple,
      desc: "Ön eğitimden sonra, belirli görevler için daha küçük ve özel veri setleriyle modele ince ayar yapılır.",
      details: [
        "Özel/etiketli veri seti kullanılır",
        "Denetimli öğrenme (supervised learning)",
        "Belirli bir göreve özelleştirilir",
        "Daha az veri ve hesaplama gerektirir",
        "Örn: Soru-Cevap, özetleme, çeviri",
      ],
    },
    rlhf: {
      title: "RLHF (İnsan Geri Bildirimi ile Pekiştirmeli Öğrenme)",
      color: COLORS.accent,
      desc: "İnsan değerlendiriciler modelin çıktılarını sıralar, model bu geri bildirimle hizalanır.",
      details: [
        "1. Model birden fazla yanıt üretir",
        "2. İnsan değerlendiriciler en iyiyi seçer",
        "3. Ödül modeli eğitilir",
        "4. PPO ile model güncellenir",
        "Sonuç: Daha yararlı, güvenli cevaplar",
      ],
    },
  };

  const evalData = {
    cost: {
      title: "Maliyet",
      icon: "💰",
      models: [
        { name: "GPT-4o", score: 6, note: "Orta-yüksek" },
        { name: "Claude 3.5", score: 5, note: "Orta" },
        { name: "Gemini 1.5", score: 4, note: "Düşük-orta" },
        { name: "LLaMA 3", score: 9, note: "Ücretsiz (açık kaynak)" },
        { name: "Mistral", score: 8, note: "Düşük" },
      ],
    },
    privacy: {
      title: "Gizlilik",
      icon: "🔒",
      models: [
        { name: "GPT-4o", score: 6, note: "Cloud tabanlı" },
        { name: "Claude 3.5", score: 7, note: "İyi veri politikası" },
        { name: "Gemini 1.5", score: 5, note: "Google ekosistemi" },
        { name: "LLaMA 3", score: 10, note: "Yerel çalıştırılabilir" },
        { name: "Mistral", score: 9, note: "Yerel çalıştırılabilir" },
      ],
    },
    performance: {
      title: "Performans",
      icon: "📊",
      models: [
        { name: "GPT-4o", score: 9, note: "En yüksek" },
        { name: "Claude 3.5", score: 9, note: "Çok yüksek" },
        { name: "Gemini 1.5", score: 8, note: "Yüksek" },
        { name: "LLaMA 3", score: 7, note: "İyi" },
        { name: "Mistral", score: 7, note: "İyi" },
      ],
    },
    context: {
      title: "Bağlam Uzunluğu",
      icon: "📏",
      models: [
        { name: "GPT-4o", score: 8, note: "128K token" },
        { name: "Claude 3.5", score: 9, note: "200K token" },
        { name: "Gemini 1.5", score: 10, note: "1M+ token" },
        { name: "LLaMA 3", score: 6, note: "8K-128K" },
        { name: "Mistral", score: 5, note: "32K token" },
      ],
    },
    speed: {
      title: "Hız",
      icon: "⚡",
      models: [
        { name: "GPT-4o", score: 9, note: "Çok hızlı" },
        { name: "Claude 3.5", score: 7, note: "Hızlı" },
        { name: "Gemini 1.5", score: 8, note: "Hızlı" },
        { name: "LLaMA 3", score: 6, note: "Donanıma bağlı" },
        { name: "Mistral", score: 8, note: "Çok hızlı" },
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
        LLM Mimarisi & Değerlendirme
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Büyük Dil Modellerinin eğitim süreçleri ve değerlendirme kriterleri.
      </p>

      {/* Key Concepts */}
      <Card title="📚 Temel Kavramlar">
        {LLM_CONCEPTS.map((c, i) => (
          <div
            key={c.key}
            style={{
              marginBottom: i === LLM_CONCEPTS.length - 1 ? 0 : 14,
              paddingBottom: i === LLM_CONCEPTS.length - 1 ? 0 : 14,
              borderBottom:
                i === LLM_CONCEPTS.length - 1 ? "none" : `1px solid ${COLORS.border}`,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ color: c.color, fontWeight: 600, fontSize: 14 }}>{c.label}</span>
              <ConceptToggle
                termKey={c.key}
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={c.color}
              />
            </div>
            {expandedTerms.has(c.key) && (
              <div style={{ marginTop: 8 }}>
                <InfoBox>{c.text}</InfoBox>
              </div>
            )}
          </div>
        ))}
      </Card>

      {/* Training Pipeline */}
      <Card title="🎓 LLM Eğitim Pipeline">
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
            { label: "Büyük Veri", color: COLORS.textMuted },
            { label: "→" },
            { label: "Pre-training", color: COLORS.accentBlue },
            { label: "→" },
            { label: "Temel Model", color: COLORS.textMuted },
            { label: "→" },
            { label: "Fine-tuning", color: COLORS.accentPurple },
            { label: "→" },
            { label: "RLHF", color: COLORS.accent },
            { label: "→" },
            { label: "Hizalanmış Model", color: COLORS.accentOrange },
          ].map((item, i) =>
            item.label === "→" ? (
              <span key={i} style={{ color: COLORS.textMuted, fontSize: 18 }}>
                →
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
        <Card title="🎮 Pre-training Simülasyonu: Sonraki Kelimeyi Tahmin Et">
          <InfoBox type="info">
            Pre-training sırasında model, cümledeki maskelenmiş kelimeyi tahmin etmeye çalışır.
            Siz de modelin rolüne geçin! Her cümlenin kendine ait doğru cevabı vardır.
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
                Cümle {(ptIndex % ptSentences.length) + 1} / {ptSentences.length}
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
                Doğru cevap: <strong>{currentPtSentence.options[currentPtSentence.correct]}</strong>
              </div>
            )}
          </div>

          {/* Options */}
          <div style={{ marginBottom: 16 }}>
            <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8 }}>
              Model tahminleri (olasılık dağılımı):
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
                    {ptRevealed && isCorrectAnswer && <span style={{ color: COLORS.accent, fontSize: 14 }}>✓</span>}
                    {ptRevealed && isSelected && !isCorrectAnswer && <span style={{ color: COLORS.accentRed, fontSize: 14 }}>✗</span>}
                  </div>
                );
              })}
            </div>
          </div>

          {ptRevealed && (
            <div style={{ marginBottom: 16 }}>
              <InfoBox type={ptSelected === currentPtSentence.correct ? "success" : "warning"}>
                {ptSelected === currentPtSentence.correct
                  ? "✅ Doğru! Model de zamanla bu tahminini güçlendirir."
                  : `❌ Doğru cevap "${currentPtSentence.options[currentPtSentence.correct]}". Model hatasından öğrenir — sonraki epoch'ta doğru cevabın olasılığı artacak.`}
                <br />
                <strong>Backpropagation:</strong> Hata gradyanı hesaplanır → Ağırlıklar güncellenir → "{currentPtSentence.options[currentPtSentence.correct]}" olasılığı artar.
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
                ▶ Sonraki Cümle (Epoch {ptEpoch + 1})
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
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Doğru / Toplam</div>
              <div style={{ color: COLORS.accent, fontSize: 22, fontWeight: 700 }}>{ptCorrect}/{ptEpoch}</div>
            </div>
            <div style={{ background: COLORS.surfaceLight, borderRadius: 8, padding: 12, flex: 1, textAlign: "center" }}>
              <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Doğruluk</div>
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
              🔄 Sıfırla
            </Button>
            <Button
              onClick={() => setPtShowCustom(!ptShowCustom)}
              active={ptShowCustom}
              color={COLORS.accentPurple}
            >
              ➕ Özel Cümle Ekle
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
                Özel Cümle Ekle
              </div>
              <div style={{ marginBottom: 10 }}>
                <label style={{ color: COLORS.textDim, fontSize: 12, display: "block", marginBottom: 4 }}>
                  Cümle (___ ile boşluk belirtin):
                </label>
                <input
                  type="text"
                  value={ptCustomSentence}
                  onChange={(e) => setPtCustomSentence(e.target.value)}
                  placeholder="Örn: İstanbul'da en çok ___ yenir"
                  style={{
                    width: "100%", padding: "10px 14px", background: COLORS.surfaceLight,
                    border: `1px solid ${COLORS.border}`, borderRadius: 8, color: COLORS.text,
                    fontSize: 14, fontFamily: "inherit", outline: "none", boxSizing: "border-box",
                  }}
                />
              </div>
              <div style={{ marginBottom: 10 }}>
                <label style={{ color: COLORS.textDim, fontSize: 12, display: "block", marginBottom: 4 }}>
                  Seçenekler (virgülle ayırın, ilk seçenek doğru cevap):
                </label>
                <input
                  type="text"
                  value={ptCustomOptions}
                  onChange={(e) => setPtCustomOptions(e.target.value)}
                  placeholder="Örn: balık, pizza, hamburger, döner, lahmacun"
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
                  ✅ Ekle
                </Button>
                <span style={{ color: COLORS.textMuted, fontSize: 11 }}>
                  Toplam {ptSentences.length} cümle mevcut
                </span>
              </div>
            </div>
          )}
        </Card>
      )}

      {/* Fine-tuning Simulation */}
      {activeStage === "finetune" && (
        <Card title={`🎮 Fine-tuning Simülasyonu: ${currentFtTask.name}`}>
          <InfoBox type="info">
            Temel model, özel etiketli veri ile belirli bir göreve ince ayar yapılır.
            Farklı görev türlerini seçin ve eğitim sürecini gözlemleyin.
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
              Eğitim Verisi ({ftTrained}/{allFtExamples.length} eğitildi):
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
                    {isTrained ? "✓" : i + 1}
                  </div>
                  <div style={{ flex: 1, color: COLORS.text, fontSize: 13 }}>"{ex.input}"</div>
                  <Badge
                    text={ex.label}
                    color={ex.label.includes("Pozitif") || ex.label.includes("Özet") ? COLORS.accent : ex.label.includes("Negatif") ? COLORS.accentRed : COLORS.accentOrange}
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
                {ftTrained >= allFtExamples.length ? "✅ Tüm örnekler eğitildi!" : `▶ Örnek ${ftTrained + 1}'i Eğit`}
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
                🔄 Sıfırla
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
              ➕ Özel Eğitim Verisi Ekle:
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
              🧪 Fine-tuned Modeli Test Et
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
            <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
              <div style={{ color: COLORS.textDim, fontSize: 13 }}>Tahmin:</div>
              {ftTrained === 0 ? (
                <Badge text="Model henüz eğitilmedi" color={COLORS.textMuted} />
              ) : (() => {
                const trainedExamples = allFtExamples.slice(0, ftTrained);
                const memorized = trainedExamples.find(
                  (ex) => ex.input.trim().toLowerCase() === ftTestInput.trim().toLowerCase()
                );
                const prediction = memorized ? memorized.label : currentFtTask.predict(ftTestInput);
                return (
                  <>
                    <div style={{ color: COLORS.text, fontSize: 14, fontWeight: 500 }}>
                      {prediction}
                    </div>
                    {memorized ? (
                      <span style={{ color: COLORS.accent, fontSize: 12 }}>
                        🎯 Eğitim verisinde birebir var (ezberlendi) — Güven: 99%
                      </span>
                    ) : (
                      <span style={{ color: COLORS.textMuted, fontSize: 12 }}>
                        (Genelleme — Güven: {(ftAccuracy * 100).toFixed(0)}%)
                      </span>
                    )}
                  </>
                );
              })()}
            </div>
          </div>
          <InfoBox type="warning">
            Not: Bu demo eğitim cümlelerini birebir "ezberler" — küçük veri setleriyle fine-tuning
            yapıldığında gerçek modellerde de benzer bir aşırı öğrenme (overfitting) riski vardır.
            Eğitim setinde olmayan yeni bir cümle test ederseniz, model önceden var olan genel
            örüntülere (anahtar kelimelere) göre tahmin yapar.
          </InfoBox>
        </Card>
      )}

      {/* RLHF Simulation */}
      {activeStage === "rlhf" && (
        <Card title="🎮 RLHF Simülasyonu: İnsan Geri Bildirimi">
          <InfoBox type="info">
            Model aynı soruya birden fazla yanıt üretir. Siz insan değerlendirici olarak yanıtları sıralayın.
            Bu sıralama ile ödül modeli eğitilir, sonra PPO algoritması modeli günceller.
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
            <div style={{ color: COLORS.textMuted, fontSize: 12, marginBottom: 4 }}>Kullanıcı Sorusu:</div>
            <div style={{ color: COLORS.text, fontSize: 16, fontWeight: 500 }}>"{currentRlhf.question}"</div>
          </div>

          <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8, fontWeight: 500 }}>
            Adım 1: Model yanıtlarını en iyiden en kötüye sıralayın (tıklayarak)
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
                      <span style={{ color: COLORS.text, fontSize: 14, fontWeight: 600 }}>Yanıt {r.id}</span>
                    </div>
                    {isRanked && (
                      <Badge
                        text={rank === 0 ? "🥇 En İyi" : rank === 1 ? "🥈 Orta" : "🥉 En Kötü"}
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
                Sıralama: {rlhfRanking.map((id, i) => `${i + 1}. Yanıt ${id}`).join(" → ")}
                {rlhfRanking.length < 3 && ` (${3 - rlhfRanking.length} daha seçin)`}
              </div>
              {rlhfRanking.length === 3 && (
                <Button onClick={() => {
                  setRlhfRewardTrained(true);
                  const scores = {};
                  rlhfRanking.forEach((id, i) => { scores[id] = i === 0 ? 0.92 : i === 1 ? 0.55 : 0.15; });
                  setRlhfModelScore(scores);
                }} active style={{ background: `${COLORS.accent}22` }}>
                  🧠 Adım 2'ye Geç: Ödül Modelini Eğit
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
                Adım 2: Ödül Modeli (Reward Model)
              </h4>
              <InfoBox type="success">
                İnsan sıralamanız bir ödül fonksiyonuna dönüştürüldü: R(yanıt) → puan.
                Bu fonksiyon artık herhangi bir yanıtı otomatik puanlayabilir.
              </InfoBox>

              {currentRlhf.responses.map((r) => {
                const score = rlhfModelScore[r.id] || 0;
                return (
                  <div key={r.id} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
                    <div style={{ width: 80, color: COLORS.text, fontSize: 13, fontWeight: 500 }}>Yanıt {r.id}</div>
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

              {/* Human ranking vs. designed quality */}
              {(() => {
                const qualityRank = { high: 0, medium: 1, low: 2 };
                const idealOrder = [...currentRlhf.responses]
                  .sort((a, b) => qualityRank[a.quality] - qualityRank[b.quality])
                  .map((r) => r.id);
                const matchesIdeal = idealOrder.every((id, i) => rlhfRanking[i] === id);
                return (
                  <InfoBox type={matchesIdeal ? "success" : "warning"}>
                    {matchesIdeal ? (
                      <>✅ Sıralamanız, yanıtların tasarlanan kalite sırasıyla (detaylı → orta → yetersiz) birebir örtüşüyor.</>
                    ) : (
                      <>
                        ⚠️ Tasarlanan kalite sırası <strong>{idealOrder.map((id) => `Yanıt ${id}`).join(" → ")}</strong> şeklindeydi,
                        ama siz <strong>{rlhfRanking.map((id) => `Yanıt ${id}`).join(" → ")}</strong> olarak sıraladınız.
                        RLHF'de ödül modeli tam da <em>sizin verdiğiniz</em> sıralamayı öğrenir — insan etiketleyicinin
                        hatası ya da tutarsızlığı doğrudan ödül modeline ve dolayısıyla nihai modele yansır.
                      </>
                    )}
                  </InfoBox>
                );
              })()}

              {/* Step 3: PPO - Interactive */}
              <div style={{ marginTop: 20 }}>
                <h4 style={{ color: COLORS.accentPurple, margin: "0 0 12px 0", fontSize: 15 }}>
                  Adım 3: PPO (Proximal Policy Optimization) ile Model Güncelleme
                </h4>
                <InfoBox>
                  PPO, modelin politikasını (π) adım adım günceler. Ödül modelinden gelen sinyali kullanarak modeli
                  yüksek puanlı yanıtlar üretmeye yönlendirir, ancak orijinal modelden çok sapmamasını da sağlar (KL penalty).
                </InfoBox>

                {/* PPO Steps Interactive */}
                <div style={{ display: "flex", flexDirection: "column", gap: 0, marginBottom: 16 }}>
                  {[
                    {
                      step: 1,
                      title: "Model Yanıt Üretir (Sampling)",
                      detail: "Mevcut politika π_θ ile yeni bir yanıt üretilir. Her token için olasılık dağılımı hesaplanır ve token seçilir.",
                      formula: "y ~ π_θ(y|x)",
                      color: COLORS.accentBlue,
                    },
                    {
                      step: 2,
                      title: "Ödül Modeli Puanlar (Reward)",
                      detail: "Üretilen yanıt ödül modeline verilir. Ödül modeli R(x, y) skoru döndürür. Yüksek puan = insanların tercih edeceği yanıt.",
                      formula: "r = R(x, y) - β × KL[π_θ || π_ref]",
                      color: COLORS.accentPurple,
                    },
                    {
                      step: 3,
                      title: "Avantaj Hesaplama (Advantage)",
                      detail: "Her token için 'bu token ne kadar iyi bir seçimdi?' sorusuna cevap verilir. Ödül ile baseline (beklenen ödül) arasındaki fark hesaplanır.",
                      formula: "A_t = R_t - V(s_t)  (GAE kullanılır)",
                      color: COLORS.accent,
                    },
                    {
                      step: 4,
                      title: "Politika Güncelleme (Clipped Objective)",
                      detail: "PPO'nun anahtarı: güncelleme çok büyük olmasın diye 'clip' mekanizması uygulanır. Bu, modelin bir adımda çok fazla değişmesini engeller — kararlı eğitim sağlar.",
                      formula: "L = min(r_t × A_t, clip(r_t, 1-ε, 1+ε) × A_t)",
                      color: COLORS.accentOrange,
                    },
                    {
                      step: 5,
                      title: "KL Divergence Kontrolü",
                      detail: "Güncellenmiş model (π_θ) ile orijinal model (π_ref) arasındaki fark ölçülür. Çok sapma varsa β penalty artırılır — model 'akıllıca sapma' yapar, 'çılgınca' değil.",
                      formula: "KL[π_θ || π_ref] < δ  (hedef aralıkta tut)",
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
                            {isActive ? "✓" : s.step}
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
                    {rlhfPpoStep >= 5 ? "✅ PPO Tamamlandı" : `▶ PPO Adım ${rlhfPpoStep + 1}`}
                  </Button>
                  {rlhfPpoStep > 0 && (
                    <Button onClick={() => setRlhfPpoStep(0)} color={COLORS.accentOrange}>
                      🔄 PPO Sıfırla
                    </Button>
                  )}
                </div>

                {rlhfPpoStep >= 5 && (
                  <div style={{
                    marginTop: 16, padding: 14, background: COLORS.surfaceLight, borderRadius: 8,
                    fontSize: 13, color: COLORS.text, lineHeight: 1.7, border: `1px solid ${COLORS.accent}33`,
                  }}>
                    <strong style={{ color: COLORS.accent }}>🎯 Sonuç:</strong> Bir PPO iterasyonu tamamlandı.
                    Model artık Yanıt {rlhfRanking[0]} tarzında — detaylı, örnekli, açıklayıcı — yanıtlar üretmeye yönlendirildi.
                    Kısa ve yetersiz yanıtlar (Yanıt {rlhfRanking[2]}) cezalandırıldı.
                    <br /><br />
                    <strong style={{ color: COLORS.accentPurple }}>Gerçek eğitimde:</strong> Bu döngü binlerce farklı soru ve yanıt çifti için tekrarlanır.
                    Her iterasyonda model biraz daha "insan tercihlerine" hizalanır.
                    KL penalty sayesinde model yaratıcılığını kaybetmeden güvenli ve yararlı çıktılar üretmeyi öğrenir.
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
                  🔄 Tekrar Sırala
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
                  ▶ Sonraki Senaryo
                </Button>
              </div>
            </div>
          )}
        </Card>
      )}
      <Card title="📊 LLM Değerlendirme Kriterleri">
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
      <Card title="🧪 LLM API Playground">
        <InfoBox type="warning">
          API key'inizi girerek gerçek bir LLM ile etkileşim kurabilirsiniz. Key yerel olarak
          kalır, sunucuya gönderilmez.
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
          placeholder="Prompt yazın..."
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
          {loading ? "⏳ Yanıt bekleniyor..." : "🚀 Gönder"}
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

      <QuizSection questions={QUIZ_DATA.llm} />
    </div>
  );
}

// ============================================================
// TAB 5: PROMPT ENGINEERING
// ============================================================
const PROMPT_CONCEPTS = [
  {
    key: "promptEngineering",
    label: "Prompt Engineering Nedir?",
    color: COLORS.accentBlue,
    text: "Bir yapay zeka modelinden istenen kaliteyi ve tutarlılığı almak için girdi metnini (prompt) bilinçli olarak tasarlama, test etme ve iyileştirme pratiğidir. İyi bir prompt; net bir rol, yeterli bağlam, açık bir görev tanımı ve gerektiğinde örnekler içerir.",
  },
  {
    key: "fewShot",
    label: "Few-shot / Zero-shot Prompting Nedir?",
    color: COLORS.accentPurple,
    text: "Zero-shot, modele hiçbir örnek vermeden doğrudan görevi tarif etmektir — model, eğitim sırasında öğrendiği genel bilgiye güvenir. Few-shot ise prompt içine bir veya birkaç örnek (girdi-çıktı çifti) ekleyerek modele beklenen format ve stili göstermektir; genellikle daha tutarlı sonuçlar verir.",
  },
  {
    key: "systemPrompt",
    label: "System Prompt Nedir?",
    color: COLORS.accentOrange,
    text: "Modelin nasıl davranacağını belirleyen, konuşma boyunca sabit kalan üst seviye bir talimattır (rol, ton, kurallar). Aşağıdaki '5 Adım Prompt Mimarisi'ndeki 'Rol Ver' ve 'Kurallar Koy' adımları, aslında bir system prompt'un iki temel bileşenidir.",
  },
];

function PromptTab() {
  const [activeFramework, setActiveFramework] = useState("5step");
  const [expandedTerms, setExpandedTerms] = useState(new Set());
  const toggleTerm = (key) =>
    setExpandedTerms((prev) => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });
  const [promptParts, setPromptParts] = useState({
    role: "Sen 10 yıllık deneyimli bir Senior Data Scientist'sin.",
    context:
      "50.000 müşteri, 12 aylık veri. Churn oranı %15 (dengesiz). Özellikler: kullanım, şikayet, sözleşme, yaş.",
    task: "En uygun 3 ML modelini öner. Her biri için neden uygun, hiperparametre, dengesiz veri stratejisi.",
    rules: "Python + scikit-learn. Tablo formatı. Jargon kullan ama açıkla. Ensemble dahil et.",
    example:
      "Model: XGBoost\nNeden: Dengesiz veri + tabular data'da SOTA performans\nHiperparametre: scale_pos_weight=5.6, max_depth=6\nStrateji: SMOTE + class_weight ayarı",
  });

  const [fourDParts, setFourDParts] = useState({
    delegation: "Churn tahmini için model önerisi istiyorum. AI'a ver: Model karşılaştırma tablosu, hiperparametre önerisi, EDA kodu. Kendin yap: Veri kalitesi kontrolü, domain bilgisi, final model kararı, etik değerlendirme.",
    description: "Sen telekom sektöründe Senior Data Scientist'sin. 50K müşteri, %15 churn oranı, dengesiz veri. En uygun 3 ML modelini öner. Her biri için neden uygun, hiperparametreler, dengesiz veri stratejisi. Python + scikit-learn, tablo formatında.",
    discernment: "Çıktıyı eleştirel oku: scale_pos_weight hesabı matematiksel olarak doğru mu? Hiperparametreler makul aralıkta mı? Önerilen kütüphaneler gerçekten scikit-learn uyumlu mu? Sonuçları küçük veri alt kümesiyle test et.",
    diligence: "Doğrulama checklist: Hiperparametre değerleri dokümantasyonla uyumlu mu? scale_pos_weight hesabı doğru mu? Önerilen stratejiler küçük veri ile test edildi mi? Cross-validation ile sonuçlar doğrulandı mı?",
  });

  const [ccscr, setCcscr] = useState({
    context: "Bir startup CEO'suna sunum yapıyorsun",
    constraints: "Maksimum 300 kelime, basit dil",
    structure: "Bullet point listesi",
    control: "Profesyonel ama samimi ton",
    reliability: "Rakamları kaynaklarla destekle",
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
      name: "🔬 Data Science - Churn Analizi",
      parts: {
        role: "Sen 10 yıllık deneyimli bir Senior Data Scientist'sin. Telekom sektöründe churn analizi uzmanısın.",
        context: "50.000 müşteri, 12 aylık veri. Churn oranı %15 (dengesiz). Özellikler: kullanım, şikayet, sözleşme, yaş.",
        task: "En uygun 3 ML modelini öner. Her biri için neden uygun, hiperparametre, dengesiz veri stratejisi.",
        rules: "Python + scikit-learn. Tablo formatı. Jargon kullan ama açıkla. Ensemble dahil et.",
        example: "Model: XGBoost\nNeden: Dengesiz veri + tabular data'da SOTA performans\nHiperparametre: scale_pos_weight=5.6, max_depth=6\nStrateji: SMOTE + class_weight ayarı",
      },
    },
    {
      name: "📝 İçerik Üretimi - Blog Yazısı",
      parts: {
        role: "Sen SEO konusunda uzman bir içerik yazarısın. Teknoloji alanında 5+ yıl deneyimin var.",
        context: "Hedef kitle: Yapay zeka ile ilgilenen Türk yazılımcılar. Platform: Medium. Amaç: Organik trafik artırma.",
        task: "Transformer mimarisi hakkında 1500 kelimelik bir blog yazısı yaz. Teknik ama anlaşılır olsun.",
        rules: "H2/H3 başlıklar kullan. Her bölüm 200-300 kelime. Kod örnekleri ekle. Türkçe terimlerle İngilizce karşılıklarını birlikte ver.",
        example: "## Attention Mekanizması Nedir?\nAttention (dikkat) mekanizması, bir modelin girdi dizisindeki farklı kısımlara...\n```python\nimport torch\nattention = torch.nn.MultiheadAttention(embed_dim=512, num_heads=8)\n```",
      },
    },
    {
      name: "💼 İş Analizi - SWOT",
      parts: {
        role: "Sen McKinsey'de 15 yıl çalışmış bir strateji danışmanısın.",
        context: "Müşteri: Türk e-ticaret startup'ı, 2 yıllık, 50 çalışan, yıllık 10M TL ciro. Rakipler: Trendyol, Hepsiburada.",
        task: "Detaylı bir SWOT analizi yap ve her kategori için 3 stratejik aksiyon öner.",
        rules: "Tablo formatında sun. Her madde 1-2 cümle. Rakamlarla destekle. Önceliklendirme yap (P1/P2/P3).",
        example: "| Güçlü Yönler | Açıklama | Aksiyon |\n|---|---|---|\n| Niş pazar | Belirli segmentte %30 pazar payı | P1: Bu segmentte derinleşme stratejisi |",
      },
    },
    {
      name: "🎓 Eğitim - Ders Planı",
      parts: {
        role: "Sen 20 yıllık deneyimli bir eğitim tasarımcısısın. Bloom taksonomisine hakimsin.",
        context: "Hedef: Üniversite 3. sınıf bilgisayar mühendisliği öğrencileri. Konu: Makine Öğrenmesi. Süre: 14 hafta, haftada 3 saat.",
        task: "14 haftalık detaylı bir ders planı oluştur. Her hafta için öğrenme çıktıları, konular ve değerlendirme yöntemlerini belirle.",
        rules: "Bloom taksonomisi seviyelerini belirt. Uygulamalı ödevler ekle. Değerlendirme ağırlıklarını ver. Kaynakları listele.",
        example: "Hafta 1: Giriş ve Temel Kavramlar\nÖğrenme Çıktısı: ML, DL, AI arasındaki farkları açıklayabilir (Bloom: Anlama)\nKonular: ML tarihçesi, türleri (denetimli/denetimsiz/pekiştirmeli)\nÖdev: 3 farklı ML uygulaması araştırma raporu\nDeğerlendirme: %5",
      },
    },
    {
      name: "🔧 DevOps - CI/CD Pipeline",
      parts: {
        role: "Sen AWS Certified DevOps Engineer'sın. Kubernetes ve Terraform uzmanısın.",
        context: "Proje: Python/FastAPI microservice. Repo: GitHub. Cloud: AWS EKS. Ortamlar: dev, staging, production.",
        task: "GitHub Actions ile CI/CD pipeline tasarla. Test, build, deploy aşamalarını detaylandır.",
        rules: "YAML formatında yaz. Her stage için timeout ve retry politikası belirle. Secrets management ekle. Rollback stratejisi tanımla.",
        example: "name: CI/CD Pipeline\non:\n  push:\n    branches: [main, develop]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - name: Run tests\n        run: pytest --cov=app tests/",
      },
    },
  ];

  const buildPrompt = () => {
    if (activeFramework === "5step") {
      return `${promptParts.role}\n\nBağlam: ${promptParts.context}\n\nGörev: ${promptParts.task}\n\nKurallar: ${promptParts.rules}\n\nÖrnek:\n${promptParts.example}`;
    } else if (activeFramework === "ccscr") {
      return `Bağlam: ${ccscr.context}\nKısıtlamalar: ${ccscr.constraints}\nYapı: ${ccscr.structure}\nKontrol: ${ccscr.control}\nGüvenilirlik: ${ccscr.reliability}`;
    } else {
      return `Delegation (Görev Dağılımı):\n${fourDParts.delegation}\n\nDescription (Prompt Kalitesi):\n${fourDParts.description}\n\nDiscernment (Değerlendirme):\n${fourDParts.discernment}\n\nDiligence (Doğrulama):\n${fourDParts.diligence}`;
    }
  };

  const modelConfigs = {
    sonnet: { name: "Claude Sonnet 4", model: "claude-sonnet-4-20250514", provider: "anthropic", color: COLORS.accent, icon: "⚡", desc: "Hızlı ve dengeli" },
    haiku: { name: "Claude Haiku 3.5", model: "claude-haiku-4-5-20251001", provider: "anthropic", color: "#06b6d4", icon: "🏃", desc: "En hızlı, düşük maliyet" },
    opus: { name: "Claude Opus 4", model: "claude-opus-4-20250514", provider: "anthropic", color: COLORS.accentPurple, icon: "🧠", desc: "En güçlü" },
    gpt4o: { name: "GPT-4o", model: "gpt-4o", provider: "openai", color: "#10a37f", icon: "🟢", desc: "OpenAI en güçlü" },
    gpt4omini: { name: "GPT-4o Mini", model: "gpt-4o-mini", provider: "openai", color: "#6ee7b7", icon: "💚", desc: "OpenAI hızlı ve ucuz" },
  };

  const testPrompt = async (modelKey) => {
    const cfg = modelConfigs[modelKey];
    const key = cfg.provider === "anthropic" ? anthropicKey : openaiKey;
    if (!key) {
      setTestResults(prev => ({ ...prev, [modelKey]: { text: `❌ ${cfg.provider === "anthropic" ? "Anthropic" : "OpenAI"} API key girilmedi`, time: null } }));
      return;
    }
    setTesting(true);
    setTestResults(prev => ({ ...prev, [modelKey]: { text: "⏳ Yanıt bekleniyor...", time: null } }));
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
        Farklı prompt framework'leri ile etkili promptlar oluşturun ve test edin.
      </p>

      {/* Key Concepts */}
      <Card title="📚 Temel Kavramlar">
        {PROMPT_CONCEPTS.map((c, i) => (
          <div
            key={c.key}
            style={{
              marginBottom: i === PROMPT_CONCEPTS.length - 1 ? 0 : 14,
              paddingBottom: i === PROMPT_CONCEPTS.length - 1 ? 0 : 14,
              borderBottom:
                i === PROMPT_CONCEPTS.length - 1 ? "none" : `1px solid ${COLORS.border}`,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ color: c.color, fontWeight: 600, fontSize: 14 }}>{c.label}</span>
              <ConceptToggle
                termKey={c.key}
                expandedTerms={expandedTerms}
                onToggle={toggleTerm}
                color={c.color}
              />
            </div>
            {expandedTerms.has(c.key) && (
              <div style={{ marginTop: 8 }}>
                <InfoBox>{c.text}</InfoBox>
              </div>
            )}
          </div>
        ))}
      </Card>

      {/* Framework selector */}
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        <Button
          active={activeFramework === "5step"}
          onClick={() => setActiveFramework("5step")}
          color={COLORS.accent}
          style={{ flex: 1 }}
        >
          5 Adım Prompt Mimarisi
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
        <Card title="📐 5 Adım Prompt Mimarisi">
          {/* Template selector */}
          <div style={{ marginBottom: 20 }}>
            <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8, fontWeight: 500 }}>
              📋 Hazır Şablonlar:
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
              placeholder: "Örn: Sen deneyimli bir veri bilimcisin...",
            },
            {
              key: "context",
              label: "2. Bağlam Ver",
              color: COLORS.accentPurple,
              placeholder: "Veri seti, problem, durum...",
            },
            {
              key: "task",
              label: "3. Görevi Tanımla",
              color: COLORS.accent,
              placeholder: "Ne yapmasını istiyorsun?",
            },
            {
              key: "rules",
              label: "4. Kurallar Koy",
              color: COLORS.accentOrange,
              placeholder: "Format, dil, kısıtlamalar...",
            },
            {
              key: "example",
              label: "5. Örnek Ver (Few-shot)",
              color: COLORS.accentPink,
              placeholder: "Beklenen çıktı örneği...",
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
        <Card title="🎯 CCSCR Prompt Framework">
          {[
            {
              key: "context",
              label: "Context",
              sub: "Senaryo + Amaç + Roller",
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
              sub: "JSON? Bullet? Sayılı liste?",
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
              sub: "Kaynak + Güven seviyesi",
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
        <Card title="🔷 4D Framework">
          <InfoBox type="info">
            4D Framework, AI ile çalışırken sorumlu ve etkili kullanım için 4 adımlı bir yaklaşımdır.
          </InfoBox>
          {[
            { key: "delegation", label: "D1 — Delegation (Görev Dağılımı)", sub: "Hangi görev AI'a uygun? Hangisini kendin yapmalısın?", color: "#ef4444",
              tips: ["AI'a ver: Tekrarlayan, şablon tabanlı işler", "Kendin yap: Karar verme, etik değerlendirme, domain bilgisi"] },
            { key: "description", label: "D2 — Description (Prompt Kalitesi)", sub: "Net, detaylı talimat yaz — iyi prompt = iyi çıktı", color: "#3b82f6",
              tips: ["Rol, bağlam, görev, kural, örnek ver", "Kötü prompt: 'Model öner' → İyi prompt: Detaylı bağlam + format"] },
            { key: "discernment", label: "D3 — Discernment (Değerlendirme)", sub: "Çıktıyı eleştirel oku — körü körüne güvenme", color: "#22c55e",
              tips: ["Matematiksel hesapları doğrula", "Hiperparametrelerin makul olup olmadığını kontrol et"] },
            { key: "diligence", label: "D4 — Diligence (Sorumlu Kullanım)", sub: "Doğrula, hallüsinasyon kontrolü yap", color: "#f59e0b",
              tips: ["Doğrulama checklist oluştur", "Küçük veri ile test et, cross-validation uygula"] },
          ].map((item) => (
            <div key={item.key} style={{ marginBottom: 20 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6 }}>
                <div style={{
                  background: item.color, color: "white", padding: "4px 10px",
                  borderRadius: 6, fontSize: 12, fontWeight: 700, whiteSpace: "nowrap",
                }}>
                  {item.label.split("—")[0].trim()}
                </div>
                <div>
                  <div style={{ color: item.color, fontWeight: 600, fontSize: 14 }}>
                    {item.label.split("—")[1]?.trim()}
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
      <Card title="📋 Oluşturulan Prompt">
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
      <Card title="🧪 Prompt'u Test Et — Model Karşılaştırma">
        <InfoBox type="info">
          Aynı prompt'u farklı modellerle test edin. Her provider için ayrı API key girin.
        </InfoBox>

        {/* API Keys */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 20 }}>
          <div style={{
            background: COLORS.surfaceLight, borderRadius: 10, padding: 14,
            border: `1px solid ${anthropicKey ? COLORS.accent + "44" : COLORS.border}`,
          }}>
            <div style={{ color: COLORS.accent, fontSize: 13, fontWeight: 600, marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
              🟠 Anthropic API Key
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
            {anthropicKey && <div style={{ color: COLORS.accent, fontSize: 10, marginTop: 4 }}>✓ Key girildi</div>}
          </div>
          <div style={{
            background: COLORS.surfaceLight, borderRadius: 10, padding: 14,
            border: `1px solid ${openaiKey ? "#10a37f44" : COLORS.border}`,
          }}>
            <div style={{ color: "#10a37f", fontSize: 13, fontWeight: 600, marginBottom: 8, display: "flex", alignItems: "center", gap: 6 }}>
              🟢 OpenAI API Key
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
            {openaiKey && <div style={{ color: "#10a37f", fontSize: 10, marginTop: 4 }}>✓ Key girildi</div>}
          </div>
        </div>

        {/* Model selector - grouped by provider */}
        <div style={{ marginBottom: 16 }}>
          <div style={{ color: COLORS.textDim, fontSize: 12, marginBottom: 8 }}>Test edilecek modelleri seçin:</div>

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
            {testing ? "⏳ Test ediliyor..." : `🚀 ${activeTestModels.length} Model ile Test Et`}
          </Button>
          <Button onClick={() => setTestResults({})} color={COLORS.accentOrange}>
            🗑️ Temizle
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
                        <span style={{ color: COLORS.textMuted, fontSize: 11 }}>⏱ {result.time}s</span>
                      )}
                      {result.tokens && (
                        <span style={{ color: COLORS.textMuted, fontSize: 11 }}>📝 {result.tokens} token</span>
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
      <Card title="🔄 İterasyon Mindset">
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {[
            { label: "Prompt Ver", sub: "Output al", color: COLORS.accentBlue },
            { label: "Analiz Et", sub: "Error analysis", color: COLORS.accent },
            { label: "Güncelle", sub: "İyileştir, detaylandır", color: COLORS.accentOrange },
            { label: "Tekrar Çalıştır", sub: "Sonucu karşılaştır", color: COLORS.accentPurple },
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
                  ↓
                </div>
              )}
            </div>
          ))}
        </div>
      </Card>

      <QuizSection questions={QUIZ_DATA.prompt} />
    </div>
  );
}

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

      <QuizSection questions={QUIZ_DATA.activation} />
    </div>
  );
}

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
        <code style={{ fontFamily: "monospace", background: "transparent", color: "inherit" }}>
          {method.formula}
        </code>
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
      <WeightInitDetail />

      <QuizSection questions={QUIZ_DATA.weightinit} />
    </div>
  );
}

const WEIGHT_CURVE_DOMAIN = { xMin: -1, xMax: 1, yMin: 0, yMax: 1.15 };

const glorotLimit = (fanIn, fanOut) => Math.sqrt(6 / (fanIn + fanOut));
const heStd = (fanIn) => Math.sqrt(2 / fanIn);
const gaussianBump = (x, std) => Math.exp(-(x * x) / (2 * std * std));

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

// ============================================================
// TAB: CLAUDE KULLANIMI
// ============================================================
const CLAUDE_METHODS = [
  {
    key: "basic",
    label: "Temel Mesaj İsteği",
    color: COLORS.accentBlue,
    description:
      "Claude API'ye yapılabilecek en basit istek. Her istek en az bir model, bir max_tokens limiti ve bir messages dizisi içermelidir. Yanıt, content içinde bir blok dizisi olarak döner (genelde bir text bloğu).",
    code: `import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic(); // API key ortam değişkeninden okunur

const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  messages: [
    { role: "user", content: "Fransa'nın başkenti neresi?" },
  ],
});

console.log(response.content[0].text);`,
  },
  {
    key: "system",
    label: "System Prompt",
    color: COLORS.accentPurple,
    description:
      "Claude'a bir rol, ton veya davranış kuralı vermek için kullanılır. messages dizisinden ayrı, üst seviye bir system alanıdır — konuşma boyunca sabit kalır.",
    code: `const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  system: "Sen deneyimli bir veri bilimcisisin. " +
          "Örnekleri Python ile ver.",
  messages: [
    { role: "user", content: "JSON dosyası nasıl okunur?" },
  ],
});`,
  },
  {
    key: "multiturn",
    label: "Çok Turlu Konuşma",
    color: COLORS.accentOrange,
    description:
      "Claude API stateless'tır — sunucu hiçbir konuşmayı hatırlamaz. Her istekte, önceki tüm user/assistant mesajlarını messages dizisinde yeniden göndermeniz gerekir.",
    code: `const messages = [
  { role: "user", content: "Benim adım Ayşe." },
  { role: "assistant", content: "Merhaba Ayşe! Tanıştığımıza memnun oldum." },
  { role: "user", content: "Adım neydi?" },
];

const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  messages,
});
// API geçmişi hatırlamaz — tüm konuşmayı siz taşırsınız.`,
  },
  {
    key: "streaming",
    label: "Streaming",
    color: COLORS.accent,
    description:
      "Yanıtı tek seferde beklemek yerine, üretildikçe parça parça (token token) almanızı sağlar — sohbet arayüzlerinde 'yazıyor' hissi verir ve uzun yanıtlarda zaman aşımını önler.",
    code: `const stream = client.messages.stream({
  model: "claude-opus-5",
  max_tokens: 16000,
  messages: [{ role: "user", content: "Kısa bir hikaye anlat" }],
});

stream.on("text", (chunk) => {
  process.stdout.write(chunk); // Her parça geldikçe yazılır
});

const finalMessage = await stream.finalMessage();`,
  },
  {
    key: "tools",
    label: "Tool Use",
    color: COLORS.accentPink,
    description:
      "Claude'a kendi tanımladığınız fonksiyonları (örn. hava durumu API'si, veritabanı sorgusu) 'kullanma' yeteneği verir. Claude bir aracı çağırmak istediğinde stop_reason: 'tool_use' döner, siz fonksiyonu çalıştırıp sonucu geri gönderirsiniz.",
    code: `const tools = [{
  name: "get_weather",
  description: "Belirtilen şehir için hava durumunu getirir",
  input_schema: {
    type: "object",
    properties: { city: { type: "string" } },
    required: ["city"],
  },
}];

const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  tools,
  messages: [{ role: "user", content: "İstanbul'da hava nasıl?" }],
});

if (response.stop_reason === "tool_use") {
  // Claude aracı çağırmak istiyor — input'u çalıştırıp
  // sonucu tool_result olarak geri gönderirsiniz.
}`,
  },
  {
    key: "thinking",
    label: "Extended Thinking",
    color: COLORS.accentRed,
    description:
      "Claude'un karmaşık problemlerde yanıt vermeden önce adım adım 'düşünmesini' sağlar. effort seviyesi (low→max) ne kadar derin düşüneceğini kontrol eder.",
    code: `const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  thinking: { type: "adaptive", display: "summarized" },
  output_config: { effort: "high" }, // low | medium | high | xhigh | max
  messages: [{ role: "user", content: "Bu problemi adım adım çöz..." }],
});

for (const block of response.content) {
  if (block.type === "thinking") console.log("Düşünce:", block.thinking);
  if (block.type === "text") console.log("Yanıt:", block.text);
}`,
  },
  {
    key: "caching",
    label: "Prompt Caching",
    color: COLORS.accentBlue,
    description:
      "Sık tekrarlanan bağlamı (uzun bir sistem promptu, döküman vb.) önbelleğe alarak sonraki isteklerde o kısmı yeniden işlemeyi ~%90 ucuzlatır. cache_control, prefix (önek) eşleşmesiyle çalışır.",
    code: `const response = await client.messages.create({
  model: "claude-opus-5",
  max_tokens: 16000,
  system: [{
    type: "text",
    text: uzunDokumanMetni, // örn. 50KB'lık bağlam
    cache_control: { type: "ephemeral" },
  }],
  messages: [{ role: "user", content: "Ana noktaları özetle" }],
});

// cache_read_input_tokens > 0 ise önbellek isabet etti (~%90 ucuz)
console.log(response.usage.cache_read_input_tokens);`,
  },
];

function StreamingDemo() {
  const fullText =
    "Claude, sorunuzu aldı ve şimdi yanıtı token token üretiyor. Streaming sayesinde bu metni beklemek yerine, üretildikçe ekranda akarken görebilirsiniz.";
  const words = fullText.split(" ");
  const [shown, setShown] = useState(0);
  const [running, setRunning] = useState(false);
  const intervalRef = useRef(null);

  const start = () => {
    setShown(0);
    setRunning(true);
    intervalRef.current = setInterval(() => {
      setShown((s) => {
        if (s + 1 >= words.length) {
          clearInterval(intervalRef.current);
          setRunning(false);
          return words.length;
        }
        return s + 1;
      });
    }, 90);
  };

  useEffect(() => () => clearInterval(intervalRef.current), []);

  return (
    <div style={{ marginTop: 12 }}>
      <Button onClick={start} disabled={running} color={COLORS.accent}>
        {running ? "⏳ Akıyor..." : "▶ Streaming'i Simüle Et"}
      </Button>
      <div
        style={{
          marginTop: 10,
          background: COLORS.surfaceLight,
          border: `1px solid ${COLORS.border}`,
          borderRadius: 8,
          padding: "12px 16px",
          minHeight: 60,
          color: COLORS.text,
          fontSize: 14,
          lineHeight: 1.6,
          textAlign: "left",
        }}
      >
        {words.slice(0, shown).join(" ")}
        {running && <span style={{ color: COLORS.accent }}>▍</span>}
      </div>
    </div>
  );
}

function ClaudeUsageTab() {
  const [selectedMethod, setSelectedMethod] = useState("basic");
  const method = CLAUDE_METHODS.find((m) => m.key === selectedMethod);

  return (
    <div>
      <h2 style={{ color: COLORS.white, fontSize: 28, marginBottom: 8, fontWeight: 700 }}>
        Claude Kullanımı
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Claude API'nin en sık kullanılan temel yöntemlerini keşfedin — her biri gerçek TypeScript
        SDK kod örnekleriyle.
      </p>

      <Card title="🔧 Yöntemler">
        <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
          {CLAUDE_METHODS.map((m) => (
            <Button
              key={m.key}
              active={selectedMethod === m.key}
              color={m.color}
              onClick={() => setSelectedMethod(m.key)}
            >
              {m.label}
            </Button>
          ))}
        </div>

        <h3 style={{ color: method.color, margin: "0 0 8px 0", fontSize: 17 }}>{method.label}</h3>
        <p style={{ color: COLORS.textDim, fontSize: 14, lineHeight: 1.6, marginBottom: 12 }}>
          {method.description}
        </p>
        <pre
          style={{
            background: COLORS.bg,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 8,
            padding: 16,
            overflowX: "auto",
            margin: 0,
            textAlign: "left",
          }}
        >
          <code
            style={{
              fontFamily: "monospace",
              fontSize: 13,
              lineHeight: 1.6,
              color: COLORS.text,
              background: "transparent",
              whiteSpace: "pre",
            }}
          >
            {method.code}
          </code>
        </pre>

        {method.key === "streaming" && <StreamingDemo />}
      </Card>

      <QuizSection questions={QUIZ_DATA.claude} />
    </div>
  );
}

// ============================================================
// QUIZ SECTION (per-tab Q&A for workshop recap)
// ============================================================
const QUIZ_LEVEL_COLORS = {
  "Başlangıç": COLORS.accent,
  Orta: COLORS.accentOrange,
  Zor: COLORS.accentRed,
};

function QuizSection({ questions }) {
  const [openSet, setOpenSet] = useState(new Set());
  const toggle = (i) =>
    setOpenSet((prev) => {
      const next = new Set(prev);
      next.has(i) ? next.delete(i) : next.add(i);
      return next;
    });

  return (
    <Card title="❓ Kendinizi Test Edin">
      {questions.map((q, i) => {
        const isOpen = openSet.has(i);
        return (
          <div
            key={i}
            style={{
              marginBottom: i === questions.length - 1 ? 0 : 16,
              paddingBottom: i === questions.length - 1 ? 0 : 16,
              borderBottom:
                i === questions.length - 1 ? "none" : `1px solid ${COLORS.border}`,
            }}
          >
            <div style={{ display: "flex", alignItems: "flex-start", gap: 10, marginBottom: 8 }}>
              <Badge text={q.level} color={QUIZ_LEVEL_COLORS[q.level]} />
              <span style={{ color: COLORS.text, fontSize: 14, fontWeight: 500, lineHeight: 1.5 }}>
                {i + 1}. {q.question}
              </span>
            </div>
            <button
              onClick={() => toggle(i)}
              style={{
                background: "transparent",
                border: `1px solid ${COLORS.border}`,
                borderRadius: 6,
                color: COLORS.textMuted,
                fontSize: 12,
                padding: "4px 12px",
                cursor: "pointer",
                fontFamily: "inherit",
              }}
            >
              {isOpen ? "🙈 Cevabı Gizle" : "👁 Cevabı Göster"}
            </button>
            {isOpen && (
              <div style={{ marginTop: 8 }}>
                <InfoBox type="success">{q.answer}</InfoBox>
              </div>
            )}
          </div>
        );
      })}
    </Card>
  );
}

const QUIZ_DATA = {
  deep: [
    {
      level: "Başlangıç",
      question: "İleri yayılım (forward propagation) sırasında bir nöronun çıktısı nasıl hesaplanır?",
      answer:
        "Girdiler ilgili ağırlıklarla çarpılıp toplanır, bias eklenir (z = w1×x1 + w2×x2 + b), sonra bu değer bir aktivasyon fonksiyonundan (örn. ReLU veya Sigmoid) geçirilerek nöronun çıktısı (a) elde edilir.",
    },
    {
      level: "Başlangıç",
      question: "Öğrenme oranı (learning rate, α) çok büyük seçilirse ne olur?",
      answer:
        "Ağırlık güncellemeleri çok büyük adımlarla yapılır; model minimum noktayı 'atlayabilir', loss kararsız şekilde iniş çıkış yapabilir hatta ıraksayabilir. Çok küçük seçilirse ise öğrenme çok yavaş ilerler.",
    },
    {
      level: "Orta",
      question: "Çıktı katmanında neden softmax kullanılıyor, sigmoid değil?",
      answer:
        "Demoda 3 sınıflı bir sınıflandırma yapılıyor (çok sınıflı). Softmax, tüm sınıfların olasılıklarını birbirine bağlı şekilde hesaplayıp toplamı 1 olan bir dağılım üretir. Sigmoid her çıktıyı bağımsız 0-1 arası sıkıştırır, birbirini dışlayan çok sınıflı seçimler için uygun değildir.",
    },
    {
      level: "Orta",
      question: "Geri yayılımdaki (backpropagation) 4 adımı sırasıyla açıklayın.",
      answer:
        "1) Hata hesaplanır (tahmin - hedef, Cross-Entropy Loss ile), 2) Bu hataya göre her ağırlığın loss'a etkisi yani gradyan hesaplanır (∂L/∂w), 3) Ağırlıklar bu gradyan yönünde küçük bir adımla güncellenir (w_yeni = w_eski - α×∂L/∂w), 4) Bu döngü binlerce epoch boyunca tekrarlanır.",
    },
    {
      level: "Zor",
      question: "Demodaki ağırlık matrisinde bir hücrenin (w) işareti (pozitif/negatif) ne anlama gelir?",
      answer:
        "Pozitif ağırlık, girdinin nöronu 'uyardığını' (aktivasyonu artırdığını), negatif ağırlık ise 'baskıladığını' (aktivasyonu azalttığını) gösterir. Demoda bu, sinir ağı görselindeki bağlantı çizgilerinin rengiyle (yeşil=pozitif, kırmızı=negatif) ve kalınlığıyla (ağırlığın mutlak değeri) gösteriliyor.",
    },
  ],
  activation: [
    {
      level: "Başlangıç",
      question: "ReLU aktivasyon fonksiyonunun formülü nedir ve ne yapar?",
      answer: "f(x) = max(0, x). Negatif girdileri sıfıra sıkıştırır, pozitif girdileri olduğu gibi geçirir.",
    },
    {
      level: "Başlangıç",
      question: "Sigmoid fonksiyonunun çıktı aralığı nedir?",
      answer: "(0, 1) aralığı — bu yüzden çıktı bir olasılık gibi yorumlanabilir.",
    },
    {
      level: "Orta",
      question: "'Dying ReLU' (Ölen ReLU) problemi nedir?",
      answer:
        "Bir nöronun girdisi sürekli negatif kalırsa, ReLU çıktısı hep 0 olur ve o bölgede gradyan de sıfırdır — nöron artık hiç güncellenmez. Leaky ReLU, negatif tarafa küçük bir eğim (α) tanıyarak bu sorunu hafifletir.",
    },
    {
      level: "Orta",
      question: "Tanh, Sigmoid'e göre neden genelde tercih edilir?",
      answer:
        "Tanh'ın çıktısı (-1, 1) aralığında ve sıfır merkezlidir (zero-centered); Sigmoid'in çıktısı ise hep pozitiftir. Sıfır merkezli çıktı, bir sonraki katmandaki ağırlık güncellemelerinin daha dengeli ilerlemesini sağlayarak öğrenmeyi kolaylaştırır.",
    },
    {
      level: "Zor",
      question: "Softmax fonksiyonu neden 'büyük değerlere duyarlıdır' ve bu pratikte nasıl çözülür?",
      answer:
        "Softmax üstel (eˣ) fonksiyon kullandığı için büyük girdi değerlerinde sonuç çok büyük sayılara (taşmaya) yol açabilir. Pratikte, hesaplamadan önce tüm değerlerden en büyük değer çıkarılır (max çıkarma tekniği) — matematiksel sonucu değiştirmeden sayısal kararlılık sağlanır (Transformer sekmesindeki softmax hesaplamasında da bu teknik kullanılıyor).",
    },
  ],
  weightinit: [
    {
      level: "Başlangıç",
      question: "Tüm ağırlıkları sıfırla başlatmak (Zero Initialization) neden sorunludur?",
      answer:
        "Aynı katmandaki tüm nöronlar özdeş gradyan alır ve eğitim boyunca birbirinden hiç ayrışamaz — yani simetri kırılmaz. Katmandaki tüm nöronlar aynı şeyi öğrenir, ağın kapasitesi boşa gider.",
    },
    {
      level: "Başlangıç",
      question: "Xavier/Glorot başlatma hangi aktivasyon fonksiyonlarıyla kullanılmak üzere tasarlanmıştır?",
      answer: "Sigmoid ve Tanh gibi simetrik, doygun (saturating) aktivasyon fonksiyonlarıyla kullanılmak üzere tasarlanmıştır.",
    },
    {
      level: "Orta",
      question: "Kaiming/He başlatma neden sadece fan_in kullanır ve varyansı neden 2 ile çarpar?",
      answer:
        "ReLU, negatif girdileri sıfırlayarak nöronların yaklaşık yarısını 'kapattığı' için etkin varyansı yarıya düşürür. He başlatma, Var(W) = 2/fan_in formülüyle bu kaybı '2 ile çarparak' telafi eder ve ReLU tabanlı derin ağlarda daha kararlı gradyan akışı sağlar.",
    },
    {
      level: "Orta",
      question: "Random Initialization (naif, W ~ N(0,1)) yönteminde derin ağlarda ne gibi bir risk vardır?",
      answer:
        "Katman boyutu (fan_in/fan_out) dikkate alınmadığı için, ileri/geri yayılımda değerler katman katman büyüyerek patlayabilir (exploding gradient) ya da küçülerek kaybolabilir (vanishing gradient).",
    },
    {
      level: "Zor",
      question: "fan_in=128, fan_out=64 için Xavier/Glorot uniform limiti nasıl hesaplanır?",
      answer:
        "limit = √(6/(fan_in+fan_out)) = √(6/192) ≈ 0.177. Ağırlıklar W ~ U(-0.177, 0.177) aralığından örneklenir. (Normal dağılım versiyonunda std = √(2/192) ≈ 0.102 kullanılır.)",
    },
  ],
  transformer: [
    {
      level: "Başlangıç",
      question: "Transformer pipeline'ındaki 6 aşamayı sırasıyla sayın.",
      answer:
        "1) Tokenization, 2) Embedding, 3) Positional Encoding, 4) Multi-Head Self-Attention, 5) Feed-Forward Network, 6) Output (sonraki token tahmini).",
    },
    {
      level: "Başlangıç",
      question: "Positional Encoding neden gereklidir?",
      answer:
        "Self-attention, token'ların cümledeki sırasını doğrudan bilmez — tüm token'lara aynı anda bakar. Bu yüzden her token vektörüne, konumunu belirten bir sinyal (positional encoding) eklenir.",
    },
    {
      level: "Orta",
      question: "Attention formülünde √dₖ'ya bölme (ölçekleme) işlemi neden yapılır?",
      answer:
        "Büyük skor değerleri, softmax'ın bir token'a neredeyse tüm dikkati vermesine (aşırı keskin bir dağılıma) yol açar ve gradyanlar kararsızlaşır. √dₖ'ya bölmek skorları makul bir aralıkta tutarak daha dengeli bir attention dağılımı sağlar.",
    },
    {
      level: "Orta",
      question: "Multi-Head Attention'da her head birbirinden nasıl farklıdır?",
      answer:
        "Her head'in kendi ayrı Q/K/V ağırlık matrisleri vardır; bu sayede her head girdiye farklı bir 'gözlükle' bakar ve farklı bir ilişki türüne uzmanlaşabilir. Sonunda tüm head'lerin çıktıları birleştirilir.",
    },
    {
      level: "Zor",
      question: "Demodaki embedding hesaplaması ile gerçek bir modeldeki embedding arasındaki temel fark nedir?",
      answer:
        "Demodaki embedding, karakter kodlarından türetilen bir seed değeriyle deterministik bir sin/cos formülü kullanır — sadece aynı kelimenin hep aynı vektöre gitmesi için tasarlanmış bir gösterim aracıdır. Gerçek bir modelde embedding değerleri, eğitim sırasında öğrenilen serbest parametrelerdir; bir formülle hesaplanmaz.",
    },
  ],
  tokenization: [
    {
      level: "Başlangıç",
      question: "Word-level ve character-level tokenization arasındaki temel fark nedir?",
      answer:
        "Word-level tokenization metni kelimelere böler; character-level ise her karakteri ayrı bir token yapar. Karakter bazlı yöntem çok daha fazla token üretir ama hiçbir zaman bilinmeyen kelime (out-of-vocabulary) sorunu yaşamaz.",
    },
    {
      level: "Başlangıç",
      question: "GPT modelleri hangi tokenizer algoritmasını kullanır?",
      answer: "BPE (Byte Pair Encoding) — en sık geçen karakter/alt-kelime çiftlerini adım adım birleştirerek bir alt-kelime sözlüğü oluşturur.",
    },
    {
      level: "Orta",
      question: "WordPiece tokenizer'da '##' işareti ne anlama gelir?",
      answer:
        "'##' bir kelimenin devamı olan bir alt-parçayı işaret eder — o token, önceki token'a bitişik okunmalıdır. Örn: 'oynuyorum' → ['oy', '##nu', '##yorum'].",
    },
    {
      level: "Orta",
      question: "SentencePiece'i diğer yöntemlerden ayıran temel özellik nedir?",
      answer:
        "Dil bağımsız çalışır ve boşlukları da (▁ sembolüyle) bir token gibi ele alır — bu sayede Türkçe, Çince, Japonca gibi diller için önceden kelime ayırma gerektirmez. T5, ALBERT ve XLNet gibi modellerde kullanılır.",
    },
    {
      level: "Zor",
      question:
        "Demodaki self-attention örneğinde 'Kedi süt içti çünkü o çok susadı' cümlesinde 'o' kelimesine tıklandığında ne beklenir ve bunun önemi nedir?",
      answer:
        "'o' seçildiğinde attention ağırlıklarının en yüksek payını 'Kedi' token'ına vermesi beklenir çünkü 'o' anlamsal olarak 'Kedi'ye atıfta bulunuyor (coreference). Bu, self-attention'ın uzak ama anlamsal olarak ilişkili kelimelere doğrudan bağlantı kurabildiğini gösterir.",
    },
  ],
  llm: [
    {
      level: "Başlangıç",
      question: "Pre-training aşamasında model hangi görevle eğitilir ve etiketli veriye ihtiyaç var mıdır?",
      answer:
        "'Sonraki kelimeyi tahmin et' görevi ile eğitilir (self-supervised / öz-denetimli öğrenme). Etiketli veriye gerek yoktur — büyük miktarda ham metin yeterlidir.",
    },
    {
      level: "Başlangıç",
      question: "Fine-tuning, pre-training'den nasıl farklıdır?",
      answer:
        "Fine-tuning, önceden eğitilmiş temel modelin, daha küçük ve etiketli bir veri setiyle belirli bir göreve (soru-cevap, özetleme vb.) özelleştirilmesidir — denetimli öğrenme kullanır ve çok daha az veri/hesaplama gerektirir.",
    },
    {
      level: "Orta",
      question: "RLHF sürecindeki 4 adımı sırasıyla açıklayın.",
      answer:
        "1) Model aynı girdi için birden fazla yanıt üretir, 2) İnsan değerlendiriciler bu yanıtları sıralar, 3) Bu sıralamalarla bir ödül modeli (reward model) eğitilir, 4) PPO algoritmasıyla asıl model, ödül modelinin yüksek puan verdiği yanıtları üretecek şekilde güncellenir.",
    },
    {
      level: "Orta",
      question: "Demodaki LLM değerlendirme kriterlerinden ikisini örnek verin; neden 'tek bir en iyi model' yoktur?",
      answer:
        "Örnekler: Maliyet, Gizlilik, Performans, Bağlam Uzunluğu, Hız. Örneğin LLaMA 3 gizlilik ve maliyette güçlüdür ama performansta GPT-4o/Claude 3.5 kadar yüksek puan almaz — seçim, hangi kriterin o kullanım senaryosunda öncelikli olduğuna bağlıdır.",
    },
    {
      level: "Zor",
      question: "RLHF'deki ödül formülü r = R(x,y) - β×KL[π_θ‖π_ref]'teki KL terimi neden var?",
      answer:
        "KL terimi, güncellenen modelin politikasının orijinal referans modelden çok fazla uzaklaşmasını cezalandırır. Bu terim olmasaydı model, ödül modelini 'kandırmak' için tutarsız ama yüksek ödül alan çıktılar üretmeye başlayabilirdi (reward hacking) — KL cezası dil kalitesini koruyarak ölçülü bir iyileşme sağlar.",
    },
  ],
  prompt: [
    {
      level: "Başlangıç",
      question: "5 Adım Prompt Mimarisi'ndeki adımları sayın.",
      answer: "1) Rol Ver, 2) Bağlam Ver, 3) Görevi Tanımla, 4) Kurallar Koy, 5) Örnek Ver (Few-shot).",
    },
    {
      level: "Başlangıç",
      question: "Few-shot prompting nedir?",
      answer:
        "Modele, ne tür bir çıktı beklendiğini göstermek için prompt içine bir veya birkaç örnek (input-output çifti) eklemektir — '5 Adım Prompt Mimarisi'nde 'Örnek Ver' adımına karşılık gelir.",
    },
    {
      level: "Orta",
      question: "4D Framework'teki 'Discernment' (D3) adımı ne anlama gelir?",
      answer:
        "Modelin ürettiği çıktıyı körü körüne kabul etmek yerine eleştirel bir gözle değerlendirmektir — örneğin matematiksel hesapları veya önerilen hiperparametrelerin makul olup olmadığını kontrol etmek. LLM'ler kendinden emin ama yanlış cevaplar üretebildiği için önemlidir.",
    },
    {
      level: "Orta",
      question: "CCSCR framework'ündeki 'Structure' bileşeni neyi belirler?",
      answer: "Çıktının hangi formatta gelmesi gerektiğini belirler — örneğin JSON mu, madde işaretli liste mi, yoksa numaralı bir liste mi olacağı.",
    },
    {
      level: "Zor",
      question: "'İterasyon Mindset' neden önemli bir prompt engineering pratiğidir?",
      answer:
        "İlk yazılan prompt genelde en iyi sonucu vermez; prompt engineering tek seferlik bir yazma işi değil, çıktıyı değerlendirip eksiklikleri tespit ederek promptu adım adım iyileştirmeyi gerektiren yinelemeli bir süreçtir. Bu zihniyet, 'tek denemede mükemmel prompt' beklentisinden uzaklaşmayı sağlar.",
    },
  ],
  claude: [
    {
      level: "Başlangıç",
      question: "Bir Claude API isteğinde hangi üç alan neredeyse her zaman zorunludur?",
      answer: "model (hangi Claude modeli), max_tokens (üretilecek maksimum token sayısı) ve messages (konuşma dizisi).",
    },
    {
      level: "Başlangıç",
      question: "system alanı ne için kullanılır?",
      answer:
        "Claude'a bir rol, ton veya davranış kuralı vermek için kullanılır (örn. 'Sen deneyimli bir veri bilimcisisin'). messages dizisinden ayrı, üst seviyede tanımlanır ve konuşma boyunca sabit kalır.",
    },
    {
      level: "Orta",
      question: "Claude API'nin 'stateless' olması ne anlama gelir ve çok turlu bir konuşmayı nasıl etkiler?",
      answer:
        "Sunucu hiçbir önceki konuşmayı hatırlamaz — her istek bağımsızdır. Çok turlu bir sohbet sürdürmek için, önceki tüm user/assistant mesajlarını her seferinde messages dizisinde yeniden göndermeniz gerekir.",
    },
    {
      level: "Orta",
      question: "Tool Use akışında stop_reason: 'tool_use' geldiğinde geliştiricinin yapması gereken nedir?",
      answer:
        "Claude'un çağırmak istediği aracın adını ve girdisini okuyup o fonksiyonu kendi tarafında çalıştırmak, sonucu bir tool_result bloğu olarak yeni bir istekte Claude'a geri göndermektir — Claude bu sonucu görüp yanıtına devam eder.",
    },
    {
      level: "Zor",
      question: "Prompt Caching'in 'prefix match' olarak çalışması ne anlama gelir ve bu ne gerektirir?",
      answer:
        "cache_control ile işaretlenen blok, konuşmanın o noktaya kadarki tüm önekini önbelleğe alır; ama önekteki tek bir byte bile değişirse önbellek eşleşmesi bozulur. Bu yüzden sabit içerikler (sistem promptu, araç tanımları) başa, değişken içerikler (kullanıcı sorusu gibi) sona konmalıdır.",
    },
  ],
};

// ============================================================
// MAIN APP
// ============================================================
const tabs = [
  { key: "deep", label: "Derin Öğrenme", icon: "🧠", component: DeepLearningTab },
  { key: "activation", label: "Aktivasyon Fonksiyonları", icon: "📈", component: ActivationFunctionsTab },
  { key: "weightinit", label: "Ağırlık Başlatma", icon: "🎯", component: WeightInitTab },
  { key: "transformer", label: "Transformer", icon: "⚡", component: TransformerTab },
  { key: "tokenization", label: "Tokenization", icon: "✂️", component: TokenizationTab },
  { key: "llm", label: "LLM", icon: "🤖", component: LLMTab },
  { key: "prompt", label: "Prompt", icon: "📝", component: PromptTab },
  { key: "claude", label: "Claude Kullanımı", icon: "💬", component: ClaudeUsageTab },
  { key: "face", label: "Yüz Analizi", icon: "📸", component: FaceAnalysisTab },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("deep");
  const [theme, setTheme] = useState(
    () => localStorage.getItem("wc-theme") || "dark"
  );
  // Mutates the shared COLORS object's accent hex values in place, synchronously
  // during render, so every descendant reads theme-correct colors this same pass.
  applyColorTheme(theme);
  const ActiveComponent = tabs.find((t) => t.key === activeTab)?.component || DeepLearningTab;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("wc-theme", theme);
  }, [theme]);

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
        <div style={{ maxWidth: 1200, margin: "0 auto" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: 14,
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
              🧬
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
                İnteraktif Öğrenme Platformu
              </p>
            </div>
          </div>

          <button
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title={theme === "dark" ? "Açık temaya geç" : "Koyu temaya geç"}
            style={{
              width: 36,
              height: 36,
              borderRadius: 8,
              border: `1px solid ${COLORS.border}`,
              background: "transparent",
              color: COLORS.textMuted,
              cursor: "pointer",
              fontSize: 16,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              marginLeft: 12,
              flexShrink: 0,
            }}
          >
            {theme === "dark" ? "☀️" : "🌙"}
          </button>
        </div>

        {/* Tab navigation */}
        <nav style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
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
