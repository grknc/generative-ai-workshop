import { useCallback, useRef, useState } from "react";
import * as faceapi from "face-api.js";
import { COLORS } from "./colors";
import { Card, Button, Badge, InfoBox } from "./shared-ui";

const MODEL_URL = "/models";
const MAX_DISPLAY_WIDTH = 640;

const GENDER_LABELS = { male: "Erkek", female: "Kadın" };

const EMOTION_LABELS = {
  neutral: "Nötr",
  happy: "Mutlu",
  sad: "Üzgün",
  angry: "Kızgın",
  fearful: "Korkmuş",
  disgusted: "İğrenmiş",
  surprised: "Şaşkın",
};

const EMOTION_COLORS = {
  neutral: COLORS.textMuted,
  happy: COLORS.accent,
  sad: COLORS.accentBlue,
  angry: COLORS.accentRed,
  fearful: COLORS.accentPurple,
  disgusted: COLORS.accentOrange,
  surprised: COLORS.accentPink,
};

let modelsLoadPromise = null;
function ensureModelsLoaded() {
  if (!modelsLoadPromise) {
    modelsLoadPromise = Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
      faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URL),
      faceapi.nets.ageGenderNet.loadFromUri(MODEL_URL),
      faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
    ]).catch((err) => {
      modelsLoadPromise = null;
      throw err;
    });
  }
  return modelsLoadPromise;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Fotoğraf yüklenemedi"));
    img.src = src;
  });
}

export default function FaceAnalysisTab() {
  const [imageUrl, setImageUrl] = useState(null);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const resetForNewImage = () => {
    setResults(null);
    setError(null);
  };

  const handleFileChange = useCallback((e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Lütfen bir resim dosyası seçin (JPG, PNG, vb.)");
      return;
    }
    resetForNewImage();
    const url = URL.createObjectURL(file);
    setImageUrl(url);
  }, []);

  const handleAnalyze = useCallback(async () => {
    if (!imageUrl) return;
    setError(null);
    setResults(null);
    try {
      if (!faceapi.nets.tinyFaceDetector.params) {
        setModelsLoading(true);
        await ensureModelsLoaded();
        setModelsLoading(false);
      }

      setAnalyzing(true);
      const img = await loadImage(imageUrl);

      const detections = await faceapi
        .detectAllFaces(
          img,
          new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.3 })
        )
        .withFaceLandmarks(true)
        .withAgeAndGender()
        .withFaceExpressions();

      const scale = Math.min(1, MAX_DISPLAY_WIDTH / img.naturalWidth);
      const canvas = canvasRef.current;
      canvas.width = img.naturalWidth * scale;
      canvas.height = img.naturalHeight * scale;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      detections.forEach((det) => {
        const { x, y, width, height } = det.detection.box;
        const bx = x * scale;
        const by = y * scale;
        const bw = width * scale;
        const bh = height * scale;
        const topEmotion = det.expressions.asSortedArray()[0];

        ctx.strokeStyle = COLORS.accent;
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, bw, bh);

        const label = `${Math.round(det.age)} yaş · ${GENDER_LABELS[det.gender]} (%${Math.round(
          det.genderProbability * 100
        )}) · ${EMOTION_LABELS[topEmotion.expression]}`;
        ctx.font = "600 12px 'DM Sans', sans-serif";
        const textWidth = ctx.measureText(label).width;
        const labelY = by + bh + 4;
        ctx.fillStyle = COLORS.accent;
        ctx.fillRect(bx, labelY, textWidth + 12, 20);
        // Canvas can't resolve CSS custom properties, so this is a fixed
        // dark color (not theme-aware) for contrast against the accent chip.
        ctx.fillStyle = "#0a0e17";
        ctx.fillText(label, bx + 6, labelY + 14);
      });

      setResults(detections);
    } catch (err) {
      setError(err.message || "Analiz sırasında bir hata oluştu");
    } finally {
      setModelsLoading(false);
      setAnalyzing(false);
    }
  }, [imageUrl]);

  const busy = modelsLoading || analyzing;

  return (
    <div>
      <h2 style={{ color: COLORS.white, fontSize: 28, marginBottom: 8, fontWeight: 700 }}>
        Yüz Analizi — Yaş / Cinsiyet / Duygu
      </h2>
      <p style={{ color: COLORS.textDim, marginBottom: 24, lineHeight: 1.6 }}>
        Bir fotoğraf yükleyin; tarayıcınızda çalışan bir yapay zeka modeli fotoğraftaki yüzleri
        tespit edip yaş, cinsiyet ve duygu tahmini yapar. Fotoğraf hiçbir sunucuya gönderilmez.
      </p>

      <Card title="📤 Fotoğraf Yükle">
        <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            style={{ color: COLORS.textDim, fontSize: 13 }}
          />
          <Button onClick={handleAnalyze} active disabled={!imageUrl || busy}>
            {modelsLoading ? "Modeller yükleniyor…" : analyzing ? "Analiz ediliyor…" : "▶ Analiz Et"}
          </Button>
        </div>

        {error && (
          <div style={{ marginTop: 12 }}>
            <InfoBox type="warning">{error}</InfoBox>
          </div>
        )}

        {imageUrl && (
          <div style={{ marginTop: 20, maxWidth: MAX_DISPLAY_WIDTH }}>
            <canvas
              ref={canvasRef}
              style={{
                width: "100%",
                height: "auto",
                borderRadius: 8,
                display: results ? "block" : "none",
              }}
            />
            {!results && (
              <img
                src={imageUrl}
                alt="Yüklenen fotoğraf"
                style={{ width: "100%", height: "auto", borderRadius: 8, display: "block" }}
              />
            )}
          </div>
        )}

        {results && results.length === 0 && (
          <div style={{ marginTop: 12 }}>
            <InfoBox type="info">Fotoğrafta yüz tespit edilemedi. Başka bir fotoğraf deneyin.</InfoBox>
          </div>
        )}
      </Card>

      {results && results.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
          {results.map((det, i) => {
            const sortedEmotions = det.expressions.asSortedArray();
            return (
              <Card key={i} title={`🙂 Yüz ${i + 1}`}>
                <div style={{ display: "flex", gap: 20, marginBottom: 16 }}>
                  <div style={{ textAlign: "center" }}>
                    <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Yaş</div>
                    <div style={{ color: COLORS.accent, fontSize: 24, fontWeight: 700 }}>
                      {Math.round(det.age)}
                    </div>
                  </div>
                  <div style={{ textAlign: "center" }}>
                    <div style={{ color: COLORS.textMuted, fontSize: 11 }}>Cinsiyet</div>
                    <div style={{ color: COLORS.accentBlue, fontSize: 24, fontWeight: 700 }}>
                      {GENDER_LABELS[det.gender]}
                    </div>
                    <Badge text={`%${(det.genderProbability * 100).toFixed(0)} güven`} color={COLORS.accentBlue} />
                  </div>
                </div>

                <div style={{ color: COLORS.textDim, fontSize: 13, marginBottom: 8 }}>
                  Duygu Dağılımı:
                </div>
                {sortedEmotions.map(({ expression, probability }) => (
                  <div key={expression} style={{ marginBottom: 8 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                      <span style={{ color: COLORS.text, fontSize: 12 }}>
                        {EMOTION_LABELS[expression]}
                      </span>
                      <span style={{ color: EMOTION_COLORS[expression], fontSize: 12, fontWeight: 600 }}>
                        {(probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div style={{ width: "100%", height: 6, background: COLORS.bg, borderRadius: 3, overflow: "hidden" }}>
                      <div
                        style={{
                          width: `${probability * 100}%`,
                          height: "100%",
                          background: EMOTION_COLORS[expression],
                          borderRadius: 3,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
