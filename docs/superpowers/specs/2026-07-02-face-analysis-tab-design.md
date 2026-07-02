# Yüz Analizi Sekmesi (Age / Gender / Emotion Detection) — Design

## Amaç

"Generative AI Workshop" uygulamasına, kullanıcının yüklediği bir fotoğraftan gerçek zamanlı
olarak yaş, cinsiyet ve duygu (emotion) tahmini yapan yeni bir sekme eklemek. Diğer sekmelerin
aksine (simüle/eğitici veri), bu sekme tarayıcıda çalışan gerçek bir ML modeli kullanır.

## Kapsam

- Yeni sekme: "Yüz Analizi" (📸), mevcut 5 sekmenin (Derin Öğrenme, Transformer, Tokenization,
  LLM, Prompt) yanına 6. sekme olarak eklenir.
- Girdi yalnızca **dosya yükleme** ile alınır (webcam desteği kapsam dışı).
- Fotoğraftaki **tüm yüzler** tespit edilir; her biri için ayrı ayrı yaş, cinsiyet ve duygu
  gösterilir.
- Model tamamen **client-side** çalışır, sunucuya veri gönderilmez.

## Teknoloji Seçimi

`face-api.js` (TensorFlow.js tabanlı) kullanılacak. Gerekçe: tek pakette yüz tespiti + yaş/cinsiyet
tahmini + 7 kategorili duygu sınıflandırması birlikte geliyor, iyi dokümante, tarayıcıda sorunsuz
çalışıyor. Alternatifler (MediaPipe Face Landmarker, ham TensorFlow.js + ayrı ONNX modelleri) daha
fazla entegrasyon işi gerektirdiği ve hazır yaş/cinsiyet/duygu modeli sunmadığı için elendi.

## Model Dosyaları

Kullanılacak modeller:
- `tiny_face_detector` — yüz tespiti
- `face_landmark_68_tiny` — yaş/cinsiyet tahmini için gereken hizalama
- `age_gender_model` — yaş ve cinsiyet tahmini
- `face_expression_model` — 7 duygu kategorisi (mutlu, üzgün, kızgın, şaşkın, korkmuş, iğrenmiş, nötr)

Ağırlık dosyaları `public/models/` altına indirilip **git'e commitlenecek** (repo boyutu birkaç MB
artar ama proje tamamen offline ve tek adımda çalışır durumda kalır).

## Dosya Yapısı

- `src/face-analysis-tab.jsx` — yeni, kendi kendine yeten sekme component'i (diğer tab
  component'leri gibi).
- `src/generative-ai-workshop.jsx`:
  - `COLORS`, `Card`, `Button`, `Badge`, `InfoBox` gibi paylaşılan öğeler `export` edilir (görsel
    tutarlılık için yeni dosyadan import edilecek).
  - `tabs` dizisine yeni giriş eklenir: `{ key: "face", label: "Yüz Analizi", icon: "📸",
    component: FaceAnalysisTab }`.
- `package.json` — `face-api.js` bağımlılığı eklenir.

## Kullanıcı Akışı

1. Kullanıcı "Fotoğraf Seç" ile bir dosya yükler → `<img>` ile önizleme gösterilir.
2. "Analiz Et" butonuna basar.
3. İlk kullanımda modeller `faceapi.nets.*.loadFromUri('/models')` ile yüklenir (yükleniyor
   göstergesi gösterilir); sonraki analizlerde tekrar yüklenmez.
4. `faceapi.detectAllFaces(img, new TinyFaceDetectorOptions())
     .withFaceLandmarks(true).withAgeAndGender().withFaceExpressions()` çalıştırılır.
5. Resmin üstüne bindirilmiş bir `<canvas>` üzerine her yüz için sınırlayıcı kutu çizilir; kutunun
   altına kısa etiket (yaş, cinsiyet + güven yüzdesi, baskın duygu) yazılır.
6. Resmin altında, tespit edilen her yüz için ayrı bir kart: yaş, cinsiyet (güven yüzdesiyle) ve
   7 duygu kategorisinin yüzdelik dağılımı bar grafik olarak (mevcut `TransformerTab`'daki
   attention barlarıyla aynı görsel dil).

## Durum Yönetimi / Hata Durumları

- **Model yükleniyor**: spinner + "Modeller yükleniyor…" mesajı (yalnızca ilk analizde).
- **Analiz ediliyor**: spinner.
- **Yüz bulunamadı**: bilgilendirici kutu ("Fotoğrafta yüz tespit edilemedi").
- **Model yükleme hatası** (örn. dosyalar eksik/bozuk): hata kutusu.
- **Geçersiz dosya tipi**: sadece resim dosyaları (`image/*`) kabul edilir, `accept` ile ve seçim
  sonrası tip kontrolüyle engellenir.

## Test Planı (Manuel UAT)

- Tek yüzlü net bir fotoğrafla yükleme → yaş/cinsiyet/duygu makul mü kontrol edilir.
- Birden fazla yüzlü fotoğrafla yükleme → her yüz ayrı ayrı tespit ediliyor mu kontrol edilir.
- Yüzsüz bir fotoğrafla (örn. manzara) yükleme → "yüz bulunamadı" mesajı doğru gösteriliyor mu.
- Sekmeler arası geçiş → diğer sekmelerin state'i bozulmuyor mu (her tab bağımsız state'e sahip
  olduğu için sorun beklenmiyor).
