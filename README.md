# 🧬 Generative AI Workshop

Üretken yapay zeka (Generative AI) kavramlarını görselleştirip interaktif olarak
keşfetmeyi sağlayan, Türkçe içerikli bir öğrenme platformu. Derin öğrenmenin
temellerinden transformer mimarisine, tokenization'dan prompt engineering'e ve
tarayıcıda çalışan gerçek bir yüz analizi modeline kadar altı farklı sekmede
kavramları canlı, düzenlenebilir demolarla anlatır.

## ✨ Özellikler

| Sekme | İçerik |
| --- | --- |
| 🧠 **Derin Öğrenme** | Forward/backward propagation'ı canlı ağırlık matrisi, aktivasyon fonksiyonu (ReLU/Sigmoid) ve loss grafiğiyle adım adım keşfedin. |
| ⚡ **Transformer** | Tokenization → embedding → positional encoding → multi-head self-attention → feed-forward → output pipeline'ını, tıklanabilir attention heatmap ve softmax hesaplama detaylarıyla inceleyin. |
| ✂️ **Tokenization** | Word/character/subword/sentence tokenization yöntemlerini karşılaştırın; BPE, WordPiece, SentencePiece, Unigram LM gibi gerçek tokenizer algoritmalarını adım adım örneklerle görün. |
| 🤖 **LLM Mimarisi & Değerlendirme** | Pre-training, fine-tuning ve model değerlendirme aşamalarını; farklı kriterlere (maliyet, hız, kalite) göre model karşılaştırmalarını keşfedin. |
| 📝 **Prompt Engineering** | Farklı prompt tekniklerini ve şablonlarını deneyimleyin. |
| 📸 **Yüz Analizi** | Yüklediğiniz bir fotoğraftan, tamamen tarayıcıda (client-side) çalışan bir ML modeliyle yaş, cinsiyet ve duygu (emotion) tahmini yapın — veri hiçbir sunucuya gönderilmez. |

## 🛠️ Teknoloji Yığını

- **React 19** + **Vite** — arayüz ve geliştirme ortamı
- **face-api.js** (TensorFlow.js tabanlı) — tarayıcıda çalışan yüz tespiti, yaş/cinsiyet
  ve duygu tahmini
- Saf CSS-in-JS (inline style) ile tasarlanmış koyu tema arayüz

## 🚀 Başlarken

```bash
# Bağımlılıkları kur
npm install

# Geliştirme sunucusunu başlat
npm run dev

# Prodüksiyon derlemesi al
npm run build

# Derlemeyi önizle
npm run preview

# Lint kontrolü
npm run lint
```

## 📁 Proje Yapısı

```
src/
├── main.jsx                     # Uygulama giriş noktası
├── generative-ai-workshop.jsx   # Ana uygulama: sekme yönetimi + ilk 5 sekme
├── face-analysis-tab.jsx        # Yüz Analizi sekmesi (face-api.js entegrasyonu)
├── shared-ui.jsx                # Paylaşılan bileşenler (Card, Button, Slider, Badge, InfoBox)
├── colors.js                    # Ortak renk paleti
└── index.css / App.css          # Global stiller

public/models/                   # face-api.js için önceden eğitilmiş model ağırlıkları
docs/superpowers/specs/          # Özellik tasarım dokümanları
```

## 📸 Yüz Analizi Modeli Hakkında

`public/models/` altındaki model ağırlıkları (`tiny_face_detector`,
`face_landmark_68_tiny`, `age_gender_model`, `face_expression_model`) repoya
dahil edilmiştir; bu sayede proje ek bir indirme adımı gerektirmeden, tamamen
offline çalışabilir durumdadır. Detaylı tasarım kararları için
[`docs/superpowers/specs/2026-07-02-face-analysis-tab-design.md`](docs/superpowers/specs/2026-07-02-face-analysis-tab-design.md)
dosyasına bakabilirsiniz.
