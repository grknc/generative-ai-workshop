# Aktivasyon Fonksiyonları Sekmesi — Tasarım

## Amaç

Atölye katılımcılarına derin öğrenmede kullanılan temel aktivasyon fonksiyonlarını
(Linear, Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax) interaktif grafikler ve
animasyonlar üzerinden anlatan yeni bir sekme eklemek.

## Konum

`src/generative-ai-workshop.jsx` içindeki `tabs` dizisine yeni bir giriş eklenir,
`"deep"` (Derin Öğrenme) girişinden hemen sonra:

```js
{ key: "activation", label: "Aktivasyon Fonksiyonları", icon: "📈", component: ActivationFunctionsTab }
```

Yeni bileşen `ActivationFunctionsTab`, dosyanın mevcut tab bileşenleri
(`DeepLearningTab`, `TransformerTab`, ...) ile aynı dosyada, aynı konvansiyonlarla
tanımlanır: `Card`, `Button`, `Slider`, `Badge`, `InfoBox` (`./shared-ui`) ve
`COLORS` (`./colors`) yeniden kullanılır.

## Yardımcı Fonksiyonlar

Dosyanın üst kısmındaki mevcut `sigmoid` / `relu` / `softmax` bloğuna eklenir:

```js
const linear = (x) => x;
const tanhFn = (x) => Math.tanh(x);
const leakyRelu = (x, alpha = 0.1) => (x >= 0 ? x : alpha * x);
```

(`tanh` yerine `tanhFn` adı kullanılır çünkü `Math.tanh` zaten yerleşik; isim
çakışmasını önlemek için.)

## Bölüm 1 — Karşılaştırma Grafiği (Card: "📊 Fonksiyonları Karşılaştır")

- Tek bir SVG grafik, x ∈ [-5, 5], y ∈ [-5, 5], eksenler ve grid çizgileriyle.
- Linear, Sigmoid, Tanh, ReLU, Leaky ReLU (alpha=0.1 sabit) eğrileri üst üste
  çizilir. Softmax vektör aldığı için bu grafikte **yer almaz** — kartın
  altında kısa bir not ile Bölüm 2'ye yönlendirilir.
- Her fonksiyon için renkli aç/kapa `Button` (mevcut `Button`'un `active`/`color`
  prop'larıyla), varsayılan olarak hepsi açık.
- Renk eşlemesi: Linear→`accentBlue`, Sigmoid→`accent`, Tanh→`accentPurple`,
  ReLU→`accentOrange`, Leaky ReLU→`accentPink`.
- Eğri çizimi: her fonksiyon için x aralığını ince adımlarla (örn. 0.1) örnekleyip
  SVG `polyline`/`path` üretilir (matematik koordinat → piksel koordinat
  dönüşümü için basit bir yardımcı fonksiyon).

## Bölüm 2 — Detaylı İnceleme (Card: "🔍 Detaylı İnceleme")

- 6 fonksiyon için seçim `Button` grubu: Linear, Sigmoid, Tanh, ReLU,
  Leaky ReLU, Softmax.
- **Skaler fonksiyonlar (ilk 5 seçenek):**
  - SVG eğri (Bölüm 1'deki çizim mantığı yeniden kullanılır, tek renk = seçili
    fonksiyonun rengi).
  - Kaydırılabilir x `Slider` (aralık -5..5).
  - Eğri üzerinde x'e karşılık gelen noktada bir `<circle>`; konumu CSS
    `transition` (`cx`/`cy` üzerinde kısa süreli geçiş) ile yumuşak şekilde
    hareket eder.
  - Canlı gösterilen f(x) değeri (metin).
  - Leaky ReLU seçiliyken ek bir alpha `Slider` (0.01–0.3) belirir; eğri ve
    nokta canlı güncellenir.
- **Softmax seçiliyken:**
  - 4 adet logit `Slider` (z₁..z₄, aralık örn. -5..5).
  - Yanında olasılık çubukları: her biri `width` üzerinde CSS `transition`
    ile animasyonlu güncellenen bar (mevcut kod tabanındaki softmax bar
    deseniyle tutarlı — bkz. `TransformerTab` içindeki olasılık çubukları).
  - Olasılıkların toplamının her zaman %100 olduğunu gösteren bir doğrulama
    satırı.
- Her fonksiyon için ortak: `InfoBox` içinde matematiksel formül, 1-2 cümlelik
  açıklama, ve kısa avantaj/dezavantaj listesi:
  - **Linear:** f(x)=x. Basit, doygunlaşmaz. Dezavantaj: doğrusal olmadığı
    için katmanlar üst üste konsa bile ağ yine doğrusal bir fonksiyona
    indirgenir.
  - **Sigmoid:** f(x)=1/(1+e⁻ˣ), çıktı (0,1). Olasılık gibi yorumlanabilir.
    Dezavantaj: vanishing gradient, sıfır merkezli değil.
  - **Tanh:** f(x)=tanh(x), çıktı (-1,1). Sigmoid'den farklı olarak sıfır
    merkezli. Dezavantaj: yine de uç noktalarda vanishing gradient.
  - **ReLU:** f(x)=max(0,x). Hızlı hesaplanır, pozitif bölgede gradient
    kaybını azaltır. Dezavantaj: "dying ReLU" — negatif girdilerde gradient
    sıfır kalır.
  - **Leaky ReLU:** f(x)=x (x≥0), αx (x<0). Dying ReLU sorununu hafifletir.
    Dezavantaj: α bir hiperparametredir, en iyi değeri veri setine göre
    değişir.
  - **Softmax:** Bir vektörü olasılık dağılımına (toplamı 1) dönüştürür.
    Çok sınıflı sınıflandırmada çıkış katmanında kullanılır. Dezavantaj:
    büyük değerlere duyarlıdır (sayısal kararlılık için max çıkarma tekniği
    gerekir).

## Kapsam Dışı

- Otomatik test altyapısı eklenmez (proje genelinde yok); doğrulama manuel
  olarak `npm run dev` ile yapılacak.
- Softmax karşılaştırma grafiğine dahil edilmez (vektör girdisi nedeniyle
  farklı bir görselleştirme gerektirir, Bölüm 2'de ayrı ele alınır).
- Mobil/responsive özel optimizasyon yapılmaz; mevcut sekmelerin responsive
  davranışı (grid/flex) taklit edilir.

## Doğrulama Planı

`npm run dev` ile sayfa açılıp:
1. Karşılaştırma grafiğindeki her aç/kapa butonunun ilgili eğriyi
   gösterip/gizlediği,
2. Detaylı incelemede her fonksiyon seçildiğinde doğru eğri, formül ve
   avantaj/dezavantaj metninin göründüğü,
3. x slider'ının eğri üzerindeki noktayı ve f(x) değerini doğru güncellediği,
4. Leaky ReLU alpha slider'ının eğrinin negatif taraftaki eğimini değiştirdiği,
5. Softmax logit slider'larının olasılık çubuklarını doğru güncellediği ve
   toplamın her zaman %100 kaldığı,

gözle kontrol edilecek.
