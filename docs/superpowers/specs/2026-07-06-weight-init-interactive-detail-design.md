# Ağırlık Başlatma — Glorot/He İnteraktif Detay Görünümü (Aşama 2)

## Amaç

Aşama 1'de eklenen "Ağırlık Başlatma" sekmesindeki statik 5 kartlık özet
grid'in altına, sadece **Xavier/Glorot** ve **Kaiming/He** için, `fan_in`
(ve Glorot için ek olarak `fan_out`) değerlerini slider ile değiştirip
hesaplanan `std`/`limit` değerinin ve dağılım şeklinin canlı güncellendiği
bir "🔍 Detaylı İnceleme" bölümü eklemek.

## Konum

`src/generative-ai-workshop.jsx` içinde, `WeightInitTab` bileşeninin
(şu an `4216-4235`. satırlar) `<Card title="🎯 Ağırlık Başlatma
Yöntemleri">` kartının hemen altına, yeni bir `<WeightInitDetail />`
bileşeni eklenir. 5 kartlık grid olduğu gibi kalır — değiştirilmez.

## Yeniden Kullanılan Yardımcılar

Aktivasyon Fonksiyonları sekmesi için tanımlanmış genel amaçlı SVG
yardımcıları aynen kullanılır (aktivasyona özel değildirler):
- `toSvgPoint(x, y, domain, size)` (satır 3841)
- `buildCurvePoints(fn, domain, size, steps)` (satır 3849)
- `ActivationAxes({ domain, size })` (satır 3861)
- `CHART_SIZE` (340, satır 3837)

Yeni bir domain sabiti eklenir:

```js
const WEIGHT_CURVE_DOMAIN = { xMin: -1, xMax: 1, yMin: 0, yMax: 1.15 };
```

## Seçim Mekanizması

`ActivationDetail`'daki gibi iki `Button` ("Xavier/Glorot", "Kaiming/He"),
seçilen yönteme göre tek bir panel gösterilir. Varsayılan seçim: Glorot.

## Glorot Paneli

- İki `Slider`: `fan_in` ve `fan_out`, aralık 16–512, adım 1, varsayılan
  128 / 64 (Aşama 1'deki örnekle tutarlı).
- Canlı metin: `limit = √(6/(fan_in+fan_out)) ≈ <değer>` ve
  `W ~ U(-<limit>, <limit>)`.
- Görselleştirme: **düz tepeli kutu** (dikdörtgen), `-limit`..`+limit`
  arası yükseklik 1, dışı 0. `buildCurvePoints` ile örneklenen bir
  polyline yerine, köşe noktaları `toSvgPoint` ile hesaplanan bir SVG
  `<rect>` (veya eşdeğer `<polygon>`) çizilir — böylece kenarlar net ve
  keskin görünür (örnekleme kaynaklı testere görünümü olmaz).

## He Paneli

- Tek `Slider`: `fan_in`, aralık 16–512, adım 1, varsayılan 128.
- Canlı metin: `std = √(2/fan_in) ≈ <değer>` ve `W ~ N(0, <std>²)`.
- Görselleştirme: **Gauss çan eğrisi**, tepe noktası her zaman 1
  (gerçek olasılık yoğunluğu değil, sadece göreli genişlik göstergesi):
  `f(x) = e^(-x² / (2·std²))`. `buildCurvePoints(f, WEIGHT_CURVE_DOMAIN,
  CHART_SIZE)` ile çizilir.

## Kapsam Dışı

- Zero, Random, Normal/Uniform (küçük ölçek) için interaktif görünüm
  eklenmez — sadece Glorot ve He'ye özel.
- Gerçek rastgele örnekleme / histogram yapılmaz (parametrik şekil
  gösterimi tercih edildi — bkz. onaylanan tasarım kararı).
- Üstteki 5 kartlık grid'in formül/açıklama/not metinleri bu yeni
  panelde tekrarlanmaz; sadece slider'a bağlı canlı kısım (değer +
  şekil) gösterilir.
- Otomatik test altyapısı eklenmez; doğrulama `npm run dev` ile manuel
  yapılacak.

## Doğrulama Planı

`npm run dev` ile "Ağırlık Başlatma" sekmesi açılıp:
1. 5 kartlık grid'in altında yeni "🔍 Detaylı İnceleme" kartının
   göründüğü, varsayılan olarak Glorot panelinin seçili geldiği,
2. Glorot panelinde `fan_in`/`fan_out` slider'larını sürüklemenin
   `limit` değerini ve kutunun genişliğini doğru güncellediği,
3. "Kaiming/He" butonuna basınca panelin `fan_in` slider'ı olan çan
   eğrisi görünümüne geçtiği,
4. He panelinde `fan_in` slider'ını sürüklemenin `std` değerini ve
   eğrinin genişliğini doğru güncellediği (küçük `fan_in` → geniş eğri,
   büyük `fan_in` → dar eğri),

gözle kontrol edilecek.
