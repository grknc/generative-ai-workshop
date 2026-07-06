# Ağırlık Başlatma Sekmesi — Tasarım (Aşama 1)

## Amaç

Atölye katılımcılarına sinir ağlarında ağırlık/bias başlatma (weight & bias
initialization) yöntemlerini tanıtan yeni bir sekme eklemek: Zero, Random
(naif), Normal/Uniform (küçük ölçek), Xavier/Glorot, Kaiming/He. Bu ilk
aşama, her yöntemi bilgi kartlarıyla tanıtır; interaktif görselleştirme
(slider, dağılım histogramı vb.) bilinçli olarak sonraki aşamalara
bırakılmıştır — kullanıcı bu sekmeyi adım adım geliştirecek.

## Konum

`src/generative-ai-workshop.jsx` içindeki `tabs` dizisine, `"activation"`
(Aktivasyon Fonksiyonları) girişinden hemen sonra yeni bir giriş eklenir:

```js
{ key: "weightinit", label: "Ağırlık Başlatma", icon: "🎯", component: WeightInitTab }
```

`WeightInitTab` aynı dosyada, mevcut tab bileşenleriyle (`DeepLearningTab`,
`ActivationFunctionsTab`, ...) aynı konvansiyonlarla tanımlanır: `Card`,
`Badge`, `InfoBox` (`./shared-ui`) ve `COLORS` (`./colors`) yeniden
kullanılır. Bu aşamada `Button`/`Slider` gerekmez (seçici/interaktif detay
yok).

## İçerik — Tek Card, 2 Sütunlu Grid, 5 Yöntem Kartı

Card başlığı: `"🎯 Ağırlık Başlatma Yöntemleri"`. İçinde
`display: grid, gridTemplateColumns: "1fr 1fr", gap: 16` bir kapsayıcı,
içinde 5 alt-kart (`div`, `COLORS.surfaceLight` arka plan, `COLORS.border`
kenarlık, `borderRadius: 10`, `padding: 16`, sol kenarlıkta yöntem rengiyle
`borderLeft: 3px solid <renk>`).

Her alt-kart ortak yapı:
- Başlık + `Badge` (yöntem rengiyle)
- 1-2 cümle açıklama (Türkçe)
- Formül (`InfoBox`, monospace görünüm için `<code>` ya da `fontFamily: monospace` stiliyle)
- Kısa avantaj/dezavantaj (1 satır "✅ ..." / "⚠️ ...")

Renk eşlemesi:

| Yöntem | Renk (`COLORS`) |
|---|---|
| Zero | `accentBlue` |
| Random (naif) | `accentPurple` |
| Normal/Uniform (küçük ölçek) | `accentPink` |
| Xavier/Glorot | `accent` |
| Kaiming/He | `accentOrange` |

### 1. Zero Initialization

- Formül: `W = 0`, `b = 0`
- Açıklama: Tüm ağırlıklar sıfırla başlatılır.
- ⚠️ Dezavantaj: Simetri kırılmaz — aynı katmandaki tüm nöronlar özdeş
  gradyan alır ve öğrenme boyunca birbirinden ayrışamaz.

### 2. Random Initialization (naif)

- Formül: `W ~ N(0, 1)` (ölçeksiz standart normal)
- Açıklama: Ağırlıklar büyük ölçekli rastgele değerlerle başlatılır,
  katman boyutu dikkate alınmaz.
- ⚠️ Dezavantaj: Derin ağlarda ileri/geri yayılımda değerler katman
  katman büyüyerek patlayabilir (exploding) veya küçülerek kaybolabilir
  (vanishing gradient).

### 3. Normal/Uniform (küçük ölçek)

- Formül: `W ~ N(0, 0.01²)` veya `W ~ U(-0.01, 0.01)`
- Açıklama: Sabit küçük bir ölçekle rastgele başlatma; simetriyi kırar
  ama katman boyutunu (fan_in/fan_out) hesaba katmaz.
- ⚠️ Dezavantaj: Çok derin ağlarda hâlâ vanishing/exploding riski
  taşır çünkü ölçek katmandan katmana sabittir.

### 4. Xavier/Glorot Initialization

- Formül: `Var(W) = 2 / (fan_in + fan_out)`
  (Uniform sürüm: `W ~ U(-limit, limit)`, `limit = sqrt(6/(fan_in+fan_out))`)
- Açıklama: Sigmoid/tanh gibi simetrik doygun aktivasyonlarla kullanılmak
  üzere, ileri ve geri yayılımdaki sinyal varyansını katman boyunca
  korumak için tasarlanmıştır.
- ✅ Avantaj: fan_in ve fan_out'u birlikte dikkate alarak derin ağlarda
  sinyal ölçeğini dengeler.
- **Somut örnek** (fan_in=128, fan_out=64), ek `InfoBox`:
  - `limit = sqrt(6/(128+64)) = sqrt(6/192) ≈ 0.177`
  - → `W ~ U(-0.177, 0.177)`
  - (Normal sürüm: `std = sqrt(2/(128+64)) ≈ 0.102`)

### 5. Kaiming/He Initialization

- Formül: `Var(W) = 2 / fan_in`
  (Normal sürüm: `W ~ N(0, std²)`, `std = sqrt(2/fan_in)`)
- Açıklama: ReLU ve türevleri (Leaky ReLU vb.) negatif girdileri sıfırladığı
  için etkin varyansı yarıya düşürür; He başlatma bunu telafi etmek üzere
  sadece `fan_in` kullanır ve varyansı 2 ile çarpar.
- ✅ Avantaj: ReLU tabanlı derin ağlarda Glorot'a göre daha kararlı
  gradyan akışı sağlar.
- **Somut örnek** (fan_in=128), ek `InfoBox`:
  - `std = sqrt(2/128) ≈ 0.125`
  - → `W ~ N(0, 0.125²)`

## Kapsam Dışı (bu aşamada)

- İnteraktif slider/seçici tabanlı detay görünümü (Aktivasyon sekmesindeki
  `ScalarActivationDetail` deseni gibi) — sonraki aşamaya bırakılıyor.
- Ağırlık dağılımı histogramı veya başka bir görselleştirme — sonraki
  aşamaya bırakılıyor.
- Otomatik test altyapısı eklenmez (proje genelinde yok); doğrulama
  manuel olarak `npm run dev` ile yapılacak.

## Doğrulama Planı

`npm run dev` ile sayfa açılıp:
1. Yeni "Ağırlık Başlatma" sekmesinin nav bar'da göründüğü ve tıklanınca
   doğru içeriği gösterdiği,
2. 5 yöntem kartının da (Zero, Random, Normal/Uniform, Glorot, He) doğru
   sırada, doğru renklerde ve doğru formüllerle göründüğü,
3. Glorot ve He kartlarındaki 128→64 sayısal örneğin doğru hesaplandığı,
4. Grid düzeninin daraltılmış pencerede de (responsive) bozulmadığı,

gözle kontrol edilecek.
