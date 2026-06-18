import pandas as pd
import re
from sklearn.model_selection import train_test_split
from collections import Counter

# =============================================================================
# ADIM 1: VERİ YÜKLEME
# =============================================================================
# sep="\t" : Tab ile ayrılmış
# header=None : Başlık satırı yok
# names : Sütunlara isim veriyoruz
# on_bad_lines="skip" : Bozuk satırı atla, crash etme
# quoting=3 : CSV'nin tırnak işareti mantığını kapat (veri içinde tırnak var)

print("Veri yükleniyor...")
df = pd.read_csv(
    "data.txt",
    sep="\t",
    header=None,
    names=["english", "turkish", "license"],
    on_bad_lines="skip",
    quoting=3,
    encoding="utf-8",
)
print(f"Ham veri: {len(df):,} satır")

# =============================================================================
# ADIM 2: LİSANS SÜTUNUNU KALDIR
# =============================================================================
# Bu sütun model için anlamsız, belleği gereksiz kullanır.
df = df[["english", "turkish"]]

# =============================================================================
# ADIM 3: TEMEL TEMİZLEME - None/NaN değerleri at
# =============================================================================
# Neden? split() veya tokenize() işlemleri NaN'da çöker.
before = len(df)
df = df.dropna()
print(f"NaN temizlendi: {before - len(df):,} satır silindi")

# =============================================================================
# ADIM 4: BOŞ VEYA TEK KARAKTERLİ CÜMLELERİ AT
# =============================================================================
# "." veya " " gibi cümleler modele hiçbir şey öğretmez.
before = len(df)
df = df[df["english"].str.strip().str.len() > 1]
df = df[df["turkish"].str.strip().str.len() > 1]
print(f"Kısa cümleler temizlendi: {before - len(df):,} satır silindi")

# =============================================================================
# ADIM 5: BAŞLARDAKI/SONDAKİ BOŞLUKLARI TEMİZLE
# =============================================================================
df["english"] = df["english"].str.strip()
df["turkish"] = df["turkish"].str.strip()

# =============================================================================
# ADIM 6: DUPLICATE TEMİZLEME
# =============================================================================
# Neden? Aynı cümle pair'i hem train'de hem test'te olursa
# model "ezberlemiş gibi" başarılı görünür ama gerçekte öğrenmemiştir.
# Bu duruma DATA LEAKAGE denir.
#
# subset=["turkish"] : Aynı Türkçe cümle farklı İngilizce'ye map edilebilir
# (örn. "Koş!" → "Run!" ve "Run." - bunları TUTUYORUZ)
# Ama tam aynı (turkish, english) çifti varsa birini siliyoruz.
before = len(df)
df = df.drop_duplicates(subset=["english", "turkish"])
print(f"Duplicate temizlendi: {before - len(df):,} satır silindi")

# =============================================================================
# ADIM 7: DİL KONTROLÜ (Basit Heuristik)
# =============================================================================
# Bazı satırlarda diller yer değiştirmiş olabilir (İngilizce sütunda Türkçe vs.)
# Basit kontrol: İngilizce'de Türkçe özel karakterler olmamalı
# ş, ı, ğ, ü, ö, ç harfleri İngilizce'de kullanılmaz.

TR_CHARS = set("şığüöçŞİĞÜÖÇ")

def has_turkish_chars(text):
    return any(c in TR_CHARS for c in text)

before = len(df)
# İngilizce sütunda Türkçe karakter varsa şüpheli satır
suspicious = df["english"].apply(has_turkish_chars)
df = df[~suspicious]
print(f"Dil karışıklığı temizlendi: {before - len(df):,} satır silindi")

# =============================================================================
# ADIM 8: UZUN CÜMLELERİ FİLTRELE
# =============================================================================
# Neden? Transformer'lar sabit maksimum sequence uzunluğunda çalışır.
# MarianMT için maksimum 512 token. Kelime sayısına göre filtreliyoruz.
# Kural: 50 kelimeden uzun cümleler hem nadir hem de eğitimi yavaşlatır.
#
# Gerçek token sayısı kelime sayısından farklıdır (BPE ile açıklanacak)
# ama kelime sayısı iyi bir proxy'dir.

MAX_LEN = 50

df["en_len"] = df["english"].str.split().str.len()
df["tr_len"] = df["turkish"].str.split().str.len()

before = len(df)
df = df[(df["en_len"] <= MAX_LEN) & (df["tr_len"] <= MAX_LEN)]
print(f"Uzun cümle temizlendi: {before - len(df):,} satır silindi")

# İstatistikleri göster
print(f"\nUzunluk istatistikleri (kelime):")
print(f"  İngilizce - Ort: {df['en_len'].mean():.1f}, Max: {df['en_len'].max()}, Medyan: {df['en_len'].median():.0f}")
print(f"  Türkçe    - Ort: {df['tr_len'].mean():.1f}, Max: {df['tr_len'].max()}, Medyan: {df['tr_len'].median():.0f}")

df = df.drop(columns=["en_len", "tr_len"])

# =============================================================================
# ADIM 9: TRAIN / VALIDATION / TEST AYIRIMI
# =============================================================================
# Neden 3'e ayırıyoruz?
#
# TRAIN (%80)      : Modelin öğrendiği veri
# VALIDATION (%10) : Eğitim sırasında overfitting'i takip etmek için
#                    (bu veriyle model ağırlıklarını GÜNCELLEMİYORUZ)
# TEST (%10)       : Eğitim bittikten sonra BLEU hesaplamak için
#                    (bu veriyi eğitim boyunca HİÇ görmüyoruz)
#
# random_state=42 : Tekrar üretilebilirlik için seed
# shuffle=True    : Veri kümesi sıralı geldiğinden karıştırmak şart

print("\nTrain/Val/Test ayrımı yapılıyor...")
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"  Train : {len(train_df):,} satır (%{len(train_df)/len(df)*100:.0f})")
print(f"  Val   : {len(val_df):,} satır (%{len(val_df)/len(df)*100:.0f})")
print(f"  Test  : {len(test_df):,} satır (%{len(test_df)/len(df)*100:.0f})")

# =============================================================================
# ADIM 10: KAYDET
# =============================================================================
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

# Özet istatistikler
print(f"\n{'='*50}")
print(f"TEMİZLEME TAMAMLANDI")
print(f"Ham veri     : 522,979 satır")
print(f"Temiz veri   : {len(df):,} satır")
print(f"Silinen      : {522979 - len(df):,} satır")
print(f"{'='*50}")
print("\nÖrnek temiz satırlar:")
print(train_df.head(5).to_string(index=False))

# =============================================================================
# KARŞILAŞILAN HATALAR VE ÇÖZÜMLERİ
# =============================================================================
# HATA: UnicodeDecodeError
#   → encoding="utf-8" yerine encoding="utf-8-sig" dene (BOM karakteri sorunu)
#   → pd.read_csv(..., encoding="latin-1") ile okuyup sonra .encode().decode() ile çevir
#
# HATA: ParserError (Tokenizing data - Error token)
#   → quoting=3 (csv.QUOTE_NONE) ekle
#   → on_bad_lines="skip" ekle
#
# HATA: MemoryError (522k satır için genellikle olmaz ama büyük verilerde)
#   → chunksize=10000 ile parça parça oku
#   → df.to_parquet() kullan (CSV'den 10x daha hızlı okur)
