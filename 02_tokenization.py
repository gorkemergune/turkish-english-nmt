"""
BÖLÜM 2: TOKENİZASYON
======================
Tokenizasyon: Metni modelin işleyebileceği sayısal birimlere çevirme.
Model ham metni görmez; sayıları görür.

"Merhaba" → [45, 892, 3] gibi.

4 farklı yaklaşımı karşılaştıracağız, sonra neden BPE kullanıldığını anlayacaksın.
"""

import pandas as pd
from collections import Counter
import re

# Örnek cümleler
sentences = [
    "Merhaba, nasılsın?",
    "Ben bilgisayar mühendisliği okuyorum.",
    "Tom eve döndü.",
    "I am learning machine translation.",
    "The quick brown fox jumps over the lazy dog.",
]

print("=" * 60)
print("TOKENİZASYON YÖNTEMLERİ KARŞILAŞTIRMASI")
print("=" * 60)

# =============================================================================
# 1. CHARACTER TOKENIZATION (Karakter Tabanlı)
# =============================================================================
print("\n1. CHARACTER TOKENIZATION")
print("-" * 40)
# Her karakter bir token.
# Avantaj: Küçük vocabulary (sadece alfabe + noktalama)
# Dezavantaj: Çok uzun sequence'lar → attention hesabı O(n²) yüzünden çok yavaş
# Sorun: "Merhaba" → 7 token. 100 kelimelik cümle → ~600 token → model bunu işleyemez.

sentence = sentences[0]
char_tokens = list(sentence)
print(f"Cümle     : {sentence}")
print(f"Tokenlar  : {char_tokens}")
print(f"Uzunluk   : {len(char_tokens)} token")
print(f"Vocabulary boyutu: Sadece kullanılan karakterler (~100-200)")
print("→ Sorun: 'müh' kelimesini öğrenmek için m-ü-h-e-n-d-i-s-l-i-k = 11 adım lazım")

# =============================================================================
# 2. WORD TOKENIZATION (Kelime Tabanlı)
# =============================================================================
print("\n2. WORD TOKENIZATION")
print("-" * 40)
# Her kelime bir token.
# Avantaj: Kısa sequence'lar
# Dezavantaj: BÜYÜK vocabulary → "git", "gidiyor", "gidiyorum", "gitmek" = 4 farklı token
# Türkçe için felaket: Türkçe sonekleme dili (agglutinative).
# "gitmiyor" → "git-mi-yor" → tek kelime ama semantik olarak 3 birimden oluşuyor.
# Eğitim setinde olmayan kelimeler? → OOV (Out-Of-Vocabulary) sorunu → model bilemez.

word_tokens = sentence.split()
print(f"Cümle    : {sentence}")
print(f"Tokenlar : {word_tokens}")
print(f"Uzunluk  : {len(word_tokens)} token")

# Türkçe için vocabulary büyüklüğünü göster
import pandas as pd
print("\nTürkçe word tokenization sorunu:")
turkish_examples = [
    "git", "gitmek", "gidiyor", "gidiyorum", "gidemiyordum",
    "gidemeyeceğim", "gitmemeli", "gitmemelisiniz"
]
print(f"'git' kökünden türeyen kelimeler → {len(turkish_examples)} farklı token")
for w in turkish_examples:
    print(f"  '{w}'")
print("→ Milyonlarca Türkçe kelime var. Vocabulary milyonlarca büyür.")

# =============================================================================
# 3. BYTE TOKENIZATION (Byte Tabanlı)
# =============================================================================
print("\n3. BYTE TOKENIZATION")
print("-" * 40)
# Her byte bir token. Vocabulary sabit: 256 (0-255).
# Avantaj: Her dili işleyebilir, OOV problemi yok.
# Dezavantaj: Karakterden bile daha uzun sequence'lar (UTF-8'de Türkçe harf = 2 byte)

byte_tokens = list(sentence.encode("utf-8"))
print(f"Cümle    : {sentence}")
print(f"Bytes    : {byte_tokens}")
print(f"Uzunluk  : {len(byte_tokens)} byte (karakter sayısından fazla!)")
print(f"'ı' karakteri: {list('ı'.encode('utf-8'))} → 2 byte!")
print("→ 'Ben mühendisim' → 'm-ü-h = 3 char ama 4 byte. Sequence daha uzuyor.")

# =============================================================================
# 4. BYTE PAIR ENCODING (BPE) - Modern Standart
# =============================================================================
print("\n4. BYTE PAIR ENCODING (BPE)")
print("-" * 40)
print("""
BPE Nasıl Çalışır? (Basit Anlatım)
------------------------------------
Başlangıç: Her karakter ayrı bir token.
"merhaba" → m-e-r-h-a-b-a

Algoritma çok tekrarlanan karakter çiftlerini birleştirir:

İterasyon 1: 'er' en çok görülen çift → 'er' yeni token
  m-er-h-a-b-a

İterasyon 2: 'me' çok görülüyor → 'me' yeni token
  me-r-h-a-b-a

... binlerce iterasyon sonra ...
  'merhaba' tek token olabilir.
  ama 'merhabalar' → 'merhaba' + 'lar' (parçalanır)

Sonuç:
- Sık kelimeler → tek token  ('the', 'bir', 've')
- Nadir kelimeler → parçalanır  ('antikonstitüsyonelleştirilmek')
- OOV yok: en kötü ihtimalle byte'lara iner
""")

# Gerçek BPE: tokenizers kütüphanesi ile
try:
    from tokenizers import ByteLevelBPETokenizer

    print("BPE tokenizer eğitiliyor (küçük örnekle)...")
    tokenizer = ByteLevelBPETokenizer()

    # Küçük bir metin dosyası ile göster
    texts = [
        "Ben Türkçe öğreniyorum.",
        "Tom eve döndü.",
        "Merhaba nasılsın?",
        "Bilgisayar mühendisliği zor ama eğlenceli.",
        "Çeviri modeli geliştiriyorum.",
    ] * 100  # Küçük veri için çoğalt

    with open("/tmp/bpe_sample.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(texts))

    tokenizer.train(
        files=["/tmp/bpe_sample.txt"],
        vocab_size=500,
        min_frequency=2,
        special_tokens=["<s>", "</s>", "<unk>", "<pad>"]
    )

    test_sentence = "Merhaba, nasılsın?"
    encoded = tokenizer.encode(test_sentence)
    print(f"\nBPE ile tokenizasyon:")
    print(f"Cümle   : {test_sentence}")
    print(f"Tokenlar: {encoded.tokens}")
    print(f"ID'ler  : {encoded.ids}")

except ImportError:
    print("tokenizers kütüphanesi yüklü değil.")
    print("pip install tokenizers")
    print("\nGörsel anlatım:")
    print("'merhaba' → ['Ġmer', 'haba'] gibi parçalanır")
    print("'merhabalar' → ['Ġmer', 'haba', 'lar']")

# =============================================================================
# MODERN MODELLERİN KULLANDIĞI: SentencePiece BPE
# =============================================================================
print("\n" + "=" * 60)
print("NEDEN MODERN MODELLER BPE KULLANIYOR?")
print("=" * 60)
print("""
Karşılaştırma tablosu:

┌─────────────────┬──────────┬──────────┬──────────┬──────────┐
│ Özellik         │ Karakter │ Kelime   │ Byte     │ BPE      │
├─────────────────┼──────────┼──────────┼──────────┼──────────┤
│ Vocab boyutu    │ ~200     │ 50k-1M+  │ 256      │ 30k-50k  │
│ Seq. uzunluğu   │ ÇOK UZUN │ kısa     │ en uzun  │ ORTA     │
│ OOV sorunu      │ Yok      │ VAR      │ Yok      │ Yok      │
│ Türkçe desteği  │ İyi      │ KÖTÜ     │ İyi      │ ÇOK İYİ  │
│ Anlam taşıma    │ Yok      │ İyi      │ Yok      │ İyi      │
│ Kullanım (2024) │ Nadir    │ Nadir    │ Nadir    │ STANDART │
└─────────────────┴──────────┴──────────┴──────────┴──────────┘

GPT-4, Claude, Gemini, MarianMT, T5, mBART → Hepsi BPE kullanır.

Türkçe için BPE özellikle önemli:
"gidebileceklerinden" → ['gide', 'bil', 'ecek', 'lerinden']
Kök + ekler ayrı tokenlar olarak temsil edilir.
Model Türkçe morfolojiyi ÖĞRENIR.
""")

# =============================================================================
# GERÇEK VERİ ÜZERİNDE MARIAN MT TOKENİZER
# =============================================================================
print("=" * 60)
print("GERÇEK VERİ: MarianMT Tokenizer (Helsinki-NLP/opus-mt-tr-en)")
print("=" * 60)

try:
    from transformers import MarianTokenizer

    tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-tr-en")

    test_sentences = [
        "Merhaba, nasılsın?",
        "Ben bilgisayar mühendisliği okuyorum.",
        "Tom eve döndü.",
        "Gidebileceklerinden şüphe ediyorum.",
        "Antikonstitüsyonelleştirilmek çok uzun bir kelimedir.",
    ]

    print(f"\nVocabulary boyutu: {tokenizer.vocab_size:,} token")
    print()

    for sent in test_sentences:
        tokens = tokenizer.tokenize(sent)
        ids = tokenizer.encode(sent)
        print(f"Cümle   : {sent}")
        print(f"Tokenlar: {tokens}")
        print(f"ID'ler  : {ids}")
        print(f"Uzunluk : {len(tokens)} token")
        print()

    # Vocabulary'den örnek BPE tokenlar
    vocab = tokenizer.get_vocab()
    # Türkçe karakterli tokenlar bul
    tr_tokens = [t for t in vocab.keys() if any(c in t for c in "şığüöçŞİĞÜÖÇ")][:20]
    print(f"Vocabulary'deki örnek Türkçe tokenlar:")
    print(tr_tokens)

except Exception as e:
    print(f"MarianMT henüz yüklü değil. pip install transformers sentencepiece")
    print(f"Hata: {e}")

# =============================================================================
# VERİ SETİMİZDEKİ TOKEN UZUNLUĞU ANALİZİ
# =============================================================================
print("\n" + "=" * 60)
print("VERİ SETİMİZİN TOKEN UZUNLUĞU ANALİZİ")
print("=" * 60)
print("Bu analiz max_length parametresini belirlemek için kritik!")
print("""
Bu kodu 01_data_cleaning.py çalıştırdıktan sonra aşağıdaki gibi kullan:

    df = pd.read_csv("train.csv")

    # Kaç örneğin 50 tokendan kısa olduğunu gör
    from transformers import MarianTokenizer
    tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-tr-en")

    lengths = df["turkish"].apply(lambda x: len(tokenizer.tokenize(x)))

    import matplotlib.pyplot as plt
    plt.hist(lengths, bins=50)
    plt.xlabel("Token Sayısı")
    plt.ylabel("Cümle Sayısı")
    plt.title("Türkçe Cümle Token Dağılımı")
    plt.axvline(x=50, color='red', label='Kesme noktası')
    plt.legend()
    plt.savefig("token_distribution.png")

    print(f"50 tokendan kısa: %{(lengths <= 50).mean()*100:.1f}")
    print(f"128 tokendan kısa: %{(lengths <= 128).mean()*100:.1f}")
""")

# =============================================================================
# KARŞILAŞILAN HATALAR VE ÇÖZÜMLERİ
# =============================================================================
print("""
KARŞILAŞILAN HATALAR:
----------------------
HATA: "sentencepiece is not installed"
  → pip install sentencepiece

HATA: "tokenizers" ImportError
  → pip install tokenizers

HATA: Token ID 0 (unknown token) çok fazla görünüyor
  → Modelinizin tokenizer'ı bu dili desteklemiyor.
  → Dil-spesifik bir model seçin.

HATA: Sequence uzunluğu 512'yi aşıyor
  → 01_data_cleaning.py'de MAX_LEN değerini düşür
  → truncation=True ekle (ama bilgi kaybı olur)
""")
