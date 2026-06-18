"""
BÖLÜM 6: DEĞERLENDİRME VE İNFERENCE
======================================
04_training.py çalıştıktan sonra bu dosyayı çalıştır.

Üretilecek çıktılar (rapor için):
  - test_results.json      : BLEU ve diğer metrikler
  - sample_translations.csv: Örnek çeviriler (iyi + kötü)
  - comparison_table.csv   : Baseline vs Fine-tuned karşılaştırması
"""

import json
import torch
import pandas as pd
import sacrebleu
from transformers import MarianMTModel, MarianTokenizer

# =============================================================================
# CİHAZ SEÇİMİ
# =============================================================================
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Device: {DEVICE}")

# =============================================================================
# MODELİ YÜKLE
# =============================================================================
MODEL_PATH = "./marian-tr-en-best"
print(f"Fine-tuned model yükleniyor: {MODEL_PATH}")

tokenizer = MarianTokenizer.from_pretrained(MODEL_PATH)
model = MarianMTModel.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

# Baseline modeli de yükle (karşılaştırma için)
print("Baseline model yükleniyor: Helsinki-NLP/opus-mt-tr-en")
baseline_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-tr-en").to(DEVICE)
baseline_model.eval()

# =============================================================================
# ÇEVİRİ FONKSİYONU
# =============================================================================
def translate(sentences, mdl, tok, batch_size=64, num_beams=4, max_length=128):
    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True,
                     truncation=True, max_length=max_length).to(DEVICE)
        with torch.no_grad():
            tokens = mdl.generate(**inputs, num_beams=num_beams,
                                   max_length=max_length, early_stopping=True)
        results.extend(tok.batch_decode(tokens, skip_special_tokens=True))
    return results

# =============================================================================
# TEST SETİ DEĞERLENDİRMESİ
# =============================================================================
print("\n" + "=" * 60)
print("TEST SETİ DEĞERLENDİRMESİ")
print("=" * 60)

test_df = pd.read_csv("test.csv")
EVAL_N = 1000  # İlk 1000 örnek (tümü için None yap)
if EVAL_N:
    eval_df = test_df.sample(n=EVAL_N, random_state=42).reset_index(drop=True)
else:
    eval_df = test_df

turkish_inputs = eval_df["turkish"].tolist()
english_refs   = eval_df["english"].tolist()

print(f"{len(turkish_inputs)} örnek çeviriliyor...")

# Fine-tuned çeviriler
ft_preds = translate(turkish_inputs, model, tokenizer)
# Baseline çeviriler
bl_preds = translate(turkish_inputs, baseline_model, tokenizer)

# =============================================================================
# BLEU HESAPLA
# =============================================================================
ft_bleu = sacrebleu.corpus_bleu(ft_preds, [english_refs])
bl_bleu = sacrebleu.corpus_bleu(bl_preds, [english_refs])

print(f"\n{'Metrik':<25} {'Baseline':>10} {'Fine-tuned':>12} {'Fark':>8}")
print("-" * 60)
print(f"{'BLEU Score':<25} {bl_bleu.score:>10.2f} {ft_bleu.score:>12.2f} {ft_bleu.score - bl_bleu.score:>+8.2f}")
print(f"{'1-gram precision':<25} {bl_bleu.precisions[0]:>10.1f}% {ft_bleu.precisions[0]:>11.1f}% {ft_bleu.precisions[0]-bl_bleu.precisions[0]:>+7.1f}%")
print(f"{'2-gram precision':<25} {bl_bleu.precisions[1]:>10.1f}% {ft_bleu.precisions[1]:>11.1f}% {ft_bleu.precisions[1]-bl_bleu.precisions[1]:>+7.1f}%")
print(f"{'3-gram precision':<25} {bl_bleu.precisions[2]:>10.1f}% {ft_bleu.precisions[2]:>11.1f}% {ft_bleu.precisions[2]-bl_bleu.precisions[2]:>+7.1f}%")
print(f"{'4-gram precision':<25} {bl_bleu.precisions[3]:>10.1f}% {ft_bleu.precisions[3]:>11.1f}% {ft_bleu.precisions[3]-bl_bleu.precisions[3]:>+7.1f}%")

# =============================================================================
# BİREYSEL BLEU SKORLARI
# =============================================================================
ft_individual = [sacrebleu.sentence_bleu(p, [r]).score for p, r in zip(ft_preds, english_refs)]
bl_individual = [sacrebleu.sentence_bleu(p, [r]).score for p, r in zip(bl_preds, english_refs)]

eval_df = eval_df.copy()
eval_df["ft_prediction"] = ft_preds
eval_df["bl_prediction"] = bl_preds
eval_df["ft_bleu"] = ft_individual
eval_df["bl_bleu"] = bl_individual
eval_df["improvement"] = eval_df["ft_bleu"] - eval_df["bl_bleu"]

# =============================================================================
# ÖRNEK ÇEVİRİLER (RAPORA EKLENECEK)
# =============================================================================
print("\n" + "=" * 60)
print("EN İYİ 5 ÇEVİRİ (Fine-tuned)")
print("=" * 60)
best5 = eval_df.nlargest(5, "ft_bleu")[["turkish", "english", "ft_prediction", "ft_bleu"]]
for _, row in best5.iterrows():
    print(f"  TR  : {row['turkish']}")
    print(f"  REF : {row['english']}")
    print(f"  PRED: {row['ft_prediction']}")
    print(f"  BLEU: {row['ft_bleu']:.1f}")
    print()

print("=" * 60)
print("EN KÖTÜ 5 ÇEVİRİ (Fine-tuned)")
print("=" * 60)
worst5 = eval_df.nsmallest(5, "ft_bleu")[["turkish", "english", "ft_prediction", "ft_bleu"]]
for _, row in worst5.iterrows():
    print(f"  TR  : {row['turkish']}")
    print(f"  REF : {row['english']}")
    print(f"  PRED: {row['ft_prediction']}")
    print(f"  BLEU: {row['ft_bleu']:.1f}")
    print()

print("=" * 60)
print("EN FAZLA İYİLEŞEN 5 ÖRNEK (Baseline → Fine-tuned)")
print("=" * 60)
improved5 = eval_df.nlargest(5, "improvement")[["turkish","english","bl_prediction","ft_prediction","improvement"]]
for _, row in improved5.iterrows():
    print(f"  TR       : {row['turkish']}")
    print(f"  REF      : {row['english']}")
    print(f"  BASELINE : {row['bl_prediction']}")
    print(f"  FINE-TUNE: {row['ft_prediction']}")
    print(f"  İYİLEŞME : +{row['improvement']:.1f} BLEU")
    print()

# =============================================================================
# SONUÇLARI KAYDET
# =============================================================================
# Test sonuçları JSON
test_results = {
    "eval_samples": len(turkish_inputs),
    "baseline_bleu": round(bl_bleu.score, 4),
    "finetuned_bleu": round(ft_bleu.score, 4),
    "improvement": round(ft_bleu.score - bl_bleu.score, 4),
    "baseline_precisions": [round(p, 2) for p in bl_bleu.precisions],
    "finetuned_precisions": [round(p, 2) for p in ft_bleu.precisions],
}
with open("test_results.json", "w", encoding="utf-8") as f:
    json.dump(test_results, f, indent=2, ensure_ascii=False)
print("test_results.json kaydedildi.")

# Örnek çeviriler CSV
sample_cols = ["turkish", "english", "bl_prediction", "ft_prediction", "bl_bleu", "ft_bleu", "improvement"]
# En iyi 10, en kötü 10, en çok iyileşen 10
sample_df = pd.concat([
    eval_df.nlargest(10, "ft_bleu"),
    eval_df.nsmallest(10, "ft_bleu"),
    eval_df.nlargest(10, "improvement"),
]).drop_duplicates()[sample_cols]
sample_df.to_csv("sample_translations.csv", index=False, encoding="utf-8")
print("sample_translations.csv kaydedildi.")

# Tüm eval sonuçları
eval_df[sample_cols].to_csv("full_eval_results.csv", index=False, encoding="utf-8")
print("full_eval_results.csv kaydedildi.")

# =============================================================================
# İNTERAKTİF ÇEVİRİ
# =============================================================================
print("\n" + "=" * 60)
print("İNTERAKTİF ÇEVİRİ (Çıkmak için 'q')")
print("=" * 60)
while True:
    try:
        user_input = input("\nTürkçe gir: ").strip()
        if user_input.lower() == "q" or not user_input:
            break
        bl_out = translate([user_input], baseline_model, tokenizer)[0]
        ft_out = translate([user_input], model, tokenizer)[0]
        print(f"  Baseline  : {bl_out}")
        print(f"  Fine-tuned: {ft_out}")
    except (KeyboardInterrupt, EOFError):
        break

print("\nProgram tamamlandı.")
print("Sonraki adım: python 06_report_generator.py")
