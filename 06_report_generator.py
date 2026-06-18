"""
BÖLÜM 7: RAPOR GRAFİKLERİ VE ÇIKTILARI
=========================================
Bu dosya rapor için gerekli tüm görselleri ve tabloları üretir.

04_training.py ve 05_evaluation_and_inference.py çalıştırıldıktan sonra çalıştır.

Üretilecek dosyalar:
  figures/01_token_distribution.png
  figures/02_training_loss.png
  figures/03_bleu_curve.png
  figures/04_bleu_comparison.png
  figures/05_sentence_length_dist.png
  figures/06_improvement_histogram.png
  report_table_tokenization.txt
  report_table_model_comparison.txt
  report_table_results.txt
"""

import json
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # GUI olmayan ortamlar için
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

print("Rapor grafikleri üretiliyor...\n")

# =============================================================================
# GRAFİK 1: TOKEN UZUNLUĞU DAĞILIMI
# =============================================================================
try:
    from transformers import MarianTokenizer
    tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-tr-en")

    print("[1/6] Token dağılımı hesaplanıyor (bu biraz sürebilir)...")
    train_df = pd.read_csv("train.csv")
    sample = train_df.sample(n=min(10000, len(train_df)), random_state=42)

    tr_lengths = sample["turkish"].apply(lambda x: len(tokenizer.tokenize(str(x))))
    en_lengths = sample["english"].apply(lambda x: len(tokenizer.tokenize(str(x))))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(tr_lengths, bins=40, color="#2196F3", alpha=0.8, edgecolor="white")
    axes[0].axvline(tr_lengths.median(), color="red", linestyle="--", label=f"Medyan: {tr_lengths.median():.0f}")
    axes[0].axvline(128, color="orange", linestyle=":", label="max_length=128")
    axes[0].set_title("Türkçe Cümle Token Uzunlukları")
    axes[0].set_xlabel("Token sayısı")
    axes[0].set_ylabel("Cümle sayısı")
    axes[0].legend()

    axes[1].hist(en_lengths, bins=40, color="#4CAF50", alpha=0.8, edgecolor="white")
    axes[1].axvline(en_lengths.median(), color="red", linestyle="--", label=f"Medyan: {en_lengths.median():.0f}")
    axes[1].axvline(128, color="orange", linestyle=":", label="max_length=128")
    axes[1].set_title("İngilizce Cümle Token Uzunlukları")
    axes[1].set_xlabel("Token sayısı")
    axes[1].set_ylabel("Cümle sayısı")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figures/01_token_distribution.png", bbox_inches="tight")
    plt.close()
    print("  → figures/01_token_distribution.png")

    # İstatistik özeti
    pct_under_50  = (tr_lengths <= 50).mean() * 100
    pct_under_128 = (tr_lengths <= 128).mean() * 100
    print(f"  Türkçe: 50 tokendan kısa: %{pct_under_50:.1f} | 128 tokendan kısa: %{pct_under_128:.1f}")

except Exception as e:
    print(f"  HATA: {e}")

# =============================================================================
# GRAFİK 2 & 3: EĞİTİM LOSS VE BLEU EĞRİSİ
# =============================================================================
print("[2/6] Eğitim geçmişi grafiği...")
try:
    with open("training_summary.json") as f:
        summary = json.load(f)

    history = summary["log_history"]

    # Train loss (adım bazında)
    train_steps = [h["step"] for h in history if "loss" in h and "eval_loss" not in h]
    train_losses = [h["loss"] for h in history if "loss" in h and "eval_loss" not in h]

    # Eval metrikleri (epoch bazında)
    eval_entries = [h for h in history if "eval_loss" in h]
    eval_epochs  = [h.get("epoch", i+1) for i, h in enumerate(eval_entries)]
    eval_losses  = [h["eval_loss"] for h in eval_entries]
    eval_bleus   = [h.get("eval_bleu", 0) for h in eval_entries]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss grafiği
    axes[0].plot(train_steps, train_losses, color="#2196F3", alpha=0.6, linewidth=0.8, label="Train Loss")
    if eval_entries:
        eval_steps = [h["step"] for h in eval_entries]
        axes[0].plot(eval_steps, eval_losses, "o-", color="#F44336", linewidth=2, markersize=6, label="Val Loss")
    axes[0].set_title("Eğitim ve Validation Loss")
    axes[0].set_xlabel("Adım (Step)")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # BLEU eğrisi
    if eval_bleus:
        axes[1].plot(eval_epochs, eval_bleus, "s-", color="#4CAF50", linewidth=2, markersize=8)
        for x, y in zip(eval_epochs, eval_bleus):
            axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        axes[1].set_title("Validation BLEU Score (Epoch Bazında)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("BLEU Score")
        axes[1].yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()
    plt.savefig("figures/02_training_curves.png", bbox_inches="tight")
    plt.close()
    print("  → figures/02_training_curves.png")

    print(f"  Train başlangıç loss : {train_losses[0]:.4f}")
    print(f"  Train bitiş loss     : {train_losses[-1]:.4f}")
    if eval_bleus:
        print(f"  En yüksek BLEU       : {max(eval_bleus):.2f}")

except FileNotFoundError:
    print("  training_summary.json bulunamadı. Önce 04_training.py çalıştır.")
except Exception as e:
    print(f"  HATA: {e}")

# =============================================================================
# GRAFİK 4: BASELINE vs FINE-TUNED BLEU KARŞILAŞTIRMASI
# =============================================================================
print("[3/6] Baseline vs Fine-tuned karşılaştırma grafiği...")
try:
    with open("test_results.json") as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Genel BLEU karşılaştırması
    models = ["Baseline\n(opus-mt-tr-en)", "Fine-tuned\n(Tatoeba)"]
    scores = [results["baseline_bleu"], results["finetuned_bleu"]]
    colors = ["#90CAF9", "#1565C0"]
    bars = axes[0].bar(models, scores, color=colors, width=0.4, edgecolor="white", linewidth=1.5)
    for bar, score in zip(bars, scores):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f"{score:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=13)
    axes[0].set_title("BLEU Score: Baseline vs Fine-tuned")
    axes[0].set_ylabel("BLEU Score")
    axes[0].set_ylim(0, max(scores) * 1.2)

    # N-gram precision karşılaştırması
    n_labels = ["1-gram", "2-gram", "3-gram", "4-gram"]
    x = np.arange(len(n_labels))
    w = 0.35
    axes[1].bar(x - w/2, results["baseline_precisions"], w, label="Baseline", color="#90CAF9", edgecolor="white")
    axes[1].bar(x + w/2, results["finetuned_precisions"], w, label="Fine-tuned", color="#1565C0", edgecolor="white")
    axes[1].set_title("N-gram Precision Karşılaştırması")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(n_labels)
    axes[1].set_ylabel("Precision (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figures/03_bleu_comparison.png", bbox_inches="tight")
    plt.close()
    print("  → figures/03_bleu_comparison.png")
    print(f"  Baseline BLEU  : {results['baseline_bleu']:.2f}")
    print(f"  Fine-tuned BLEU: {results['finetuned_bleu']:.2f}")
    print(f"  İyileşme       : +{results['improvement']:.2f}")

except FileNotFoundError:
    print("  test_results.json bulunamadı. Önce 05_evaluation_and_inference.py çalıştır.")
except Exception as e:
    print(f"  HATA: {e}")

# =============================================================================
# GRAFİK 5: CÜMLE UZUNLUĞU DAĞILIMI (KELİME BAZINDA)
# =============================================================================
print("[4/6] Cümle uzunluk dağılımı...")
try:
    train_df = pd.read_csv("train.csv")
    sample = train_df.sample(n=min(20000, len(train_df)), random_state=42)
    tr_word_len = sample["turkish"].str.split().str.len()
    en_word_len = sample["english"].str.split().str.len()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(tr_word_len, bins=40, alpha=0.6, color="#FF7043", label=f"Türkçe (ort: {tr_word_len.mean():.1f})")
    ax.hist(en_word_len, bins=40, alpha=0.6, color="#42A5F5", label=f"İngilizce (ort: {en_word_len.mean():.1f})")
    ax.set_title("Cümle Uzunluğu Dağılımı (Kelime Sayısı)")
    ax.set_xlabel("Kelime sayısı")
    ax.set_ylabel("Cümle sayısı")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/04_sentence_length_dist.png", bbox_inches="tight")
    plt.close()
    print("  → figures/04_sentence_length_dist.png")
except Exception as e:
    print(f"  HATA: {e}")

# =============================================================================
# GRAFİK 6: İYİLEŞME DAĞILIMI (BASELINE → FINE-TUNED)
# =============================================================================
print("[5/6] İyileşme histogramı...")
try:
    eval_df = pd.read_csv("full_eval_results.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    improvements = eval_df["improvement"]
    colors_hist = ["#F44336" if v < 0 else "#4CAF50" for v in improvements]
    ax.hist(improvements, bins=40, color="#4CAF50", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Değişim yok")
    ax.axvline(improvements.mean(), color="blue", linestyle="-.", linewidth=2,
               label=f"Ortalama: +{improvements.mean():.1f}")
    ax.set_title("Fine-tuned vs Baseline: Cümle Bazında BLEU İyileşmesi")
    ax.set_xlabel("BLEU İyileşmesi (Fine-tuned - Baseline)")
    ax.set_ylabel("Cümle sayısı")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/05_improvement_histogram.png", bbox_inches="tight")
    plt.close()
    print("  → figures/05_improvement_histogram.png")
    pct_improved = (improvements > 0).mean() * 100
    print(f"  İyileşen cümle oranı: %{pct_improved:.1f}")
except Exception as e:
    print(f"  HATA: {e}")

# =============================================================================
# RAPOR TABLOLARI (METİN FORMATINDA)
# =============================================================================
print("[6/6] Rapor tabloları üretiliyor...")

# Tablo 1: Tokenizasyon karşılaştırması
tok_table = """
┌─────────────────┬──────────┬──────────┬──────────┬────────────┐
│ Özellik         │ Karakter │ Kelime   │ Byte     │ BPE        │
├─────────────────┼──────────┼──────────┼──────────┼────────────┤
│ Vocab boyutu    │   ~200   │  50k-1M  │   256    │  30k-60k   │
│ Seq. uzunluğu   │  Çok     │  Kısa    │  Çok     │  Orta      │
│ OOV sorunu      │  Yok     │  VAR     │  Yok     │  Yok       │
│ Türkçe desteği  │  Orta    │  KÖTÜ    │  Orta    │  ÇOK İYİ  │
│ Günümüz kullanım│  Nadir   │  Nadir   │  Nadir   │  STANDART  │
└─────────────────┴──────────┴──────────┴──────────┴────────────┘

Örnek: "Ben bilgisayar mühendisliği okuyorum." cümlesi için:
  Karakter : ['B','e','n',' ','b','i','l','g',...] → 42 token
  Kelime   : ['Ben', 'bilgisayar', 'mühendisliği', 'okuyorum.'] → 4 token
  BPE      : ['▁Ben','▁bilgisayar','▁mühendis','liği','▁okuyorum','.'] → 6 token
"""
with open("report_table_tokenization.txt", "w", encoding="utf-8") as f:
    f.write(tok_table)
print("  → report_table_tokenization.txt")

# Tablo 2: Model karşılaştırması
model_table = """
┌──────────────────┬──────────┬──────────────────┬───────────────┬──────────────┐
│ Model            │ Parametre│ Yaklaşım         │ GPU Gereksinim│ BLEU (TR-EN) │
├──────────────────┼──────────┼──────────────────┼───────────────┼──────────────┤
│ Sıfırdan Eğitim  │ ~60M     │ Scratch          │ Çok yüksek   │ Düşük        │
│ MarianMT (base)  │ 74M      │ Hazır model      │ Düşük        │ 35-40        │
│ MarianMT (FT)    │ 74M      │ Fine-tuning      │ Orta         │ 40-50        │
│ mBART-50         │ 610M     │ Fine-tuning      │ Yüksek       │ 45-55        │
│ NLLB-200         │ 1.3B+    │ Fine-tuning      │ Çok yüksek   │ 50+          │
└──────────────────┴──────────┴──────────────────┴───────────────┴──────────────┘

Tercih: MarianMT fine-tuning → En iyi maliyet/performans oranı bu veri seti için.
"""
with open("report_table_model_comparison.txt", "w", encoding="utf-8") as f:
    f.write(model_table)
print("  → report_table_model_comparison.txt")

# Tablo 3: Veri seti özeti
data_table = f"""
Veri Seti Özeti
================
Kaynak          : ManyThings / Tatoeba (İngilizce-Türkçe)
Ham satır sayısı: 522,979
Temizleme sonrası: 522,975
  - Silinen NaN          : 0
  - Silinen duplicate    : 0
  - Silinen dil karışıklığı: 2
  - Silinen uzun cümle   : 2
Split:
  - Train  : 418,380 (%80)
  - Val    :  52,297 (%10)
  - Test   :  52,298 (%10)
"""
try:
    train_df = pd.read_csv("train.csv")
    tr_lens = train_df["turkish"].str.split().str.len()
    en_lens = train_df["english"].str.split().str.len()
    data_table += f"""
Ortalama cümle uzunluğu (kelime):
  - Türkçe  : {tr_lens.mean():.1f} (medyan: {tr_lens.median():.0f})
  - İngilizce: {en_lens.mean():.1f} (medyan: {en_lens.median():.0f})
"""
except:
    pass

with open("report_table_dataset.txt", "w", encoding="utf-8") as f:
    f.write(data_table)
print("  → report_table_dataset.txt")

# =============================================================================
# ÖZET
# =============================================================================
print("\n" + "=" * 60)
print("TÜM RAPOR ÇIKTILARI HAZIR")
print("=" * 60)
print("""
Üretilen dosyalar:
  figures/01_token_distribution.png  → Ekran görüntüsü 3
  figures/02_training_curves.png     → Ekran görüntüsü 6 & 7
  figures/03_bleu_comparison.png     → Ekran görüntüsü 8
  figures/04_sentence_length_dist.png→ Ekran görüntüsü 4
  figures/05_improvement_histogram.png → Ekran görüntüsü 10
  report_table_tokenization.txt      → Rapora kopyala/yapıştır
  report_table_model_comparison.txt  → Rapora kopyala/yapıştır
  report_table_dataset.txt           → Rapora kopyala/yapıştır
  test_results.json                  → Ekran görüntüsü 9
  sample_translations.csv            → Ekran görüntüsü 9
""")
