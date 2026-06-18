"""
===============================================================
TÜRKÇE → İNGİLİZCE ÇEVİRİ MODELİ - GOOGLE COLAB EĞİTİM SCRIPTI
MarianMT Fine-Tuning | Tatoeba Dataset | T4 GPU
===============================================================

Kullanım:
  1. Bu dosyayı Colab'a yükle (Files paneli veya Drive üzerinden)
  2. Colab menüsü: Runtime → Change runtime type → T4 GPU seç
  3. Tüm scripti çalıştır: Runtime → Run all
     VEYA hücre hücre çalıştır (bölümler # === ile ayrılmış)

Drive klasör yapısı:
  MyDrive/
    week03/
      train.csv
      val.csv
      test.csv

===============================================================
"""

# ==============================================================
# BÖLÜM 0: KURULUM
# pip install komutları — her Colab oturumunda çalıştır
# ==============================================================

import subprocess, sys

print("Gerekli paketler kuruluyor...")

packages = [
    "transformers>=4.40.0",
    "sentencepiece>=0.2.0",
    "sacrebleu>=2.6.0",
    "sacremoses>=0.1.1",
    "accelerate>=1.1.0",
    "datasets>=2.0.0",
]

for pkg in packages:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", pkg],
        check=True
    )

print("Paketler hazır.\n")

# ==============================================================
# BÖLÜM 1: İMPORTLAR
# ==============================================================

import os
import json
import time
import warnings
import gc

import torch
import pandas as pd
import numpy as np
import sacrebleu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import Dataset
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    TrainerCallback,
)

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==============================================================
# BÖLÜM 2: GPU KONTROLÜ
# ==============================================================

print("=" * 60)
print("ORTAM KONTROLÜ")
print("=" * 60)

if torch.cuda.is_available():
    DEVICE = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU     : {gpu_name}")
    print(f"VRAM    : {gpu_mem:.1f} GB")
    print(f"PyTorch : {torch.__version__}")
else:
    DEVICE = "cpu"
    print("UYARI: GPU BULUNAMADI!")
    print("Colab menüsü: Runtime → Change runtime type → T4 GPU")
    print("CPU ile devam edilebilir ama çok yavaş olur.")

print(f"Device  : {DEVICE}")

# ==============================================================
# BÖLÜM 3: GOOGLE DRIVE BAĞLANTISI
# ==============================================================

print("\n" + "=" * 60)
print("GOOGLE DRIVE BAĞLANTISI")
print("=" * 60)

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    print("Drive bağlandı.")
    BASE_DIR = "/content/drive/MyDrive/week03"
else:
    # Lokal geliştirme için (Colab'da bu kod çalışmaz)
    BASE_DIR = "."
    print("Colab dışı ortam — lokal klasör kullanılıyor.")

# Drive klasör yapısını kontrol et
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"Veri klasörü      : {BASE_DIR}")
print(f"Checkpoint klasörü: {CHECKPOINT_DIR}")
print(f"Sonuç klasörü     : {RESULTS_DIR}")

# ==============================================================
# BÖLÜM 4: KONFİGÜRASYON
# ==============================================================
# T4 GPU (16 GB VRAM) için optimize edilmiş ayarlar.
# Her parametre neden bu değerde olduğu açıklandı.

CFG = {
    # --- Model ---
    "model_name": "Helsinki-NLP/opus-mt-tr-en",

    # --- Veri ---
    "max_length": 128,          # Token limit. 99%+ veri bu uzunlukta.
    "train_file": os.path.join(BASE_DIR, "train.csv"),
    "val_file":   os.path.join(BASE_DIR, "val.csv"),
    "test_file":  os.path.join(BASE_DIR, "test.csv"),

    # --- Eğitim ---
    "num_epochs": 3,            # Fine-tune için 3 epoch standart.
                                 # Daha fazla → overfitting riski.

    # T4 (16 GB) için batch boyutu hesabı:
    # Model: ~300 MB (fp16)
    # 1 örnek × 128 token × fp16 ≈ 256 bytes
    # Batch 64: 64 × 128 × fp16 × 4 (activations) ≈ 128 MB → güvenli
    "batch_train": 64,          # T4 için güvenli boyut.
    "batch_eval":  64,
    "grad_accum":  2,           # Etkin batch = 64 × 2 = 128 örnek/adım
                                 # Büyük etkin batch → daha stabil gradyan

    "learning_rate":   5e-5,    # Fine-tune standardı (sıfırdan: 1e-4)
    "warmup_steps":    500,     # İlk 500 adımda LR yavaşça artar
    "weight_decay":    0.01,    # L2 regularization
    "lr_scheduler":    "cosine",

    # --- Checkpoint ---
    # OOM veya Colab timeout riskine karşı her epoch checkpoint.
    "save_every_epoch": True,
    "save_total_limit": 2,      # Disk tasarrufu: son 2 checkpoint

    # --- Değerlendirme ---
    "eval_samples":    2000,    # Test BLEU hesabında kaç örnek kullan
    "num_beams":       4,       # Beam search. 4 = kalite/hız dengesi

    # --- Çıktı ---
    "best_model_dir": os.path.join(BASE_DIR, "marian-tr-en-finetuned"),
    "results_file":   os.path.join(RESULTS_DIR, "training_results.json"),
    "figures_dir":    os.path.join(RESULTS_DIR, "figures"),
}

os.makedirs(CFG["figures_dir"], exist_ok=True)
os.makedirs(CFG["best_model_dir"], exist_ok=True)

print("\nKonfigürasyon:")
for k, v in CFG.items():
    print(f"  {k:<20}: {v}")

# ==============================================================
# BÖLÜM 5: VERİ YÜKLEME VE KONTROL
# ==============================================================

print("\n" + "=" * 60)
print("VERİ YÜKLEME")
print("=" * 60)

for fname in ["train_file", "val_file", "test_file"]:
    path = CFG[fname]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nDosya bulunamadı: {path}\n"
            f"Lütfen şu dosyaları Drive'a yükle:\n"
            f"  train.csv → {CFG['train_file']}\n"
            f"  val.csv   → {CFG['val_file']}\n"
            f"  test.csv  → {CFG['test_file']}\n"
        )

train_df = pd.read_csv(CFG["train_file"])
val_df   = pd.read_csv(CFG["val_file"])
test_df  = pd.read_csv(CFG["test_file"])

print(f"Train : {len(train_df):,} satır")
print(f"Val   : {len(val_df):,} satır")
print(f"Test  : {len(test_df):,} satır")
print(f"Toplam: {len(train_df)+len(val_df)+len(test_df):,} satır")

# Sütun kontrol
for df, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
    assert "turkish" in df.columns and "english" in df.columns, \
        f"{name}.csv'de 'turkish' ve 'english' sütunları olmalı. Mevcut: {list(df.columns)}"

print("\nİlk 3 örnek:")
for _, row in train_df.head(3).iterrows():
    print(f"  TR: {row['turkish'][:60]}")
    print(f"  EN: {row['english'][:60]}")
    print()

# ==============================================================
# BÖLÜM 6: MODEL VE TOKENİZER YÜKLEME
# ==============================================================

print("=" * 60)
print("MODEL YÜKLEME")
print("=" * 60)

print(f"Model: {CFG['model_name']}")
print("(İlk indirme ~300 MB alır, sonraki çalıştırmalarda cache'den gelir)")

tokenizer = MarianTokenizer.from_pretrained(CFG["model_name"])
model     = MarianMTModel.from_pretrained(CFG["model_name"])

# Gradient checkpointing: aktivasyonları yeniden hesaplar → %30 bellek tasarrufu
# Trade-off: %20 daha yavaş eğitim — T4 için değer
model.gradient_checkpointing_enable()

model = model.to(DEVICE)

param_total     = sum(p.numel() for p in model.parameters())
param_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Toplam parametre     : {param_total:,}")
print(f"Eğitilecek parametre : {param_trainable:,}")
print(f"Vocabulary boyutu    : {tokenizer.vocab_size:,}")

if DEVICE == "cuda":
    print(f"GPU kullanılan bellek: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

# ==============================================================
# BÖLÜM 7: BASELINE TESTİ (EĞİTİM ÖNCESİ)
# ==============================================================
# Fine-tune öncesi modelin performansını ölçüyoruz.
# Sonuçta fine-tune sonrası ile karşılaştıracağız.

print("\n" + "=" * 60)
print("BASELINE TESTİ (Fine-tune ÖNCESİ)")
print("=" * 60)

baseline_sentences = [
    "Merhaba, nasılsın?",
    "Tom eve döndü.",
    "Ben bilgisayar mühendisliği okuyorum.",
    "Bu çok güzel bir gün.",
    "Yardıma ihtiyacın var mı?",
]

def quick_translate(sentences, mdl, tok, num_beams=4):
    inputs = tok(sentences, return_tensors="pt", padding=True,
                 truncation=True, max_length=CFG["max_length"]).to(DEVICE)
    with torch.no_grad():
        out = mdl.generate(**inputs, num_beams=num_beams,
                           max_length=CFG["max_length"])
    return tok.batch_decode(out, skip_special_tokens=True)

baseline_outputs = quick_translate(baseline_sentences, model, tokenizer)

print("TR → EN (Baseline)")
for tr, en in zip(baseline_sentences, baseline_outputs):
    print(f"  TR: {tr}")
    print(f"  EN: {en}")
    print()

# Kaydet (rapor için)
with open(os.path.join(RESULTS_DIR, "baseline_translations.json"), "w", encoding="utf-8") as f:
    json.dump(
        [{"turkish": t, "english": e} for t, e in zip(baseline_sentences, baseline_outputs)],
        f, ensure_ascii=False, indent=2
    )

# ==============================================================
# BÖLÜM 8: DATASET SINIFI
# ==============================================================

class TranslationDataset(Dataset):
    """
    PyTorch Dataset: DataFrame satırlarını model inputuna çevirir.

    Her __getitem__ çağrısında:
      - Türkçe cümle → input_ids (encoder girişi)
      - İngilizce cümle → labels  (decoder hedefi)
    """

    def __init__(self, dataframe, tokenizer, max_length=128):
        self.data       = dataframe.reset_index(drop=True)
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        turkish = str(self.data.loc[idx, "turkish"])
        english = str(self.data.loc[idx, "english"])

        # Kaynak (Türkçe) tokenize
        model_inputs = self.tokenizer(
            turkish,
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )

        # Hedef (İngilizce) tokenize
        # text_target= kullanımı: transformers 4.x ve 5.x uyumlu
        labels = self.tokenizer(
            text_target=english,
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


train_dataset = TranslationDataset(train_df, tokenizer, CFG["max_length"])
val_dataset   = TranslationDataset(val_df,   tokenizer, CFG["max_length"])

print(f"Train dataset : {len(train_dataset):,} örnek")
print(f"Val dataset   : {len(val_dataset):,} örnek")

# Dataset örneği kontrol
sample = train_dataset[0]
print(f"Örnek input uzunluğu : {len(sample['input_ids'])} token")
print(f"Örnek label uzunluğu : {len(sample['labels'])} token")

# ==============================================================
# BÖLÜM 9: DATA COLLATOR
# ==============================================================
# Batch içindeki farklı uzunluktaki dizileri pad'ler.
# label_pad_token_id=-100: padding pozisyonlarındaki loss hesaplanmaz.

data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    label_pad_token_id=-100,
    pad_to_multiple_of=8,    # Tensor core'lar 8'in katında daha hızlı
)

# ==============================================================
# BÖLÜM 10: BLEU METRİĞİ
# ==============================================================

def compute_metrics(eval_preds):
    """
    Validation adımında BLEU hesaplar.
    Trainer bu fonksiyonu her eval_strategy adımında çağırır.
    """
    preds, labels = eval_preds

    # -100 (padding) → pad_token_id'ye çevir (decode için)
    labels = [
        [(tok if tok != -100 else tokenizer.pad_token_id) for tok in label]
        for label in labels
    ]

    decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Boş tahminleri temizle
    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]

    bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
    return {"bleu": round(bleu.score, 4)}

# ==============================================================
# BÖLÜM 11: LOG KAYDETME CALLBACK
# ==============================================================

class DetailedLoggingCallback(TrainerCallback):
    """
    Her log adımında loss ve BLEU'yu dosyaya yazar.
    Colab oturumu kapansa bile veriler Drive'da korunur.
    """

    def __init__(self, save_path):
        self.save_path = save_path
        self.history   = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {
                "step":  state.global_step,
                "epoch": round(state.epoch or 0, 3),
            }
            entry.update({k: round(v, 6) if isinstance(v, float) else v
                          for k, v in logs.items()})
            self.history.append(entry)

            # Her loglamada Drive'a yaz (güvenlik için)
            with open(self.save_path, "w") as f:
                json.dump(self.history, f, indent=2)

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(state.epoch or 0)
        # Epoch bazında validation bilgisi
        eval_entries = [h for h in self.history if "eval_bleu" in h]
        if eval_entries:
            last = eval_entries[-1]
            print(f"\n>>> Epoch {epoch} tamamlandı | "
                  f"Val Loss: {last.get('eval_loss', '?'):.4f} | "
                  f"Val BLEU: {last.get('eval_bleu', '?'):.2f}")

log_cb = DetailedLoggingCallback(
    save_path=os.path.join(RESULTS_DIR, "training_log.json")
)

# ==============================================================
# BÖLÜM 12: EĞİTİM AYARLARI
# ==============================================================
# T4 (16 GB VRAM) için optimize edilmiş.

# Checkpoint'ten devam kontrolü
# Eğer önceki bir checkpoint varsa oradan devam et
existing_checkpoints = []
if os.path.isdir(CHECKPOINT_DIR):
    existing_checkpoints = [
        os.path.join(CHECKPOINT_DIR, d)
        for d in os.listdir(CHECKPOINT_DIR)
        if d.startswith("checkpoint-")
    ]
    existing_checkpoints.sort(key=lambda x: int(x.split("-")[-1]))

resume_checkpoint = existing_checkpoints[-1] if existing_checkpoints else None

if resume_checkpoint:
    print(f"\nMevcut checkpoint bulundu: {resume_checkpoint}")
    print("Eğitim bu checkpoint'ten devam edecek.")
else:
    print("\nYeni eğitim başlıyor.")

training_args = Seq2SeqTrainingArguments(
    output_dir=CHECKPOINT_DIR,

    # --- Süre ---
    num_train_epochs=CFG["num_epochs"],

    # --- Batch ---
    # T4 16 GB için:
    # batch 64 × seq 128 × fp16 × aktivasyonlar ≈ güvenli
    # OOM alırsan: batch_train=32, grad_accum=4 yap (etkin batch aynı)
    per_device_train_batch_size=CFG["batch_train"],
    per_device_eval_batch_size=CFG["batch_eval"],
    gradient_accumulation_steps=CFG["grad_accum"],
    # Etkin batch boyutu = 64 × 2 = 128

    # --- Optimizer ---
    learning_rate=CFG["learning_rate"],
    weight_decay=CFG["weight_decay"],
    warmup_steps=CFG["warmup_steps"],
    lr_scheduler_type=CFG["lr_scheduler"],

    # --- Precision ---
    # fp16=True → %50 bellek tasarrufu, %30 hız artışı (T4'te)
    # bf16 T4'te desteklenmez (A100'de olurdu)
    fp16=(DEVICE == "cuda"),

    # --- Değerlendirme & Checkpoint ---
    eval_strategy="epoch",              # Her epoch sonunda val yap
    save_strategy="epoch",              # Her epoch sonunda kaydet
    save_total_limit=CFG["save_total_limit"],
    load_best_model_at_end=True,        # Eğitim sonunda en iyi modeli yükle
    metric_for_best_model="bleu",       # BLEU'ya göre en iyiyi seç
    greater_is_better=True,

    # --- Generate ---
    predict_with_generate=True,         # Val'da BLEU için generate kullan
    generation_max_length=CFG["max_length"],

    # --- Logging ---
    logging_steps=200,                  # Her 200 adımda log yaz
    logging_dir=os.path.join(RESULTS_DIR, "logs"),
    report_to="none",                   # wandb/tensorboard kapalı

    # --- Hız ---
    dataloader_num_workers=2,           # Colab'da 2 worker güvenli
    dataloader_pin_memory=(DEVICE == "cuda"),

    # --- Diğer ---
)

# ==============================================================
# BÖLÜM 13: TRAINER OLUŞTURMA
# ==============================================================

# Transformers 5.x API: tokenizer= → processing_class=
# Transformers 4.x API: tokenizer=tokenizer (geriye uyumlu)
try:
    import inspect
    sig = inspect.signature(Seq2SeqTrainer.__init__)
    use_processing_class = "processing_class" in sig.parameters
except Exception:
    use_processing_class = False

trainer_kwargs = dict(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        log_cb,
        EarlyStoppingCallback(
            early_stopping_patience=2,      # 2 epoch BLEU artmazsa dur
            early_stopping_threshold=0.5,   # En az 0.5 BLEU artışı şart
        ),
    ],
)

if use_processing_class:
    trainer_kwargs["processing_class"] = tokenizer   # transformers 5.x
else:
    trainer_kwargs["tokenizer"] = tokenizer           # transformers 4.x

trainer = Seq2SeqTrainer(**trainer_kwargs)

# ==============================================================
# BÖLÜM 14: EĞİTİM
# ==============================================================

print("\n" + "=" * 60)
print("EĞİTİM BAŞLIYOR")
print("=" * 60)

steps_per_epoch = len(train_dataset) // (
    CFG["batch_train"] * CFG["grad_accum"]
)
total_steps = steps_per_epoch * CFG["num_epochs"]

print(f"Train örnekleri      : {len(train_dataset):,}")
print(f"Etkin batch boyutu   : {CFG['batch_train'] * CFG['grad_accum']}")
print(f"Epoch başına adım    : {steps_per_epoch:,}")
print(f"Toplam adım          : {total_steps:,}")
print(f"Device               : {DEVICE}")
print(f"fp16                 : {DEVICE == 'cuda'}")
print(f"Gradient checkpointing: açık")
print(f"Checkpoint'ten devam : {resume_checkpoint or 'Hayır (yeni başlangıç)'}")

if DEVICE == "cuda":
    print(f"Başlangıç GPU bellek : {torch.cuda.memory_allocated()/1024**3:.2f} GB")

print("\nEğitim başladı. Her epoch sonunda BLEU göreceksin.")
print("Colab oturumu kapansa bile checkpointler Drive'da kalır.\n")

start_time = time.time()

train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)

elapsed = time.time() - start_time
print(f"\nEğitim tamamlandı!")
print(f"Toplam süre  : {elapsed/60:.1f} dakika")
print(f"Train loss   : {train_result.metrics['train_loss']:.4f}")

# ==============================================================
# BÖLÜM 15: EN İYİ MODELİ KAYDET
# ==============================================================

print("\n" + "=" * 60)
print("EN İYİ MODELİ KAYDETME")
print("=" * 60)

trainer.save_model(CFG["best_model_dir"])
tokenizer.save_pretrained(CFG["best_model_dir"])

print(f"Model kaydedildi: {CFG['best_model_dir']}")
print("Dosyalar:")
for f in os.listdir(CFG["best_model_dir"]):
    size = os.path.getsize(os.path.join(CFG["best_model_dir"], f))
    print(f"  {f:<30} {size/1024/1024:.1f} MB")

# ==============================================================
# BÖLÜM 16: TEST SETİ DEĞERLENDİRMESİ
# ==============================================================

print("\n" + "=" * 60)
print("TEST SETİ DEĞERLENDİRMESİ")
print("=" * 60)

# GPU belleği temizle (eval için yer aç)
if DEVICE == "cuda":
    torch.cuda.empty_cache()
    gc.collect()

model.eval()

# Baseline modeli tekrar yükle (karşılaştırma için)
print("Baseline model yükleniyor...")
baseline_model = MarianMTModel.from_pretrained(CFG["model_name"]).to(DEVICE)
baseline_model.eval()

def batch_translate(sentences, mdl, batch_size=64, num_beams=4):
    """Cümle listesini batch'ler halinde çevirir."""
    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=CFG["max_length"]
        ).to(DEVICE)
        with torch.no_grad():
            out = mdl.generate(
                **inputs,
                num_beams=num_beams,
                max_length=CFG["max_length"],
                early_stopping=True,
            )
        results.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return results

# Test setinden örnek al
eval_df = test_df.sample(
    n=min(CFG["eval_samples"], len(test_df)), random_state=42
).reset_index(drop=True)

turkish_inputs = eval_df["turkish"].tolist()
english_refs   = eval_df["english"].tolist()

print(f"{len(turkish_inputs)} test örneği çeviriliyor...")

ft_preds = batch_translate(turkish_inputs, model,          CFG["batch_eval"], CFG["num_beams"])
bl_preds = batch_translate(turkish_inputs, baseline_model, CFG["batch_eval"], CFG["num_beams"])

# BLEU hesapla
ft_bleu = sacrebleu.corpus_bleu(ft_preds, [english_refs])
bl_bleu = sacrebleu.corpus_bleu(bl_preds, [english_refs])

print(f"\n{'Metrik':<25} {'Baseline':>10} {'Fine-tuned':>12} {'Fark':>8}")
print("-" * 58)
print(f"{'BLEU Score':<25} {bl_bleu.score:>10.2f} {ft_bleu.score:>12.2f} {ft_bleu.score-bl_bleu.score:>+8.2f}")
for i, n in enumerate(["1-gram", "2-gram", "3-gram", "4-gram"]):
    diff = ft_bleu.precisions[i] - bl_bleu.precisions[i]
    print(f"  {n} precision{'':<12} {bl_bleu.precisions[i]:>10.1f}% {ft_bleu.precisions[i]:>11.1f}% {diff:>+7.1f}%")

# ==============================================================
# BÖLÜM 17: ÖRNEK ÇEVİRİLER
# ==============================================================

print("\n" + "=" * 60)
print("ÖRNEK ÇEVİRİLER")
print("=" * 60)

# Bireysel BLEU hesapla
ft_ind = [sacrebleu.sentence_bleu(p, [r]).score for p, r in zip(ft_preds, english_refs)]
bl_ind = [sacrebleu.sentence_bleu(p, [r]).score for p, r in zip(bl_preds, english_refs)]

eval_df = eval_df.copy()
eval_df["ft_pred"]   = ft_preds
eval_df["bl_pred"]   = bl_preds
eval_df["ft_bleu"]   = ft_ind
eval_df["bl_bleu"]   = bl_ind
eval_df["improvement"] = eval_df["ft_bleu"] - eval_df["bl_bleu"]

def print_examples(df, sort_col, label, n=5, ascending=False):
    print(f"\n{label}:")
    rows = df.nsmallest(n, sort_col) if ascending else df.nlargest(n, sort_col)
    for _, row in rows.iterrows():
        print(f"  TR       : {row['turkish'][:70]}")
        print(f"  REF      : {row['english'][:70]}")
        print(f"  BASELINE : {row['bl_pred'][:70]}")
        print(f"  FİNE-TUNE: {row['ft_pred'][:70]}")
        print(f"  BLEU     : {row['ft_bleu']:.1f}")
        print()

print_examples(eval_df, "ft_bleu", "EN İYİ 5 ÇEVİRİ")
print_examples(eval_df, "ft_bleu", "EN KÖTÜ 5 ÇEVİRİ", ascending=True)
print_examples(eval_df, "improvement", "EN FAZLA İYİLEŞEN 5 ÖRNEK")

# ==============================================================
# BÖLÜM 18: SONUÇLARI KAYDET
# ==============================================================

print("=" * 60)
print("SONUÇLARI KAYDETME")
print("=" * 60)

# Epoch bazında validation logları
val_logs = [h for h in log_cb.history if "eval_bleu" in h]

# Ana sonuç dosyası
results = {
    "model":               CFG["model_name"],
    "device":              DEVICE,
    "train_samples":       len(train_dataset),
    "val_samples":         len(val_dataset),
    "test_eval_samples":   len(eval_df),
    "num_epochs":          CFG["num_epochs"],
    "batch_size_effective": CFG["batch_train"] * CFG["grad_accum"],
    "learning_rate":       CFG["learning_rate"],
    "train_runtime_min":   round(elapsed / 60, 1),
    "train_loss":          round(train_result.metrics["train_loss"], 4),
    "baseline_bleu":       round(bl_bleu.score, 4),
    "finetuned_bleu":      round(ft_bleu.score, 4),
    "bleu_improvement":    round(ft_bleu.score - bl_bleu.score, 4),
    "baseline_precisions": [round(p, 2) for p in bl_bleu.precisions],
    "finetuned_precisions":[round(p, 2) for p in ft_bleu.precisions],
    "validation_history":  val_logs,
    "sample_translations": eval_df.nlargest(10, "ft_bleu")[
        ["turkish", "english", "bl_pred", "ft_pred", "ft_bleu"]
    ].to_dict("records"),
}

with open(CFG["results_file"], "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

eval_df.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)

print(f"Sonuçlar kaydedildi: {CFG['results_file']}")
print(f"Tahminler kaydedildi: {RESULTS_DIR}/test_predictions.csv")

# ==============================================================
# BÖLÜM 19: GRAFİKLER
# ==============================================================

print("\nGrafikler üretiliyor...")

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# Grafik 1: Loss eğrisi
train_logs = [h for h in log_cb.history if "loss" in h and "eval_loss" not in h]
if train_logs and val_logs:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    steps  = [h["step"] for h in train_logs]
    losses = [h["loss"] for h in train_logs]
    axes[0].plot(steps, losses, color="#2196F3", alpha=0.7, linewidth=0.8, label="Train Loss")

    v_steps  = [h["step"] for h in val_logs]
    v_losses = [h["eval_loss"] for h in val_logs]
    axes[0].plot(v_steps, v_losses, "o-", color="#F44336", linewidth=2, markersize=6, label="Val Loss")
    axes[0].set_title("Train ve Validation Loss")
    axes[0].set_xlabel("Adım")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    epochs = [h.get("epoch", i+1) for i, h in enumerate(val_logs)]
    bleus  = [h["eval_bleu"] for h in val_logs]
    axes[1].plot(epochs, bleus, "s-", color="#4CAF50", linewidth=2, markersize=8)
    for x, y in zip(epochs, bleus):
        axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontsize=9)
    axes[1].set_title("Validation BLEU Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("BLEU")

    plt.tight_layout()
    path = os.path.join(CFG["figures_dir"], "training_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")

# Grafik 2: BLEU karşılaştırması
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

bars = axes[0].bar(
    ["Baseline", "Fine-tuned"],
    [bl_bleu.score, ft_bleu.score],
    color=["#90CAF9", "#1565C0"], width=0.4, edgecolor="white"
)
for bar, score in zip(bars, [bl_bleu.score, ft_bleu.score]):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{score:.2f}", ha="center", fontweight="bold", fontsize=13)
axes[0].set_title("BLEU Score Karşılaştırması")
axes[0].set_ylabel("BLEU Score")
axes[0].set_ylim(0, max(bl_bleu.score, ft_bleu.score) * 1.25)

x = np.arange(4)
w = 0.35
axes[1].bar(x - w/2, bl_bleu.precisions, w, label="Baseline",  color="#90CAF9")
axes[1].bar(x + w/2, ft_bleu.precisions, w, label="Fine-tuned", color="#1565C0")
axes[1].set_xticks(x)
axes[1].set_xticklabels(["1-gram", "2-gram", "3-gram", "4-gram"])
axes[1].set_title("N-gram Precision Karşılaştırması")
axes[1].set_ylabel("Precision (%)")
axes[1].legend()

plt.tight_layout()
path = os.path.join(CFG["figures_dir"], "bleu_comparison.png")
plt.savefig(path, bbox_inches="tight")
plt.close()
print(f"  → {path}")

# ==============================================================
# BÖLÜM 20: FİNAL ÖZET
# ==============================================================

print("\n" + "=" * 60)
print("EĞİTİM TAMAMLANDI — ÖZET")
print("=" * 60)
print(f"  Eğitim süresi      : {elapsed/60:.1f} dakika")
print(f"  Train loss         : {train_result.metrics['train_loss']:.4f}")
print(f"  Baseline BLEU      : {bl_bleu.score:.2f}")
print(f"  Fine-tuned BLEU    : {ft_bleu.score:.2f}")
print(f"  İyileşme           : +{ft_bleu.score - bl_bleu.score:.2f} BLEU")
print()
print("Kaydedilen dosyalar:")
print(f"  Model   → {CFG['best_model_dir']}")
print(f"  Sonuçlar→ {CFG['results_file']}")
print(f"  Grafikler → {CFG['figures_dir']}")
print()
print("Modeli indirmek için Colab'da çalıştır:")
print(f"  import shutil")
print(f"  shutil.make_archive('/content/model', 'zip', '{CFG['best_model_dir']}')")
print(f"  from google.colab import files")
print(f"  files.download('/content/model.zip')")
print("=" * 60)
