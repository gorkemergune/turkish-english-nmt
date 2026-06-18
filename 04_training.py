"""
BÖLÜM 5: UYGULAMA - MarianMT Fine-Tuning
==========================================
Gereksinimler:
  pip install transformers sentencepiece sacrebleu torch sacremoses

Bu dosyayı çalıştırmadan önce:
  1. 01_data_cleaning.py çalıştır (train.csv, val.csv, test.csv oluşsun)
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import sacrebleu

# =============================================================================
# ADIM 1: CİHAZ SEÇİMİ  
# =============================================================================
if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    print("Apple Silicon MPS kullanılıyor")
else:
    DEVICE = "cpu"
    print("UYARI: CPU kullanılıyor. Yavaş olacak.")

# =============================================================================
# ADIM 2: MODEL VE TOKENİZER YÜKLEME
# =============================================================================
MODEL_NAME = "Helsinki-NLP/opus-mt-tr-en"

print(f"\nModel yükleniyor: {MODEL_NAME}")
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME)
model = model.to(DEVICE)

param_count = sum(p.numel() for p in model.parameters())
print(f"Model parametre sayısı: {param_count:,}")
print(f"Vocabulary boyutu: {tokenizer.vocab_size:,}")

# Baseline testi (fine-tune öncesi)
baseline_sentences = [
    "Merhaba, nasılsın?",
    "Tom eve döndü.",
    "Ben bilgisayar mühendisliği okuyorum.",
]
inputs = tokenizer(baseline_sentences, return_tensors="pt", padding=True).to(DEVICE)
with torch.no_grad():
    translated = model.generate(**inputs)
baseline_outputs = tokenizer.batch_decode(translated, skip_special_tokens=True)

print("\n=== BASELINE (Fine-tune ÖNCESİ) ===")
for tr, en in zip(baseline_sentences, baseline_outputs):
    print(f"  TR: {tr}")
    print(f"  EN: {en}")
    print()

# Baseline'ı kaydet
with open("baseline_translations.json", "w", encoding="utf-8") as f:
    json.dump([{"turkish": t, "english": e} for t, e in
               zip(baseline_sentences, baseline_outputs)], f, ensure_ascii=False, indent=2)

# =============================================================================
# ADIM 3: VERİ YÜKLEMESİ
# =============================================================================
print("Veri yükleniyor...")
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
test_df = pd.read_csv("test.csv")

print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

# QUICK_TEST = True  → 5.000 örnek, ~10 dk (test için)
# QUICK_TEST = False → tüm veri, ~2-3 saat (tam eğitim için)
QUICK_TEST = False

if QUICK_TEST:
    train_df = train_df.sample(n=5000, random_state=42)
    val_df = val_df.sample(n=500, random_state=42)
    print(f"[QUICK_TEST] Train: {len(train_df):,} | Val: {len(val_df):,}")

# =============================================================================
# ADIM 4: DATASET SINIFI
# =============================================================================
class TranslationDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        turkish = str(self.data.loc[idx, "turkish"])
        english = str(self.data.loc[idx, "english"])

        model_inputs = self.tokenizer(
            turkish,
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )

        # transformers 5.x: as_target_tokenizer() kaldırıldı,
        # hedef dil doğrudan tokenize edilir
        labels = self.tokenizer(
            text_target=english,
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

train_dataset = TranslationDataset(train_df, tokenizer)
val_dataset = TranslationDataset(val_df, tokenizer)

# =============================================================================
# ADIM 5: DATA COLLATOR
# =============================================================================
data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    label_pad_token_id=-100,
    pad_to_multiple_of=8,
)

# =============================================================================
# ADIM 6: METRİK FONKSİYONU
# =============================================================================
def compute_metrics(eval_preds):
    preds, labels = eval_preds

    labels = [
        [(l if l != -100 else tokenizer.pad_token_id) for l in label]
        for label in labels
    ]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
    return {"bleu": round(bleu.score, 4)}

# =============================================================================
# ADIM 7: EĞİTİM AYARLARI
# =============================================================================
training_args = Seq2SeqTrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_steps=500,
    lr_scheduler_type="cosine",
    gradient_accumulation_steps=2,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    greater_is_better=True,
    predict_with_generate=True,
    generation_max_length=128,
    logging_steps=100,
    logging_dir="./logs",
    report_to="none",
    # MPS ve CPU için fp16 kapalı (sadece CUDA'da açılır)
    # MPS transformers 5.x'te otomatik algılanır, use_mps_device parametresi artık yok
    fp16=(DEVICE == "cuda"),
    dataloader_num_workers=0,
)

# =============================================================================
# ADIM 8: LOG KAYDETME CALLBACK
# =============================================================================
from transformers import TrainerCallback

class LoggingCallback(TrainerCallback):
    def __init__(self):
        self.training_history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {"step": state.global_step}
            entry.update(logs)
            self.training_history.append(entry)

    def on_train_end(self, args, state, control, **kwargs):
        with open("training_history.json", "w") as f:
            json.dump(self.training_history, f, indent=2)
        print(f"\nEğitim geçmişi training_history.json dosyasına kaydedildi.")

logging_cb = LoggingCallback()

# =============================================================================
# ADIM 9: TRAINER
# =============================================================================
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,  # transformers 5.x: tokenizer → processing_class
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        logging_cb,
        EarlyStoppingCallback(early_stopping_patience=2),
    ],
)

# =============================================================================
# ADIM 10: EĞİT
# =============================================================================
print("\n" + "=" * 60)
print("EĞİTİM BAŞLIYOR")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Train örnekleri: {len(train_dataset):,}")
print(f"Batch boyutu (etkin): {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
total_steps = (len(train_dataset) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)) * training_args.num_train_epochs
print(f"Tahmini toplam adım: {total_steps:,}")
print("=" * 60)

train_result = trainer.train()

print("\n" + "=" * 60)
print("EĞİTİM TAMAMLANDI")
print("=" * 60)
print(f"Toplam süre : {train_result.metrics['train_runtime']:.0f} saniye ({train_result.metrics['train_runtime']/60:.1f} dakika)")
print(f"Son train loss: {train_result.metrics['train_loss']:.4f}")

# En iyi modeli kaydet
trainer.save_model("./marian-tr-en-best")
print("\nEn iyi model './marian-tr-en-best' klasörüne kaydedildi.")

# Validation geçmişini kaydet
print("\n=== VALIDATION SONUÇLARI ===")
for log in trainer.state.log_history:
    if "eval_bleu" in log:
        print(f"  Epoch {log.get('epoch', '?'):.0f} | Eval Loss: {log.get('eval_loss', 0):.4f} | BLEU: {log.get('eval_bleu', 0):.2f}")

# Özet metrikleri kaydet
summary = {
    "model": MODEL_NAME,
    "device": DEVICE,
    "train_samples": len(train_dataset),
    "val_samples": len(val_dataset),
    "epochs": training_args.num_train_epochs,
    "train_runtime_sec": train_result.metrics["train_runtime"],
    "train_loss": train_result.metrics["train_loss"],
    "log_history": trainer.state.log_history,
}
with open("training_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\ntraining_summary.json kaydedildi.")
print("\nSonraki adım: python 05_evaluation_and_inference.py")
