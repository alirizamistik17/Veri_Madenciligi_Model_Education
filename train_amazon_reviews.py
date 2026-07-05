# Kurulum için gerekli pip komutları (Terminalde çalıştırın):
# pip install transformers datasets torch pandas scikit-learn

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

def main():
    """
    Hugging Face Hub üzerinden Amazon yorumları veri setini çekerek,
    distilbert modelini eğiten ve kaydeden ana fonksiyon.
    """
    
    # ---------------------------------------------------------
    # 2. Veri Yükleme
    # ---------------------------------------------------------
    print("Veri seti yükleniyor...")
    # Hugging Face Hub üzerinden veri setini çekme
    # 'amazon_polarity' veri seti olumlu/olumsuz olarak ayrılmış 2 sınıflı bir metin veri setidir.
    dataset = load_dataset("amazon_polarity")

    # Yerel bir CSV dosyasından veri yükleme örneği (Aşağıdaki satırları ihtiyacınıza göre açabilirsiniz)
    # dataset = load_dataset("csv", data_files={"train": "train_reviews.csv", "test": "test_reviews.csv"})

    # ---------------------------------------------------------
    # 3. Tokenizasyon
    # ---------------------------------------------------------
    print("Tokenizer yükleniyor...")
    # 'distilbert-base-uncased' modeli hafif ve hızlı olduğu için tercih edildi
    tokenizer_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize_function(examples):
        """
        Gelen metin verilerini (content sütunu) token'lara ayırır.
        padding="max_length" ve truncation=True ile tüm metinlerin aynı uzunlukta (max 128) olmasını sağlar.
        """
        return tokenizer(examples["content"], padding="max_length", truncation=True, max_length=128)

    # ---------------------------------------------------------
    # 4. Veri Setini Küçültme
    # ---------------------------------------------------------
    print("Veri seti küçültülüyor ve tokenizasyon işlemi uygulanıyor...")
    # İlk denemede sistemin çökmemesi ve testin hızlı bitmesi için 
    # train (eğitim) setinden rastgele 1000 satır, test setinden 200 satır seçiyoruz.
    # shuffle(seed=42) veriyi rastgele ama tekrarlanabilir şekilde karıştırır.
    small_train_dataset = dataset["train"].shuffle(seed=42).select(range(1000))
    small_test_dataset = dataset["test"].shuffle(seed=42).select(range(200))

    # Tokenizasyon işlemini haritalayarak (map) tüm veri setine uyguluyoruz (batched=True ile hızlı işlenir)
    tokenized_train = small_train_dataset.map(tokenize_function, batched=True)
    tokenized_test = small_test_dataset.map(tokenize_function, batched=True)

    # ---------------------------------------------------------
    # 5. Model Eğitimi
    # ---------------------------------------------------------
    print("Model yükleniyor...")
    # Sınıflandırma modelini yükleme (Olumlu ve olumsuz olarak 2 sınıfımız olduğu için num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(tokenizer_name, num_labels=2)

    # Eğitim argümanlarını belirliyoruz (TrainingArguments)
    training_args = TrainingArguments(
        output_dir="./results",          # Ara sonuçların ve modelin kaydedileceği ana dizin
        num_train_epochs=1,              # Eğitim turu sayısı (Hızlı test için 1'de tutulmuştur)
        per_device_train_batch_size=8,   # Cihaz başına eğitim veri paketi boyutu
        per_device_eval_batch_size=8,    # Cihaz başına doğrulama veri paketi boyutu
        warmup_steps=50,                 # Öğrenme oranı için ısınma adımı
        weight_decay=0.01,               # Aşırı öğrenmeyi engellemek (overfitting) için ceza parametresi
        logging_dir='./logs',            # Logların kaydedileceği dizin
        logging_steps=10,                # Her 10 adımda bir log bas
        eval_strategy="epoch",           # Her epoch sonunda modeli test seti ile değerlendir
    )

    def compute_metrics(eval_pred):
        """
        Modelin değerlendirilmesi (evaluation) sırasında kullanılacak metrikleri hesaplar.
        Burada basitçe doğruluk (accuracy) oranı hesaplanmaktadır.
        """
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": (predictions == labels).mean()}

    # Trainer sınıfı ile eğitim sürecini yönetiyoruz
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )

    print("Model eğitimi başlatılıyor...")
    # Eğitimi başlatır
    trainer.train()

    # ---------------------------------------------------------
    # 6. Kayıt
    # ---------------------------------------------------------
    save_directory = "./egitilmis_model"
    print(f"Eğitim tamamlandı. Model ve Tokenizer '{save_directory}' klasörüne kaydediliyor...")
    
    # Eğitilmiş modeli ve tokenizer'ı belirtilen klasöre kaydeder
    model.save_pretrained(save_directory)
    tokenizer.save_pretrained(save_directory)
    
    print("İşlem başarıyla tamamlandı!")

if __name__ == "__main__":
    main()
