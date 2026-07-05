from transformers import pipeline

def main():
    # 1. Kaydedilen modelin klasör yolu
    model_path = "./egitilmis_model"
    
    print("Model yükleniyor...")
    
    # 2. Pipeline oluşturma:
    # "text-classification" (metin sınıflandırma) görevini seçiyoruz ve 
    # kendi eğittiğimiz modeli/tokenizer'ı hedef gösteriyoruz.
    classifier = pipeline("text-classification", model=model_path, tokenizer=model_path)
    
    # 3. Test etmek istediğimiz örnek yorumlar
    # (Model İngilizce veriyle eğitildiği için testler de İngilizce olmalı)
    ornek_yorumlar = [
        "I absolutely love this product! It works perfectly and the quality is amazing.",  # Kesinlikle pozitif
        "This is the worst thing I have ever bought. It broke on the first day.",        # Kesinlikle negatif
        "It's okay, not great but gets the job done for the price.",                     # Karışık/Nötr
        "Fast shipping and great customer service. Will buy again!"                      # Pozitif
    ]
    
    print("\n" + "="*50)
    print("TEST SONUÇLARI")
    print("="*50)
    
    # 4. Yorumları modelden geçirip sonuçları yazdırma
    for yorum in ornek_yorumlar:
        sonuc = classifier(yorum)[0]
        
        # amazon_polarity veri setinde genellikle LABEL_0 = Negatif, LABEL_1 = Pozitif'tir
        orijinal_label = sonuc['label']
        skor = sonuc['score']
        
        duzeltilmis_label = "POZITIF" if orijinal_label == "LABEL_1" else "NEGATIF"
        
        print(f"-> Yorum: {yorum}")
        print(f"=> Tahmin: {duzeltilmis_label} (Guven Skoru: %{skor * 100:.2f})")
        print("-" * 50)

if __name__ == "__main__":
    main()
