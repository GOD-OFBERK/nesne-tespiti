# Nesne Tespiti Yapan Basit Bir Goruntu Isleme Kodu
# OpenCV (YuNet derin ogrenme modeli) ile yuz tespiti
# Gorkem Safa - 252809001 - MKBU261 Yapay Zekaya Giris

import cv2
import os

# 1. Dosya yollari (kod, model ve goruntu ayni klasorde)
klasor       = os.path.dirname(os.path.abspath(__file__))
model_yolu   = os.path.join(klasor, "yunet.onnx")      # YuNet yuz tespit modeli
goruntu_yolu = os.path.join(klasor, "insanlar.jpg")    # girdi goruntusu
cikti_yolu   = os.path.join(klasor, "sonuc.jpg")       # kutulanmis cikti

# 2. Goruntuyu oku
goruntu = cv2.imread(goruntu_yolu)
yukseklik, genislik = goruntu.shape[:2]
print("=== NESNE (YUZ) TESPITI ===")
print("Goruntu boyutu           :", genislik, "x", yukseklik, "piksel")

# 3. YuNet yuz tespit modelini olustur
#    create(model, config, giris_boyutu, skor_esigi, nms_esigi, en_fazla_aday)
dedektor = cv2.FaceDetectorYN.create(model_yolu, "", (genislik, yukseklik), 0.8, 0.3, 5000)
dedektor.setInputSize((genislik, yukseklik))

# 4. Yuzleri tespit et
_, yuzler = dedektor.detect(goruntu)
sayi = 0 if yuzler is None else yuzler.shape[0]
print("Tespit edilen yuz sayisi :", sayi)

# 5. Her tespit edilen yuzun etrafina yesil kutu ciz
if yuzler is not None:
    for yuz in yuzler:
        x, y, w, h = yuz[0:4].astype(int)
        cv2.rectangle(goruntu, (x, y), (x + w, y + h), (0, 255, 0), 3)

# 6. Goruntunun ustune toplam sayiyi yaz
cv2.putText(goruntu, "Tespit edilen yuz: " + str(sayi), (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)

# 7. Sonuc goruntusunu kaydet
cv2.imwrite(cikti_yolu, goruntu)
print("Kutulanmis sonuc kaydedildi :", cikti_yolu)
