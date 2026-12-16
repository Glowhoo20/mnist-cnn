---
title: MNIST CNN İnteraktif Sunum
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# MNIST CNN — İnteraktif Yapay Zeka Sunumu

PyTorch ve Flask ile geliştirilmiş 6 adımlı interaktif Evrişimli Sinir Ağı (CNN) sunum ve el yazısı matematik formül çözücü uygulaması.

## Adımlar
1. **Veri Seti & Normalizasyon:** MNIST (60.000 eğitim / 10.000 test) örnekleri, piksel inceleyici ve sınıf dağılımı.
2. **Eğitim, MLP Kıyaslama & Overfitting:** 8 epoch CNN eğitimi (%99,28), klasik MLP karşılaştırması ve izole 50 epoch aşırı öğrenme deneyi.
3. **Değerlendirme:** 10×10 Karışıklık Matrisi, Precision/Recall/F1 tablosu ve hatalı tahminler.
4. **Canlı Test & Stres Testi:** Renkli çizimden 28×28 normalizasyona canlı tahmin, döndürme ve gürültü testi.
5. **CNN Ne Görüyor?:** Conv1 (32 filtre) ve Conv2 (64 filtre) özellik haritaları, renk skalası ve fareyle filtre deseni inceleyici.
6. **16 Sınıflı Formül Çözücü:** Bağlı bileşen segmentasyonu, Beam Search çözücü, AST hesaplama, silgi ve geri al araçları.
