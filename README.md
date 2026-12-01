# 5-Amaliy Mashg'ulot: Shovqin va Tasodifiy Jarayonlar Tahlili

Ushbu loyiha 5-amaliy mashg'ulot topshiriqlarini Python tilida bajarish hamda natijalarni GitHub Pages orqali har qanday foydalanuvchi ochib ishlata oladigan interaktiv veb-laboratoriya ko'rinishida taqdim etish uchun tayyorlangan.

## Tarkibi

- `index.html` — GitHub Pages uchun to'liq mustaqil interaktiv veb-sayt (server talab qilmaydi)
- `main.py` — asosiy Python dasturi (CLI, barcha 20 ta variant va eksport)
- `signal_analyzer.py` — signal yaratish, shovqin modellari, SNR, FFT, Welch PSD, spektrogramma va avtokorrelyatsiya moduli
- `visualizer.py` — grafiklar va Signal Analyzer ko'rinishidagi tasvirlarni saqlash moduli
- `requirements.txt` — zarur Python kutubxonalari
- `natijalar/` — tayyor generatsiya qilingan grafiklar va CSV/JSON natijalar

## Python dasturini ishga tushirish

```bash
pip install -r requirements.txt
python main.py
```

Variant yoki shovqin turini tanlab ishga tushirish:

```bash
python main.py --variant 3 --noise-type pink --noise-amp 0.35
python main.py --all-variants
```

## GitHub Pages orqali ulashish

1. GitHub'da yangi repository yarating va ushbu papka ichidagi barcha fayllarni yuklang (`index.html` asosiy papkada bo'lishi kerak).
2. Repository ichida **Settings -> Pages** bo'limiga kiring.
3. **Source** qismidan **Deploy from a branch**, branch sifatida `main` va papka sifatida `/ (root)` ni tanlab **Save** tugmasini bosing.
4. Tayyor bo'lgan havolani (`https://<username>.github.io/<repo-name>/`) boshqa foydalanuvchiga yuboring — ular ham o'z signal/audio faylini yuklab, parametrlarini o'zgartirib, tahlil va eksport qila oladi.
