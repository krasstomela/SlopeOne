# Nota

Bir şarkıdan piyano notası: YouTube linkini yapıştır ya da ses dosyası seç, birkaç dakika sonra piyano notası PDF olarak
hazır. Ev sunucusunda çalışır, iPhone'da ana ekrana eklenen bir web uygulamasıdır (Tracker gibi).

## Neler yapıyor

- **Üç mod**
  - **Melodi ve akorlar** (varsayılan, çalması en kolay): şarkıcının sesi şarkıdan ayrılır
    ([UVR](https://github.com/Anjok07/ultimatevocalremovergui)'nin Kim Vocal 2 modeliyle), söylenen melodi sağ ele,
    gitar/piyano eşliğinden bulunan akorlar sol ele yazılır; akor isimleri de notada görünür. Sözlü şarkılar için.
  - **Piyano cover:** herhangi bir şarkıyı (vokal, davul, gitar...) dolgun bir piyano aranjmanına çevirir.
    [Pop2Piano](https://github.com/sweetcocoa/pop2piano) modeliyle.
  - **Piyano kaydı:** kayıt zaten piyanoysa (YouTube'daki piyano cover'ları, piyano performansları) çalınanı birebir
    notaya döker. [Transkun](https://github.com/Yujia-Yan/Skipping-The-Frame-Level) modeliyle.
- Kaynak: YouTube (ya da yt-dlp'nin tanıdığı başka bir site) linki veya ses/video dosyası (mp3, m4a, wav, flac...)
- Sonuç: A4 **PDF** (iki porteli piyano notası: sağ el sol anahtarı, sol el fa anahtarı) ve uygulamanın içinde
  **Notayı dinle**: notada yazanı piyano sesiyle çalar. Ayrıca düzenlemek için **MusicXML** (MuseScore'da açılır) ve
  modelin çaldığı hâliyle **MIDI**
- Sorulacak bir şey yok: tempo, ton, ölçü (4/4 ya da vals gibi 3/4) ve ölçü başları sesten bulunur; notalar onaltılık
  ızgaraya oturtulur, vuruşları gizlemeyecek şekilde bağlanır, tona göre diyez/bemol yazılır
- İşler sırayla çalışır; ilerleme çubuğu ve kalan süre görünür, iş sürerken uygulamayı kapatabilirsin
- İngilizce (varsayılan) ve Türkçe arayüz, açık ve koyu mod

Nota bilgisayarla yazıldığı için kusursuz değildir: ölçü başı, el ayrımı ya da bazı ritimler elle düzeltme isteyebilir.
Bunun için MusicXML'i [MuseScore](https://musescore.org)'da açabilirsin.

## Süreler

İşlemcide (4 çekirdekli dizüstü) yaklaşık:

| Adım | 4 dakikalık şarkı |
| --- | --- |
| İndirme | birkaç saniye |
| Piyano kaydı (Transkun) | ~3 dakika |
| Melodi ve akorlar (ses ayırma dahil) | ~3 dakika |
| Piyano cover (Pop2Piano) | ~2-3 dakika |
| Nota ve PDF | birkaç saniye |

## Kurulum

Ev sunucusunda (Debian + Tailscale): [HOME-SERVER.md](HOME-SERVER.md).

## Geliştirme

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu torch torchaudio
uv pip install --python .venv/bin/python -r requirements-dev.txt
DATA_DIR=.data .venv/bin/python -m nota.server     # http://127.0.0.1:8788
.venv/bin/python -m pytest                          # RUN_SLOW=1 ile gerçek Transkun testi de çalışır
```

Sistemde `ffmpeg` ve `libcairo2` olmalı; dinleme için `fluidsynth` ve `fluid-soundfont-gm` (yoksa sadece
dinleme düğmesi çıkmaz).

### Yapı

| Yol | İçerik |
| --- | --- |
| `nota/server.py` | Web sunucusu: `web/` ve `/api` (işler, indirmeler), otomatik güncelleme |
| `nota/jobs.py` | İşler (`DATA_DIR/jobs/<id>/job.json`) ve onları sırayla çalıştıran işçi |
| `nota/pipeline.py` | Bir iş baştan sona, ayrı bir süreçte: indir, çöz, model, nota, PDF |
| `nota/fetch.py` | yt-dlp ile indirme, ffmpeg ile 44.1 kHz WAV |
| `nota/models.py` | Transkun, Pop2Piano ve vuruş bulma (Essentia) |
| `nota/separate.py` | Şarkıcının sesini ayırma (Kim Vocal 2, ONNX Runtime) |
| `nota/melody.py` | Sesten melodi (pYIN), eşlikten akorlar ve melodi + akor notası |
| `nota/notation.py` | Saniyelerdeki notalardan iki elli piyano partisyonu (ızgara, ölçü, ton, eller, bağlar) ve MusicXML |
| `nota/render.py` | MusicXML'den PDF (Verovio + cairosvg) |
| `nota/audio.py` | Notayı dinlemek için ses (FluidSynth + ffmpeg, AAC) |
| `web/` | Arayüz (Preact + htm, derleme adımı yok), metinler `web/strings/` |
| `deploy/` | Kurulum (`install.sh`) ve güncelleme (`update.sh`) betikleri |
| `tests/` | Testler |

## Lisanslar

Kod bu depodadır. Kullanılan modeller ve kütüphaneler kendi lisanslarıyla gelir: Transkun (MIT), Pop2Piano,
Kim Vocal 2 (Ultimate Vocal Remover'ın model deposundan), ONNX Runtime (MIT), Verovio (LGPL), Essentia (AGPL), music21 (BSD), Preact (MIT), htm (Apache-2.0), Nunito yazı tipi (OFL).
Uygulama kişisel kullanım içindir; indirdiğin şarkıların ve çıkan notaların telif hakkı eserin sahibine aittir.
