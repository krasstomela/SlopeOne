# Ev sunucusuna kurulum (Debian + Tailscale)

Nota, Tracker'ın çalıştığı sunucuda onun yanında çalışır. Adres `https://<sunucu-adın>.<tailnet>.ts.net:8443` olur
(Tracker `:443`'te kalır, ikisi birbirine karışmaz). Sadece senin Tailscale'e bağlı cihazların erişir.
Hepsi Termius'tan yapılır; ilk kurulum indirmelerle birlikte 10-15 dakika sürer.

Tailscale'de MagicDNS ve HTTPS Tracker için zaten açık; başka bir ayar gerekmez.

## 1. İndir ve kur

Depo herkese açık olduğu için anahtar gerekmez:

```sh
git clone https://github.com/krasstomela/SlopeOne.git ~/nota
cd ~/nota && bash deploy/install.sh
```

- `sudo` şifre sorarsa kendi kullanıcı şifren.
- Depoyu özel yaparsan Tracker'daki gibi bir deploy key ekle (Tracker'ın HOME-SERVER.md'si, 1. adım) ve
  `git remote set-url origin github-nota:krasstomela/SlopeOne.git` ile adresi değiştir.

Betik şunları yapar:

1. `ffmpeg`, `libcairo2` ve dinleme için `fluidsynth` ile piyano sesleri (`fluid-soundfont-gm`, ~150 MB) yoksa kurar.
2. [uv](https://docs.astral.sh/uv/) ile `~/nota/.venv` içine Python 3.12 ortamı kurar. PyTorch'un sadece işlemci
   sürümünü indirir (ekran kartı sürümü birkaç GB daha tutardı). Toplam 2-3 GB yer kaplar.
3. Pop2Piano modelini (`~/.local/share/nota/cache/hf`) ve şarkıcının sesini ayıran modeli (~70 MB,
   `~/.local/share/nota/cache/models`) bir kere indirir.
4. `/etc/nota.env` ayar dosyasını ve `nota` adlı sistem servisini kurar.
5. `tailscale serve` ile 8443 portunda HTTPS'i açar.

Sonunda **adresi** yazar.

## 2. Telefona ekle

1. Tailscale açıkken Safari'de adresi aç, **Paylaş > Ana Ekrana Ekle**.
2. Ana ekrandaki **Nota** ikonundan aç. Dili sağ üstteki düğmeden değiştirebilirsin.
3. YouTube'da şarkıda **Paylaş > Bağlantıyı kopyala**, Nota'da **Yapıştır**, mod seç, **Notayı hazırla**.
4. Bitince **PDF'i aç**: Safari'nin PDF görüntüleyicisinden **Paylaş > Dosyalar'a kaydet** ya da yazdır.
   **Notayı dinle** ile notada yazanı piyano sesiyle dinleyebilirsin.

İş sürerken uygulamayı kapatabilirsin; iş sunucuda devam eder.

## Ayarlar

`/etc/nota.env`:

| Ayar | Varsayılan | Anlamı |
| --- | --- | --- |
| `PORT` | `8788` | Sunucunun yerel portu (Tailscale önünde) |
| `DATA_DIR` | `~/.local/share/nota` | İşler, notalar ve model önbelleği |
| `MAX_MINUTES` | `12` | En uzun şarkı (dakika) |
| `MAX_UPLOAD_MB` | `200` | En büyük yüklenen dosya |
| `AUTO_UPDATE` | `1` | 15 dakikada bir güncelleme |

Değiştirdikten sonra: `sudo systemctl restart nota`

## Günlük kullanım

- **Güncellemeler:** `main`'e gelen değişiklikleri sunucu 15 dakikada bir kendisi çeker. Sunucu kodu değiştiyse,
  çalışan iş bitince kendini yeniden başlatır. YouTube indiricisi (yt-dlp) de günde bir kez güncellenir. Hemen istersen:
  `cd ~/nota && bash deploy/update.sh && sudo systemctl restart nota`
- **Kayıtlar:** `journalctl -u nota -f`. **Durum:** `systemctl status nota`. **Yeniden başlat:** `sudo systemctl restart nota`
- **Bir işin ayrıntılı kaydı:** `~/.local/share/nota/jobs/<iş>/log.txt`
- **Notalar** `~/.local/share/nota/jobs` klasöründe durur; uygulamadan silinen iş klasörüyle birlikte silinir.
- **İşlemci:** bir iş çalışırken bütün çekirdekleri kullanır, ama düşük öncelikle (Tracker ve diğer servisler önce gelir).
  İşler aynı anda değil, sırayla çalışır.
- **YouTube indirmiyorsa** önce yt-dlp'yi güncelle:
  `~/.local/bin/uv pip install --python ~/nota/.venv/bin/python -U "yt-dlp[default]"`.
  Çoğu zaman YouTube'daki bir değişiklikten olur ve birkaç gün içinde yeni bir sürümle düzelir.

## Kaldırma

```sh
sudo systemctl disable --now nota
sudo rm /etc/systemd/system/nota.service /etc/nota.env
sudo tailscale serve --https=8443 off
rm -rf ~/nota ~/.local/share/nota
```
