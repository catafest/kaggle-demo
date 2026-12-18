# kaggle-demo

Exemple și notebook-uri demo pentru Kaggle, corectate din notebook-urile private ale contului [catafest](https://www.kaggle.com/catafest).

## Notebook-uri

| Fișier | Ce face | Stare |
|---|---|---|
| `01-stereocrafter-video-2d-la-3d-demo.ipynb` | Conversie video 2D în stereoscopic 3D, în două etape: DepthCrafter, apoi StereoCrafter | Cod corectat, nerulat. Cere mediu special: Python 3.8 + CUDA 11.8 |
| `02-wan21-text-la-video-demo.ipynb` | Generare video din text cu Wan2.1-T2V-1.3B, 480×832, 33 cadre, 20 pași | Rulat cu succes pe Kaggle, 18 decembrie 2026 |
| `03-scope-camera-control-demo.ipynb` | Image-to-video cu traiectorie de cameră, SCoPE pe Wan2.2-I2V-A14B | Cod corectat, nerulat. Checkpoint ~67 GB, peste limitele Kaggle gratuit |

## Rezultat verificat

- `wan21-santa.mp4` — clip generat cu notebook-ul Wan2.1: 480×832, 33 cadre, ~2,2 s.
- Sesiune Kaggle măsurată: ~25 min, ~0,42 h din cota gratuită de 30 h GPU/săptămână.
- Setări care au funcționat pe T4: float16, `enable_sequential_cpu_offload`, VAE tiling/slicing.

## Detalii

`notebook-uri-kaggle.md` conține, pentru fiecare notebook: intrare, ieșire, cerințe, timp estimat sau măsurat, cost în cota Kaggle și stare.

## Rulare în Kaggle

1. Creează un notebook nou și importă fișierul `.ipynb`.
2. Settings → Accelerator → GPU.
3. Rulează celulele în ordine. Oprește-te la primul assert sau warning și citește mesajul.
4. Rezultatele se salvează în `/kaggle/working`. Descarcă-le din panoul Output înainte de închiderea sesiunii.

Niciun notebook nu conține tokenuri. Dacă un model cere licență acceptată, folosește Kaggle Secrets.
