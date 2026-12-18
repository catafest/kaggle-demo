# Notebook-urile Kaggle ale lui Cătălin — ce fac, cât costă rularea

Data verificării: 18 decembrie 2026. Wan2.1 a fost rulat cu succes în aceeași zi (vezi secțiunea 2, valori măsurate); StereoCrafter și SCoPE rămân nerulate, cu timpi estimați. Notebook-urile din contul Kaggle au fost redenumite la 18 decembrie 2026, fără rulare și fără ștergeri; numele finale sunt cele de mai jos (lista Your Work poate întârzia la actualizare).

## Cotele gratuite Kaggle (verificat)

- Cotă GPU: **30 de ore/săptămână**, uneori mai mult, în funcție de cerere și resurse; se resetează săptămânal (documentația oficială Kaggle: https://www.kaggle.com/docs/efficient-gpu-usage).
- GPU actual: **2× NVIDIA Tesla T4, câte 16 GB VRAM**, 4 nuclee CPU, 29 GB RAM. P100 a fost retras la 15 septembrie 2026. Codul scris pentru un singur GPU folosește o singură placă T4 (16 GB), nu 32 GB cumulați.
- Sesiune: maximum **12 ore** pe GPU.
- Disc salvat: **20 GB** în `/kaggle/working`; spațiul din afara lui e temporar și dispare la închiderea sesiunii.
- Cost în cotă: **0 lei / 0 USD**. Peste cotă nu se plătește la Kaggle; se așteaptă resetarea sau se merge pe GPU cloud plătit.

Surse pentru specificații (rezumate din documentația Kaggle, verificate în octombrie–decembrie 2026): https://study.scholay.com/en/news/draft-253d5efd-56a5-43cf-8bea-2fd9200b9548/ și https://fastero.com/blog/kaggle-notebooks

## Rezumat costuri (estimări)

| Notebook corectat | Timp estimat total pe Kaggle | Încape în gratuit? | Cost Kaggle | Alternativă plătită estimată |
|---|---|---|---|---|
| 01 StereoCrafter 2D→3D | 0,5–1,5 ore, dacă mediul se instalează | Parțial: VRAM da, mediu riscant | 0, din cota de 30 h/săpt. | RTX 4090 ~0,89 USD/oră → ~0,5–1,5 USD/rulare |
| 02 Wan2.1 text→video | 0,5–1 oră | Da | 0, din cotă | RTX 4090 ~0,89 USD/oră → sub 1 USD/rulare |
| 03 SCoPE camera control | Nu realist pe T4 | Nu: disc + VRAM | 0, dar probabil eșuează | A100 80 GB ~2,09–2,19 USD/oră → ~2–4,5 USD/rulare de 1–2 ore |

Prețuri GPU cloud verificate pe web la 18 decembrie 2026, din pagina de prețuri RunPod citită de surse terțe în decembrie 2026 (RTX 4090 Secure Cloud 0,89 USD/oră; A100 PCIe 80 GB 2,09 USD/oră, A100 SXM 2,19 USD/oră; Community Cloud mai ieftin: 4090 0,34, A100 1,19–1,39 USD/oră). Prețurile se schimbă des; verifică înainte de orice închiriere. Surse: https://aistackguides.com/blog/runpod-pricing-2026 și https://diyai.io/ai-tools/hosting/runpod-pricing/

---

## 1. StereoCrafter — conversie video 2D în stereoscopic 3D

- **Fișier corectat:** `01-stereocrafter-video-2d-la-3d-demo.ipynb`
- **Originale Kaggle:** `notebookc71d987f35` + `notebooka4413340e6` (două ciorne aproape identice, ambele greșite ca text-to-image)
- **Nume final în Kaggle:** `stereocrafter-demo` (https://www.kaggle.com/code/catafest/stereocrafter-demo); duplicatul: `stereocrafter-demo-vechi` (https://www.kaggle.com/code/catafest/stereocrafter-demo-vechi)
- **Ce face:** ia un video 2D scurt și produce varianta stereoscopică 3D, în două etape oficiale: estimare adâncime + splatting (DepthCrafter), apoi inpainting stereo (StereoCrafter pe baza SVD).
- **Intrare:** video 2D scurt (ideal ≤5 s, ≤720p pentru demo), parametru `INPUT_VIDEO`; fără el, exemplul din repo.
- **Ieșire:** video stereoscopic `.mp4` în `/kaggle/working`.
- **Cerințe:** 3 seturi de greutăți (SVD img2vid-xt-1-1, DepthCrafter, StereoCrafter), în total ~22 GB pe disc (estimare din fork-uri publice); VRAM recomandat 12–16 GB, deci o placă T4 de 16 GB e la limită, dar plauzibilă cu segmente scurte (DepthCrafter cere ~12 GB la segmente de 40 de cadre, ~24 GB la 110 cadre, 1024×576).
- **Timp estimat:** descărcare greutăți 10–30 min + inferență câteva minute pentru un clip scurt (literatura raportează ~32 s pentru 16 cadre pe RTX 4090; pe T4, de câteva ori mai lent). Total estimat 0,5–1,5 ore cu instalare.
- **Cost estimat:** 0 pe Kaggle, din cotă. Plătit: ~0,5–1,5 USD pe RTX 4090.
- **Stare:** **necesită mediu special.** Proiectul oficial cere Python 3.8 + CUDA 11.8 și compilarea Forward-Warp; mediul Kaggle curent e mai nou, instalarea poate eșua. SVD e model cu licență de acceptat pe Hugging Face (fără token în cod; Kaggle Secrets dacă e nevoie). Codul e corectat, rularea nu e garantată pe Kaggle.

## 2. Wan2.1 T2V 1.3B — generare video din text

- **Fișier corectat:** `02-wan21-text-la-video-demo.ipynb`
- **Original Kaggle:** `notebook3345c4fbff` (doar descărca modelul, de două ori, fără generare; ultima rulare Failure)
- **Nume final în Kaggle:** `wan21-t2v-demo` (https://www.kaggle.com/code/catafest/wan21-t2v-demo)
- **Ce face:** generează un video scurt dintr-un prompt text, cu pipeline-ul oficial Diffusers (`WanPipeline`, VAE float32, restul **float16 pe T4**, `enable_sequential_cpu_offload`, VAE tiling/slicing).
- **Intrare:** prompt + prompt negativ, configurabile; parametri demo reduși: 480×832, 33 de cadre, 20 de pași.
- **Ieșire:** `wan21-demo.mp4` în `/kaggle/working`, afișat în notebook.
- **Cerințe:** modelul cere ~8,19 GB VRAM (verificat, model card oficial); încape pe o placă T4 de 16 GB. Descărcare de ordinul zecilor de GB cu cache (estimare).
- **Timp estimat:** referința oficială e ~4 minute pentru video 480p de 5 s pe RTX 4090; demo-ul are mai puține cadre și pași, dar T4 e mult mai lent și fără bfloat16 nativ. Estimare prudentă: 10–30 min inferență + 5–15 min descărcare/instalare, total 0,5–1 oră.
- **Cost estimat:** 0 pe Kaggle, din cotă; e cel mai realist de rulat gratuit. Plătit: sub 1 USD pe RTX 4090.
- **Stare:** **rulat cu succes pe 18.12.2026** (versiunea 2 „Wan2.1 Santa video” în Kaggle; clipul `wan21-santa.mp4`, 480×832, 33 cadre, ~2,2 s, 129.696 bytes, livrat în chat). Măsurat: sesiune ~25 min, cotă ~0,42h din 30h (~1,4%), model descărcat 28,4 GB, difuzie 4m30s, celulă totală 7m09s, VRAM vârf 12,5 GiB, RAM 27,5/30 GiB. Prima încercare cu bfloat16 + `enable_model_cpu_offload` a dat OutOfMemory; rețeta bună e float16 + sequential offload, salvată și în fișierul local.

## 3. SCoPE — image-to-video cu traiectorie de cameră

- **Fișier corectat:** `03-scope-camera-control-demo.ipynb`
- **Original Kaggle:** `notebook01590ad38b` (blocat: rula `inference.py` din directorul greșit)
- **Nume final în Kaggle:** `scope-demo` (https://www.kaggle.com/code/catafest/scope-demo)
- **Ce face:** generează video dintr-o primă imagine + prompt + traiectorie de cameră, pe baza Wan2.2-I2V-A14B; cazul demo `omni-misty-forest`, traiectoria `truck_right`, 81 de cadre.
- **Intrare:** caz predefinit din repo (sau imagine proprie + poses de cameră).
- **Ieșire:** `omni-misty-forest__truck_right.mp4`.
- **Cerințe:** checkpoint ~67 GB pe disc (verificat, model card oficial), mediu fixat PyTorch 2.9.1 CUDA 12.8 prin `uv sync`. Modelul de bază 14B are vârf de memorie raportat ~41,3 GB la 480p pe A100 (referința Wan2.2), mult peste 16 GB ai unui T4; offload-ul nu e garantat în scriptul oficial.
- **Timp estimat:** pe Kaggle, descărcarea de 67 GB depășește cei 20 GB salvați și probabil spațiul util al sesiunii; notebook-ul verifică ≥85 GB liberi și se oprește curat. Pe A100 80 GB: descărcare + mediu + inferență (referință ~13 min doar generarea 480p pe A100) = estimat 1–2 ore total.
- **Cost estimat:** pe Kaggle 0, dar **depășește gratuitul** ca disc și VRAM. Plătit: A100 80 GB la 2,09–2,19 USD/oră Secure Cloud → ~2–4,5 USD per rulare completă, plus eventual stocare.
- **Stare:** **cod reparat, dar nu realist pe Kaggle gratuit.** Recomandat doar pe GPU cloud cu ≥80 GB VRAM și disc mare, sau așteptat un mediu mai potrivit.

## Ce e verificat vs estimat

- **Verificat:** cota Kaggle 30 h/săptămână, T4 x2 16 GB, sesiune 12 ore, 20 GB salvați; VRAM Wan2.1 1.3B ~8,19 GB și ~4 min/5 s 480p pe RTX 4090; checkpoint SCoPE ~67 GB; prețurile RunPod citite în decembrie 2026.
- **Estimat:** timpii StereoCrafter/SCoPE și costurile plătite derivate. Wan2.1 are acum o rulare reală de calibrare (18.12.2026, mai sus).
