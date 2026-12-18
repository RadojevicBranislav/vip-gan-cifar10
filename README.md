# DCGAN generisanje slika na CIFAR-10

Domaci zadatak iz predmeta *Vestacka inteligencija sa primenama* (Master VIP, FTN Cacak).
Tema: **GAN, CIFAR-10 Image Generation**. Student: Branislav Radojevic, 593/2026.
Projekat je radjen 17-18. decembra 2026; istorija commit-ova prikazuje stvarni tok rada.

## Sta radi projekat
Trenira se GAN koji generise 32x32 slike u stilu CIFAR-10. Uporedjeno je 5 konfiguracija
(arhitektura, funkcija gubitka, augmentacija), hiperparametri su optimizovani, a rezultati
se vrednuju 3-fold unakrsnom validacijom i konacnim testom na zvanicnom test skupu.
Metrike: **FID** (manje je bolje) i **Inception Score** (vece je bolje). Matrica konfuzije i
ROC/PR krive ne primenjuju se na generativni model, pa se umesto njih prikazuju krive gubitaka,
FID tokom treniranja, vreme treniranja i inferencije i velicina modela.

## Struktura
```
gan/            moduli: data, models, losses, augment, config, train, evaluate, utils
scripts/        run_hpo.py, run_cv.py, train_final.py, make_report.py, plot_final.py, make_eda_notebook.py
notebooks/      01_eda.ipynb  (analiza skupa podataka)
results/        tabele (csv/md), grafici (png), json rezultati
```

## Pokretanje
```
python -m venv .venv && .venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/make_eda_notebook.py        # pa izvrsiti notebooks/01_eda.ipynb
python scripts/run_hpo.py --epochs 10      # optimizacija hiperparametara
python scripts/run_cv.py --epochs 20       # 3-fold CV za 5 konfiguracija
python scripts/train_final.py --config c5_dcgan_bce_augment --epochs 60
python scripts/make_report.py && python scripts/plot_final.py
mlflow ui --backend-store-uri sqlite:///mlflow.db   # pregled eksperimenata
```
Svi eksperimenti se beleze u MLflow (parametri, metrike po epohi, FID/IS, vreme, velicina modela,
slike uzoraka). Reproduktivnost: seed 42 za sve izvore slucajnosti, tacne verzije biblioteka u `requirements-lock.txt`,
FID u tabelama je racunat nad 5000 slika (medjuvrednosti u finalu nad 2000), sa istim seed-om generisanja.

## Podaci
CIFAR-10 (50.000 trening + 10.000 test slika, 10 klasa, uravnotezen). EDA je u
`notebooks/01_eda.ipynb`; jedina transformacija je skaliranje na [-1, 1] (`results/preprocessing.json`).

## Konfiguracije
| Oznaka | Opis |
|---|---|
| c1_dcgan_bce_base | DCGAN, BCE gubitak (osnova) |
| c2_dcgan_lsgan | isto, LSGAN gubitak |
| c3_dcgan_hinge_sn | hinge gubitak + spektralna normalizacija u diskriminatoru |
| c4_dcgan_small | manja mreza (ngf=ndf=32, nz=64) |
| c5_dcgan_bce_augment | BCE + diferencijabilna augmentacija (flip, translacija) |

## Optimizacija hiperparametara
Mreza `lr_d` x `beta1` na osnovnoj konfiguraciji (10 epoha, 20.000 slika, FID na izdvojenom delu):

|   lr_d |   beta1 |    fid |    is |   train_time_s |
|-------:|--------:|-------:|------:|---------------:|
| 0.0001 |     0   | 197.1  | 2.646 |           42.1 |
| 0.0001 |     0.5 | 195.89 | 2.427 |           47.8 |
| 0.0002 |     0   | 162.57 | 2.816 |           45.4 |
| 0.0002 |     0.5 | 195.84 | 2.66  |           46.6 |
| 0.0004 |     0   | 157.92 | 2.826 |           45.3 |
| 0.0004 |     0.5 | 209.44 | 2.251 |           45.4 |

Najbolje: **lr_d = 4e-4, beta1 = 0.0**; primenjeno na svih 5 konfiguracija. Prikaz: `results/hpo_heatmap.png`.

## 3-fold unakrsna validacija (20 epoha, 20.000 trening slika po preklopu)
| Konfiguracija | FID (sr. ± std) | IS (sr. ± std) | Vreme trenir. [s] | Parametri G | Velicina G [MB] |
|---|---|---|---|---|---|
| c1_dcgan_bce_base | 120.3 ± 5.1 | 3.88 ± 0.20 | 85 | 1,068,931 | 4.28 |
| c2_dcgan_lsgan | 439.4 ± 27.2 | 1.05 ± 0.02 | 83 | 1,068,931 | 4.28 |
| c3_dcgan_hinge_sn | 121.9 ± 3.2 | 3.41 ± 0.16 | 90 | 1,068,931 | 4.28 |
| c4_dcgan_small | 134.2 ± 5.1 | 3.51 ± 0.07 | 42 | 296,899 | 1.19 |
| c5_dcgan_bce_augment | 98.1 ± 10.9 | 4.11 ± 0.11 | 87 | 1,068,931 | 4.28 |

Grafici: `results/cv_comparison.png`, `results/learning_curves.png`; pojedinacni preklopi u `results/cv_folds.csv`.

Zapazanja:
- **c5 (augmentacija)** daje najbolji FID u proseku, ali sa vecim rasipanjem medju preklopima.
- **c2 (LSGAN)** je kolabirao u ovom podesavanju (FID oko 440, IS oko 1): sa visokom stopom ucenja i beta1 = 0
  diskriminator je preuzeo trku. Nije podesavan zasebno, pa ovaj rezultat vazi samo za izabrane hiperparametre.
- **c4 (manja mreza)** ima ~3.6x manje parametara i ~2x krace treniranje, uz FID vise za oko 14 poena od osnove.
- Vreme inferencije je zanemarljivo (oko 0.4 s za 5000 slika) za sve konfiguracije.

## Konacno treniranje
Najbolja konfiguracija (c5) trenirana je 60 epoha na celom trening skupu i vrednovana na zvanicnom test skupu (10.000 slika):

| Metrika | Vrednost |
|---|---|
| FID (test) | **46.9** |
| Inception Score | **6.05** |
| Vreme treniranja | ~15.3 min (RTX 3050 Laptop 6 GB) |
| Parametri G / D | 1.069.000 / 663.000 |

FID tokom epoha, sve sa 2000 uzoraka: 105 (10), 73 (20), 68 (30), 63 (40), 62 (50), 61 (60), vidi `results/final_curves.png`.
Vrednost 46.9 je sa 5000 uzoraka i nije uporediva sa ovim nizom, jer FID zavisi od broja uzoraka.
Uzorci: `results/final_c5_dcgan_bce_augment_samples.png`.

## Ogranicenja
- CV je radjen na podskupu od 20.000 slika i 20 epoha radi uporedivosti i brzine; konacni rezultat je na punom skupu.
- FID je racunat nad 5000 generisanih slika u svakoj evaluaciji (u CV nad izdvojenim preklopom, u finalu nad test skupom).
- Rezultati jednog seed-a; rasipanje je prikazano samo preko preklopa.
