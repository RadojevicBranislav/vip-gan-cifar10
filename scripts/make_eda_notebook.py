"""Generise Jupyter notebook za analizu skupa podataka (EDA)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = lambda s: nbf.v4.new_code_cell(s)
M = lambda s: nbf.v4.new_markdown_cell(s)
nb.cells = [
    M("# Analiza skupa podataka CIFAR-10\n\nSkup se koristi za treniranje GAN modela koji generise slike. "
      "Notebook obuhvata ucitavanje, validaciju, osnovnu deskriptivnu statistiku i vizualizacije. "
      "Transformacije (skaliranje na [-1, 1]) se cuvaju u `results/preprocessing.json` da bi pipeline bio reproduktivan."),
    C("import sys, json\nsys.path.insert(0, '..')\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
      "from torchvision.datasets import CIFAR10\nfrom gan.utils import set_seed\nset_seed(42)\n"
      "tr = CIFAR10('../data', train=True, download=True)\nte = CIFAR10('../data', train=False, download=True)\n"
      "Xtr, ytr, Xte, yte = tr.data, np.array(tr.targets), te.data, np.array(te.targets)\n"
      "print(Xtr.shape, Xte.shape, Xtr.dtype)"),
    M("## 1. Ucitavanje i validacija\nProveravamo oblik, tip, opseg vrednosti, nedostajuce podatke i duplikate."),
    C("checks = {\n 'oblik_train': Xtr.shape, 'oblik_test': Xte.shape, 'dtype': str(Xtr.dtype),\n"
      " 'min': int(Xtr.min()), 'max': int(Xtr.max()),\n 'nedostajuce_vrednosti': int(np.isnan(Xtr.astype(float)).sum()),\n"
      " 'broj_klasa': len(set(ytr.tolist())),\n}\n"
      "flat = Xtr.reshape(len(Xtr), -1)\nh = pd.util.hash_array(np.ascontiguousarray(flat[:, ::17]).view(np.uint8).reshape(len(flat), -1).sum(1))\n"
      "checks['duplikati_(grubi_heš_provere)'] = int(len(h) - len(set(h.tolist())))\npd.Series(checks)"),
    M("## 2. Raspodela klasa\nSkup je uravnotezen (po 5000 slika po klasi u trening skupu), sto je vazno jer generator treba da pokrije sve klase."),
    C("names = tr.classes\ncnt = pd.Series(ytr).value_counts().sort_index()\ncnt.index = names\n"
      "ax = cnt.plot.bar(color='#4c72b0', figsize=(7,3), title='Broj slika po klasi (trening)')\nplt.tight_layout(); plt.show()\ncnt"),
    M("## 3. Primeri slika"),
    C("fig, axs = plt.subplots(10, 10, figsize=(10, 10))\nfor c in range(10):\n    idx = np.where(ytr == c)[0][:10]\n"
      "    for j, i in enumerate(idx):\n        axs[c, j].imshow(Xtr[i]); axs[c, j].axis('off')\n    axs[c, 0].set_title(names[c], fontsize=8, loc='left')\n"
      "plt.tight_layout(); plt.show()"),
    M("## 4. Statistika piksela po kanalima\nSrednja vrednost i standardna devijacija po RGB kanalu; ocekuje se da budu slicne, "
      "a normalizacija na [-1, 1] odgovara `tanh` izlazu generatora."),
    C("stats = pd.DataFrame({'srednja': Xtr.reshape(-1,3).mean(0)/255, 'std': Xtr.reshape(-1,3).std(0)/255}, index=['R','G','B'])\nstats"),
    C("fig, ax = plt.subplots(1, 3, figsize=(12, 3))\nfor k, (n, col) in enumerate(zip('RGB', ['r','g','b'])):\n"
      "    ax[k].hist(Xtr[..., k].ravel()[::50], bins=64, color=col, alpha=.8); ax[k].set_title(f'Histogram kanala {n}')\nplt.tight_layout(); plt.show()"),
    M("## 5. Prosecna slika po klasi i korelacije"),
    C("fig, axs = plt.subplots(1, 10, figsize=(15, 2))\nfor c in range(10):\n    axs[c].imshow(Xtr[ytr == c].mean(0).astype(np.uint8)); axs[c].set_title(names[c], fontsize=7); axs[c].axis('off')\nplt.tight_layout(); plt.show()"),
    C("sub = Xtr[:5000].reshape(5000, -1).astype(float)\nbright = sub.mean(1)\nprint('Srednja svetlina slike: srednja %.1f, std %.1f' % (bright.mean(), bright.std()))\n"
      "corr = np.corrcoef(Xtr[:5000, :, :, 0].reshape(5000,-1).mean(1), Xtr[:5000, :, :, 2].reshape(5000,-1).mean(1))[0,1]\nprint('Korelacija srednjeg R i B kanala po slici: %.3f' % corr)"),
    M("## 6. Cuvanje transformacija (reproduktivan pipeline)\nJedina transformacija je skaliranje uint8 -> [-1, 1]. "
      "Za validaciju generisanih slika koristi se FID nad izdvojenim delom podataka."),
    C("prep = {'scale': 'x/127.5 - 1', 'range': [-1, 1], 'channel_mean': (Xtr.reshape(-1,3).mean(0)/255).tolist(),\n"
      "        'channel_std': (Xtr.reshape(-1,3).std(0)/255).tolist(), 'n_train': int(len(Xtr)), 'n_test': int(len(Xte))}\n"
      "json.dump(prep, open('../results/preprocessing.json', 'w'), indent=2)\nprep"),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/01_eda.ipynb")
print("ok")
