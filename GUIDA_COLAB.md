# Guida agli addestramenti Lunar X-view su Google Colab

Questa guida usa il codice presente nel progetto al 16 dicembre 2026. Il percorso
principale è `lunar_xview.train_dual`: due encoder EfficientNet-B0 indipendenti,
con gli ultimi due stadi e la testa allenabili. Alla fine trovi anche i comandi
per gli esperimenti DINO.

L'organizzazione proposta è: **codice da GitHub, dataset da Google Drive al disco
locale di Colab, risultati salvati su Drive**. Esegui le celle nell'ordine indicato;
le alternative e gli esperimenti facoltativi non vanno eseguiti tutti insieme.

## 1. Preparazione sul PC: cosa trasferire

Per addestrare servono:

| Elemento | Destinazione | Utilizzo |
|---|---|---|
| `lunar_xview/` | GitHub o ZIP del codice | Modelli, script e configurazioni |
| `lunar-x-view-starter-kit/geometry.py` | GitHub o ZIP del codice | Geometria importata dagli script |
| `tests/`, `README.md`, questa guida | GitHub o ZIP del codice | Controlli e documentazione |
| `train.zip` | Google Drive | Panoramiche, coordinate e mappa |
| `outputs/splits.json` | Google Drive, facoltativo | Conservare esattamente lo split esistente |
| Checkpoint precedenti | Google Drive, facoltativo | Valutazione o inizializzazione compatibile |

Non occorre caricare `.venv/`, `__pycache__/`, `DATA/` o tutti i vecchi `outputs/`
nel repository. `test.zip` non serve per questi training: la validazione usa una
porzione geografica dei dati etichettati di `train`.

Gli archivi locali verificati hanno queste dimensioni, in GB decimali:

| Archivio | ZIP | Contenuto estratto |
|---|---:|---:|
| `train.zip` | circa 29,44 GB | circa 29,44 GB |
| `test.zip` | circa 27,21 GB | circa 27,21 GB |

Il percorso sotto copia lo ZIP in Colab prima di estrarlo: servono circa **65 GB
liberi** iniziali per il solo train, compreso un margine. Verificheremo lo spazio
effettivo con una cella. Serve inoltre spazio sufficiente su Drive per archivio e
risultati.

### Preparare un repository GitHub

La cartella principale attuale non è un repository Git; lo starter kit contiene
invece una propria `.git`. Per evitare un repository annidato incompleto, prepara
una copia dedicata con il codice necessario. Questi comandi sono per **PowerShell
sul PC**, dalla cartella originale `Lunar X view`:

```powershell
$publishDir = Join-Path (Get-Location) "lunar-xview-colab-repo"
New-Item -ItemType Directory -Path $publishDir -ErrorAction Stop
Copy-Item -LiteralPath lunar_xview -Destination $publishDir -Recurse
Copy-Item -LiteralPath tests -Destination $publishDir -Recurse
Copy-Item -LiteralPath README.md,GUIDA_COLAB.md -Destination $publishDir
New-Item -ItemType Directory -Path "$publishDir/lunar-x-view-starter-kit"
Copy-Item -LiteralPath lunar-x-view-starter-kit/geometry.py,lunar-x-view-starter-kit/README.md -Destination "$publishDir/lunar-x-view-starter-kit"

@'
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
DATA/
outputs/
*.zip
*.pt
.env
'@ | Set-Content -Encoding ascii "$publishDir/.gitignore"

Set-Location $publishDir
git init
git add .
git status --short
git commit -m "Prepara Lunar X-view per Colab"
git branch -M main
```

Questa copia contiene solo la parte dello starter necessaria al training. Conserva
anche eventuali file di licenza dello starter quando distribuisci il codice.
Controlla l'elenco di `git status`: devono esserci codice e documentazione.

Su GitHub crea un repository vuoto, ad esempio `lunar-xview`, senza inizializzarlo
con README. Poi, sempre nella cartella di pubblicazione:

```powershell
git remote add origin https://github.com/TUO_UTENTE/lunar-xview.git
git push -u origin main
```

Sostituisci `TUO_UTENTE` e completa l'accesso GitHub richiesto dal tuo sistema.
Per gli aggiornamenti successivi, riporta prima nella copia di pubblicazione i
file modificati nel progetto originale, poi usa `git add`, `git commit` e `git push`.

### Alternativa senza GitHub

Comprimi il contenuto della cartella di pubblicazione in `progetto.zip`, così che
aprendo lo ZIP si vedano direttamente `lunar_xview/` e
`lunar-x-view-starter-kit/`. Caricalo su Drive accanto a `train.zip`.
Questa alternativa è utile anche se il repository è privato e non vuoi configurare
l'autenticazione Git nel notebook. Non inserire token GitHub nelle celle o negli URL.

## 2. Preparare Google Drive e Colab

Crea su Drive questa cartella e carica gli archivi con il browser:

```text
Il mio Drive/
└── LunarXView/
    ├── train.zip
    ├── progetto.zip       # solo se non usi GitHub
    └── splits.json        # facoltativo: copia di outputs/splits.json dal PC
```

Apri [Google Colab](https://colab.research.google.com/), crea un notebook e scegli
**Runtime → Cambia tipo di runtime → GPU**. Salva il notebook su Drive.
La disponibilità e il tipo di GPU possono variare: controlla l'hardware assegnato.
Il filesystem della macchina virtuale è temporaneo. [FAQ ufficiali Colab](https://research.google.com/colaboratory/faq.html)

**Cella 1 — monta Drive e definisci i percorsi:**

```python
from google.colab import drive
from pathlib import Path
import os
import shutil
import subprocess
import sys
import json

drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/LunarXView')
PROJECT = Path('/content/lunar-xview')
DATA_ROOT = Path('/content/DATA')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
```

## 3. Importare il progetto

Esegui **una sola** delle due alternative.

**Cella 2A — repository pubblico GitHub:**

```python
REPO_URL = 'https://github.com/TUO_UTENTE/lunar-xview.git'
if not PROJECT.exists():
    subprocess.run(['git', 'clone', REPO_URL, str(PROJECT)], check=True)
os.chdir(PROJECT)
subprocess.run(['git', 'log', '-1', '--oneline'], check=True)
```

La cella riutilizza un clone già presente. Per aggiornarlo, a training fermo:

```python
subprocess.run(['git', '-C', str(PROJECT), 'pull', '--ff-only'], check=True)
```

Per riprodurre una versione precisa puoi usare `git checkout HASH_COMMIT` nel
clone prima del training. Se il repository è privato, il clone anonimo non basta:
usa un accesso Git già configurato oppure l'alternativa ZIP qui sotto.

**Cella 2B — ZIP del codice su Drive:**

```python
import zipfile

PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(DRIVE_ROOT / 'progetto.zip') as archive:
    archive.extractall(PROJECT)
os.chdir(PROJECT)
```

Usa lo ZIP preparato da te. Se contiene una cartella contenitore aggiuntiva,
correggi `PROJECT` per puntare alla directory che contiene `lunar_xview/`.

**Cella 3 — controlla il codice e installa le dipendenze:**

```python
assert (PROJECT / 'lunar_xview/train_dual.py').is_file(), PROJECT
assert (PROJECT / 'lunar-x-view-starter-kit/geometry.py').is_file(), 'Manca geometry.py'
subprocess.run([
    sys.executable, '-m', 'pip', 'install',
    '-r', str(PROJECT / 'lunar_xview/requirements.txt')
], check=True)
```

Il progetto richiede `timm==1.0.32`; PyTorch e torchvision sono elencati senza un
vincolo di versione. Non aggiungere `--upgrade` alla cieca. Se l'installazione
richiede un riavvio del runtime, riavvia e riesegui le celle iniziali.

**Cella 4 — verifica GPU e importazioni:**

```python
import torch
import torchvision
import timm

print('Python:', sys.version)
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('timm:', timm.__version__)
assert torch.cuda.is_available(), 'Seleziona un runtime GPU prima di continuare'
print('GPU:', torch.cuda.get_device_name(0))
subprocess.run(['nvidia-smi'], check=True)
```

## 4. Importare ed estrarre il dataset

Il `train.zip` presente sul PC contiene già `train/`: va estratto dentro
`/content/DATA`, non dentro `/content/DATA/train`.

**Cella 5 — copia ed estrai sul disco locale:**

```python
import zipfile

source_zip = DRIVE_ROOT / 'train.zip'
local_zip = Path('/content/lunar_train.zip')
assert source_zip.is_file(), f'Carica prima {source_zip}'
DATA_ROOT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(source_zip) as archive:
    unpacked_bytes = sum(item.file_size for item in archive.infolist())
required_bytes = source_zip.stat().st_size + unpacked_bytes + 5_000_000_000
free_bytes = shutil.disk_usage('/content').free
print(f'Spazio libero: {free_bytes / 1e9:.1f} GB')
print(f'Spazio richiesto con margine: {required_bytes / 1e9:.1f} GB')
assert free_bytes > required_bytes, 'Spazio locale insufficiente per copia + estrazione'

shutil.copy2(source_zip, local_zip)
with zipfile.ZipFile(local_zip) as archive:
    archive.extractall(DATA_ROOT)
local_zip.unlink()  # elimina solo la copia temporanea, dopo estrazione riuscita
print('Dataset estratto in', DATA_ROOT)
```

Esegui questa cella una volta per macchina virtuale. Se i dati sono già estratti,
passa direttamente al controllo sotto. Copia ed estrazione possono richiedere
diversi minuti senza stampare progressi.

Con meno spazio locale puoi estrarre direttamente lo ZIP di Drive sostituendo la
copia e l'estrazione con `zipfile.ZipFile(source_zip).extractall(DATA_ROOT)`;
in quel caso il controllo dello spazio deve richiedere solo `unpacked_bytes` più
il margine. Il percorso con copia locale riduce gli accessi ripetuti a Drive.
Google consiglia archivi e dati estratti nella VM per evitare molte piccole letture
da Drive. [FAQ Colab: accesso ai dati](https://research.google.com/colaboratory/faq.html)

La struttura finale deve essere:

```text
/content/DATA/
└── train/
    ├── labels.csv
    ├── map/
    │   ├── map.png
    │   └── train_map_metadata.json
    └── panoramas/
        ├── 00001.png
        └── ...
```

**Cella 6 — controlla i file:**

```python
for relative in ['train/labels.csv', 'train/map/map.png', 'train/map/train_map_metadata.json']:
    assert (DATA_ROOT / relative).is_file(), f'Manca {relative}'
print('Panoramiche:', sum(1 for _ in (DATA_ROOT / 'train/panoramas').rglob('*.png')))
print((DATA_ROOT / 'train/labels.csv').read_text().splitlines()[:3])
```

Il CSV deve contenere `panorama_id,x,y`; gli ID devono corrispondere esattamente
ai nomi PNG, estensione compresa. Le coordinate sono in metri. Il codice controllerà
anche corrispondenza uno a uno, duplicati e limiti della mappa.

## 5. Creare la configurazione Colab

**Cella 7 — configurazione separata e output persistenti:**

```python
EXPERIMENT = 'dual_b0_last2_batch8'  # cambia nome per un esperimento distinto
EXPERIMENT_ROOT = DRIVE_ROOT / 'esperimenti' / EXPERIMENT
OUTPUT_ROOT = EXPERIMENT_ROOT / 'outputs'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
CONFIG = EXPERIMENT_ROOT / 'config_colab_dual.json'

cfg = json.loads((PROJECT / 'lunar_xview/config_dual.json').read_text())
cfg.update(
    data_root=str(DATA_ROOT),
    output_dir=str(OUTPUT_ROOT),
    batch_size=8,
    num_workers=2,
    image_batch_size=32,
    eval_batch_size=16,
    epochs=30,
    patience=5,
    panorama_weights=None,
    map_weights=None,
)
CONFIG.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
print(CONFIG)
print(json.dumps(cfg, indent=2))
```

Il JSON locale originale usa batch 16 e 8 worker. Qui partiamo con batch 8 e 2
worker da verificare sulla GPU e sulla RAM assegnate; non è una garanzia di memoria
sufficiente per ogni runtime. Restano `last:2` su entrambi i rami, settori da
240 × 192 pixel e mappe da 224 × 224.

I percorsi sono assoluti perché quelli relativi vengono risolti rispetto alla
cartella del JSON, che ora è su Drive. Con i pesi a `null`, `timm` scarica i pesi
preaddestrati al primo uso. Non servono checkpoint delle vecchie prove.

Gli output vengono scritti direttamente su Drive, con un costo di I/O. Un file
ancora in scrittura durante una disconnessione può essere incompleto.

## 6. Preparare lo split geografico

Gli script di training richiedono `splits.json` già presente nella directory
`output_dir`. Il clone GitHub da solo non lo crea.

**Cella 8 — importa lo split precedente oppure crealo:**

```python
from lunar_xview.config import load_config
from lunar_xview.dataset import RoverDataset

loaded_cfg = load_config(CONFIG)
split_path = OUTPUT_ROOT / 'splits.json'
previous_split = DRIVE_ROOT / 'splits.json'
if not split_path.exists():
    if previous_split.is_file():
        shutil.copy2(previous_split, split_path)
    else:
        RoverDataset(loaded_cfg).save_splits()

# Verifica anche che il CSV e i parametri corrispondano allo split salvato.
train_set = RoverDataset(loaded_cfg, split='train')
val_set = RoverDataset(loaded_cfg, split='val')
print('Train nello split:', len(train_set), '| Validazione:', len(val_set))
del train_set, val_set
```

Con il dataset attuale e i parametri originali: **8.042 train, 2.162 validazione,
604 nella fascia esclusa**. Il training con protezione geografica usa poi **7.781**
panoramiche: la differenza è prevista. I ritagli della griglia vengono generati
dal codice; non devi caricare un archivio di patch.

Se cambi dataset, `val_fraction` o `footprint_m`, usa una nuova cartella esperimento
e genera uno split coerente, senza importare quello vecchio. Per confrontare
modelli, conserva dataset, split e geometria uguali.

## 7. Verificare e avviare il training

**Cella 9 — controlla gli stadi, senza scaricare i pesi:**

```python
subprocess.run([
    sys.executable, '-m', 'lunar_xview.train_dual',
    '--config', str(CONFIG), '--list-stages'
], check=True)
```

**Cella 10 — benchmark breve su dati reali:**

```python
subprocess.run([
    sys.executable, '-u', '-m', 'lunar_xview.train_dual',
    '--config', str(CONFIG), '--benchmark-steps', '20'
], check=True)
```

Il benchmark prepara la banca delle mappe, esegue 3 passi di riscaldamento e 20
misurati, poi scrive `benchmark_dual_*/benchmark.json`. Non salva un modello
allenato. La stima del tempo per epoca esclude valutazione completa e salvataggi;
il primo avvio può richiedere anche il download dei pesi.

**Cella 11 — scegli la durata ed esegui:**

```python
EPOCHS = 1  # prima prova completa; imposta 30 per un nuovo training lungo
subprocess.run([
    sys.executable, '-u', '-m', 'lunar_xview.train_dual',
    '--config', str(CONFIG), '--epochs', str(EPOCHS)
], check=True)
```

La prova da un'epoca verifica anche valutazione e salvataggio, assenti nel benchmark.
Se poi riesegui con `EPOCHS = 30`, **parte un nuovo training dai pesi iniziali**;
non continua la prova da un'epoca. Ogni avvio crea una cartella con timestamp.
L'arresto anticipato è dopo 5 epoche senza miglioramento di Patch Accuracy@5.

Per cambiare parametri nel dual, modifica il JSON e riscrivi la cella 7 oppure
aggiungi opzioni esplicite al comando: la CLI prevale sui valori del JSON.

| Esperimento | Opzioni da aggiungere a `train_dual` |
|---|---|
| Ultimo stadio di ciascun encoder | `--panorama-stages last:1 --map-stages last:1` |
| Encoder congelati, sole proiezioni allenabili | `--panorama-stages none --map-stages none` |
| Meno memoria nel training | `--batch-size 4` |
| Meno memoria nella valutazione | `--eval-batch-size 8` |
| Nessun processo aggiuntivo per i dati | `--num-workers 0` |
| Learning rate degli encoder | `--encoder-lr 0.00001` |
| Learning rate delle proiezioni | `--projection-lr 0.0001` |

`--image-batch-size` limita le immagini per forward, ma le attivazioni allenabili
restano fino al backward. Per ridurre la memoria totale, agisci anzitutto sul batch
di panoramiche o sul numero di candidati. Cambiare i candidati cambia l'esperimento.

## 8. Leggere e conservare i risultati

I risultati sono già su Drive, in:

```text
LunarXView/esperimenti/dual_b0_last2_batch8/
├── config_colab_dual.json
└── outputs/
    ├── splits.json
    ├── benchmark_dual_.../
    └── train_dual_.../
        ├── config.json
        ├── loss.csv
        ├── validation.csv
        ├── checkpoint.pt
        ├── best_patch.pt
        ├── best_distance.pt
        ├── train_epoch_1/
        └── val_epoch_1/
```

`checkpoint.pt` rappresenta l'ultima epoca salvata; `best_patch.pt` il modello con
la migliore Patch Accuracy@5 di validazione; `best_distance.pt` quello con la
mediana dell'errore migliore. I checkpoint vengono salvati **dopo la valutazione
di fine epoca**, non dopo ogni batch.

**Cella 12 — mostra la tabella delle metriche:**

```python
import pandas as pd

runs = sorted(OUTPUT_ROOT.glob('train_dual_*'), key=lambda p: p.name)
assert runs, 'Nessun training trovato'
RUN = runs[-1]
print('Run selezionata:', RUN)
display(pd.read_csv(RUN / 'validation.csv'))
```

La cella seleziona l'ultima run; assegna `RUN` esplicitamente se vuoi un'altra prova.
Patch Accuracy@5 va massimizzata, l'errore mediano in metri va minimizzato.
Le accuracy nel CSV sono frazioni: `0.20` significa `20%`.

**Cella 13 — valutazione aggiuntiva e grafici del checkpoint migliore:**

```python
subprocess.run([
    sys.executable, '-u', '-m', 'lunar_xview.validate',
    '--checkpoint', str(RUN / 'best_patch.pt'),
    '--batch-size', '8', '--num-workers', '2'
], check=True)
```

Produce `validation_best_patch/` nella cartella della run. La valutazione durante
il training ha già salvato le metriche per epoca: questa cella è facoltativa.

Per documentare l'ambiente usato, salva anche le versioni e il commit:

```python
freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
(RUN / 'requirements_environment.txt').write_text(freeze, encoding='utf-8')
if (PROJECT / '.git').exists():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    (RUN / 'git_commit.txt').write_text(commit + '\n', encoding='utf-8')
```

## 9. Nuovi esperimenti e sessioni interrotte

Per un nuovo esperimento cambia `EXPERIMENT`, modifica i parametri desiderati,
riesegui configurazione e split, poi benchmark e training. Non occorre estrarre
nuovamente i dati se la macchina virtuale è ancora la stessa.

Dopo la sostituzione della VM devi rimontare Drive, importare il codice,
reinstallare le dipendenze ed estrarre i dati. I file già completati su Drive
restano disponibili. Riutilizzando gli stessi percorsi puoi valutare i checkpoint
salvati.

**Il resume completo non è implementato.** Rilanciare il comando crea una nuova
run. Aumentare `epochs` non ripristina automaticamente modello, optimizer ed epoca.
`--encoder-checkpoint` nei percorsi DINO carica solo l'encoder, e
`panorama_weights`/`map_weights` nel dual richiedono state dict dei singoli encoder
senza classificatore: non accettano direttamente il checkpoint completo della run.
In entrambi i casi le proiezioni ripartono da zero.

Il validatore legge `data_root` e `output_dir` dal checkpoint. Se sposti una prova
dal PC a Colab o viceversa, quei percorsi possono essere errati. Per una valutazione
in una destinazione diversa crea una **copia** del checkpoint con i due percorsi
aggiornati e rendi disponibile il suo `splits.json`; `validate` non offre opzioni
CLI per sovrascriverli. Non serve questa conversione se mantieni i percorsi Colab
usati nella guida.

## 10. Varianti DINO: training originale, griglia e fine-tuning

Questi script usano `config.json`, non `config_dual.json`. Prepara un altro file:

```python
DINO_ROOT = DRIVE_ROOT / 'esperimenti' / 'dino'
DINO_OUTPUT = DINO_ROOT / 'outputs'
DINO_OUTPUT.mkdir(parents=True, exist_ok=True)
DINO_CONFIG = DINO_ROOT / 'config_colab_dino.json'
dino_cfg = json.loads((PROJECT / 'lunar_xview/config.json').read_text())
dino_cfg.update(data_root=str(DATA_ROOT), output_dir=str(DINO_OUTPUT), num_workers=2)
DINO_CONFIG.write_text(json.dumps(dino_cfg, indent=2), encoding='utf-8')
if not (DINO_OUTPUT / 'splits.json').exists():
    RoverDataset(load_config(DINO_CONFIG)).save_splits()
```

Poi scegli **uno** dei percorsi seguenti. Queste sono celle Colab con comandi shell
(`!`); non sono comandi PowerShell.

```python
# DINO congelato, training originale sulle coppie di panoramiche e ritagli
!python -u -m lunar_xview.train --config "{DINO_CONFIG}" --num-workers 2
```

```python
# DINO congelato, proiezioni allenate su tutti i candidati ammessi della griglia
!python -u -m lunar_xview.train_grid --config "{DINO_CONFIG}" --epochs 30 --num-workers 2
```

```python
# Fine-tuning degli ultimi 2 blocchi DINO: prima un benchmark
!python -u -m lunar_xview.train_finetune --config "{DINO_CONFIG}" --batch-size 8 --num-workers 2 --benchmark-steps 20
```

```python
# Fine-tuning completo; nuova run indipendente dal benchmark
!python -u -m lunar_xview.train_finetune --config "{DINO_CONFIG}" --batch-size 8 --num-workers 2 --epochs 30
```

Nel training originale il numero di epoche si imposta nel JSON: `train` non ha
`--epochs`. `train_finetune` ha default CLI propri che prevalgono su vari campi
del JSON: passa esplicitamente batch, worker ed epoche come negli esempi.
`train_grid` salva anche `features.pt`, che richiede ulteriore spazio su Drive.

I pesi DINO sono scaricati al primo utilizzo. Se il provider richiede accesso,
completa l'autenticazione prevista dal modello oppure usa un tuo checkpoint
compatibile tramite `--encoder-checkpoint` nei percorsi che lo supportano.
Le loss dei diversi metodi non sono direttamente confrontabili: confronta le
metriche sullo stesso split di validazione.

## 11. Problemi frequenti

| Problema | Controllo o soluzione |
|---|---|
| `No module named lunar_xview` | Esegui `os.chdir(PROJECT)`; la directory corrente deve contenere `lunar_xview/`. |
| Manca `lunar-x-view-starter-kit.geometry` | Copia `geometry.py` nella cartella con il nome esatto, trattini inclusi. |
| Manca `labels.csv` | Controlla che il percorso sia `/content/DATA/train/labels.csv`, senza un livello `train` aggiuntivo. |
| Manca `splits.json` | Esegui la cella 8 con la stessa configurazione usata per il training. |
| Split incompatibile | CSV o geometria sono cambiati: prepara uno split nuovo in una cartella esperimento distinta. |
| `CUDA out of memory` nel training | Riduci `--batch-size`, poi valuta meno candidati; ripeti il benchmark. |
| Memoria GPU esaurita in valutazione | Riduci `--eval-batch-size` nel training o `--batch-size` in `validate`. |
| RAM di sistema esaurita / worker terminati | Riduci `num_workers` a 0 e verifica RAM e spazio disponibili. |
| Import torch/torchvision fallisce | Verifica le versioni installate e riparti da un runtime pulito se hai alterato l'ambiente; riesegui la cella 3. |
| Training sembra fermo dopo i batch | A fine epoca valuta train e validation sull'intera griglia, prima di salvare il checkpoint. |
| Errori I/O di Drive | Controlla quota e spazio Drive; mantieni le immagini sul disco locale. |
| Runtime disconnesso | Ricrea l'ambiente; controlla i salvataggi completati su Drive. Non c'è resume automatico. |

Il flusso per ogni nuova sessione è: **GPU → Drive → codice → dipendenze → dati →
configurazione → split → benchmark → training → lettura dei risultati**.
