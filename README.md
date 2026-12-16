# ESA Lunar X-view

Per eseguire nuovi addestramenti su Google Colab, segui la
[guida Colab](GUIDA_COLAB.md): importazione da GitHub o ZIP, dataset su Drive,
configurazione, split geografico, benchmark e salvataggio dei risultati.

Il modello localizza un rover confrontando la sua panoramica a 360° con ritagli di una mappa lunare vista dall’alto. Ordina i ritagli per **similarità coseno** e usa il centro del primo come posizione stimata `(x, y)` in metri. Conserva anche i primi 10 candidati per un eventuale raffinamento locale.

## Schema a blocchi

Esempio con un batch di **32 coppie**. Nei tensori le ultime tre dimensioni indicano canali, altezza e larghezza. [RoverDataset](lunar_xview/dataset.py) divide il PNG originale in 8 settori da sinistra a destra e ridimensiona ciascun settore separatamente.

```text
    PANORAMICHE DEL ROVER                    RITAGLI DI MAPPA
       6965 × 706 px                          1024 × 1024 m
             │                                      │
     32 × 8 × 3 × 128 × 160                   32 × 3 × 224 × 224
             ↓                                      │
      256 × 3 × 128 × 160                           │
             ↓                                      ↓
    ┌─────────────────────────────────────────────────────────┐
    │    DINOv3 ViT-S/16 preaddestrato, condiviso e congelato │
    └─────────────────────────────────────────────────────────┘
             ↓                                      ↓
         256 × 384                               32 × 384
             ↓                                      │
        32 × 8 × 384                                │
             ↓ concat                               │
         32 × 3072                                  │
             ↓ proiezione panoramica                ↓ proiezione mappa
          32 × 256                               32 × 256
             ↓ normalizzazione L2                   ↓ normalizzazione L2
             Q ────────────────┐    ┌────────────── M
                               ↓    ↓
                       Q × Mᵀ → 32 × 32
                    un punteggio per coppia
                                 ↓
                    Loss contrastiva → scalare
```

Con `concat` gli 8 vettori da 384 valori vengono uniti in ordine. Con `mean` si calcola la loro media e la proiezione panoramica riceve `32 × 384`. In entrambi i casi il [modello](lunar_xview/model.py) allena solo le due proiezioni lineari.

## Addestramento e localizzazione

Lo [split geografico](outputs/splits.json) contiene 8.042 panoramiche di training e 2.162 di validazione. Una fascia di separazione di 1.024 m esclude altre 604 panoramiche. Per proteggere anche i quadrati decentrati che possono contenere un rover di validazione, il training usa **7.781 panoramiche**. Esclude 261 rover vicino al confine e limita i centri a y ≤ 4.094,5 m. Resta un pixel di margine rispetto al primo quadrato valido per la validazione. Lo split salvato rimane invariato.

- **Training.** A ogni epoca, ogni ritaglio ha il 25% di probabilità di essere centrato sul rover. Altrimenti si estrae uno spostamento uniforme fino a ±256 m per asse, limitato dai bordi della mappa e dal confine geografico. I parametri sono `centered_probability` e `max_offset_m`. Le coordinate del rover restano quelle del CSV.
- **Validazione.** Ogni panoramica viene confrontata con tutti i 9.920 centri della [griglia](lunar_xview/grid.py) di train, con passo di 128 m. Per 32 panoramiche si ottiene una matrice `32 × 9920`. Le coordinate reali servono solo a valutare le previsioni.

### Supervised Contrastive Loss simmetrica

Per ogni panoramica $i$, la [loss](lunar_xview/loss.py) confronta la posizione reale del rover con i centri dei ritagli del batch. La diagonale è sempre positiva. Anche altri ritagli possono contenere lo stesso rover.

| Coppie | Regola |
|---|---|
| Positive $P_i$ | Il rover $i$ è dentro il ritaglio $j$, inclusi i bordi (scarto ≤ 512 m per asse). |
| Ignorate | Il rover è fuori dal ritaglio $j$, ma i ritagli $i$ e $j$ si sovrappongono. |
| Negative $N_i$ | Il rover è fuori e i due centri dei ritagli distano almeno 1.024 m su almeno un asse. |

Con $B$ coppie nel batch, similarità coseno $S = QM^T$ e temperatura $\tau = 0{,}07$, la loss da panoramica a mappa è

$$
\ell(S) = -\frac{1}{B}\sum_{i=1}^{B}
\frac{1}{|P_i|}\sum_{j\in P_i}
\log\frac{\exp(S_{ij}/\tau)}
{\sum_{k\in P_i\cup N_i}\exp(S_{ik}/\tau)}
$$

Ogni positivo contribuisce individualmente alla media. Le coppie ignorate restano fuori dal denominatore. Per la ricerca inversa da mappa a panoramica si traspongono sia $S$ sia le maschere dei positivi e dei negativi. La media delle due direzioni dà un solo valore per batch.

$$
\mathcal{L} = \frac{\ell(S) + \ell(S^T)}{2}
$$

## Come leggere i risultati

La metrica principale è **Patch Accuracy@5**. Misura quanto spesso almeno uno dei cinque ritagli più simili contiene il rover, condizione utile per affinare la posizione all’interno di quelle aree.

| [Metrica](lunar_xview/metrics.py) | Cosa misura |
|---|---|
| Grid Accuracy | Quota di panoramiche per cui il primo candidato è il centro più vicino al rover. |
| Patch Accuracy@K | Quota di rover in almeno uno dei primi K quadrati (scarto ≤ 512 m su entrambi gli assi). |
| Recall@K a 100 m | Quota di rover entro 100 m da almeno uno dei primi K **centri**. |
| Accuracy@r | Quota di prime previsioni entro 50, 100, 250, 500 o 1.000 m. |
| Errore in metri | Distanza euclidea tra centro predetto e rover, riassunta con media, mediana e percentili. |
| Errore minimo della griglia | Distanza dal centro più vicino, anche con una scelta perfetta. |

Per le metriche @K si usano 1, 3, 5 e 10 candidati. Nella [prima prova di 5 epoche](outputs/train_concat_20261215_234956_738530/validation/metrics.json), il primo ritaglio conteneva il rover nel **5,32%** dei casi. Con cinque ritagli la quota saliva al **14,20%** (307 su 2.162). L’errore mediano era di **4.585 m**.

## Avvio in PowerShell

Dalla cartella principale, con la `.venv` attiva, i dati in `DATA/` e lo split già pronto, esegui il comando desiderato.

```powershell
python -m pip install -r lunar_xview/requirements.txt  # Dipendenze
python -m lunar_xview.verify_training                 # Due batch per concat e mean
python -m lunar_xview.train                           # Training con validazione a ogni epoca
python -m lunar_xview.validate                        # Ultimo checkpoint e grafici
```

La [configurazione](lunar_xview/config.json) usa Adam con learning rate `0.0001`, 8 worker e un massimo di 10 epoche. Dopo 5 epoche senza miglioramenti il training si ferma. A parità di Patch Accuracy@5 vince l’errore mediano più basso.

In `loss.csv` ogni batch registra il numero medio di positivi per rover (`mean_positives`), la quota con più positivi (`multi_positive_fraction`) e la quota di ritagli centrati (`centered_fraction`). Il terminale riassume i tre valori a fine epoca.

In `outputs/train_*/` trovi i log `loss.csv` e `validation.csv`, i pesi dell’ultima epoca (`checkpoint.pt`), la migliore Patch Accuracy@5 (`best_patch.pt`) e il minimo errore mediano (`best_distance.pt`). Per scegliere il modello da valutare usa `python -m lunar_xview.validate --checkpoint <percorso_file.pt>`.

## Esperimento con tutti i candidati della griglia di training

[`train_grid.py`](lunar_xview/train_grid.py) confronta ogni batch di 32 panoramiche
con tutti i **6.976 ritagli della griglia ammessi nella zona di training**. Usa gli
stessi 7.781 rover del training precedente. Con la configurazione attuale ci sono
63,21 positivi per rover in media (minimo 32, massimo 72); vicino al confine alcuni
positivi sono esclusi per proteggere la validazione. La validazione usa sempre
tutti i **9.920 candidati** e le stesse 2.162 panoramiche.

```powershell
python -m lunar_xview.train_grid
```

Di default DINO preaddestrato viene caricato dalla cache locale o scaricato, come
in `train.py`. Il parametro facoltativo `--encoder-checkpoint percorso.pt` permette
di recuperare soltanto i pesi di DINO congelato da un checkpoint locale; non riprende
un addestramento precedente. Le due proiezioni vengono
inizializzate da zero con il seed della configurazione. Le feature delle mappe e
delle panoramiche vengono estratte una volta, in piccoli batch, e salvate in
`features.pt` nella cartella della nuova prova. La griglia completa viene estratta
anche per la validazione, ma solo le feature dei ritagli ammessi entrano nella
loss di training. Il limite geografico conserva il margine fra i ritagli di
training e quelli positivi di validazione.

La loss mantiene la media delle log-probabilità dei positivi, con tre differenze
rispetto al training originale: candidati della griglia fissa, tutti i non positivi
ammessi usati come negativi (anche quelli parzialmente sovrapposti), e sola direzione
panoramica → mappa. La direzione inversa originale non si può applicare direttamente:
molti ritagli non contengono nessuno dei 32 rover nel batch. I valori della loss non
sono confrontabili fra le due prove: con molti positivi anche il suo minimo cambia.
Il confronto utile è sulle metriche di validazione; questo esperimento misura
l'effetto complessivo di questi cambiamenti.

Le cartelle `outputs/train_grid_*/` contengono configurazione, feature, checkpoint
compatibili con `lunar_xview.validate` e risultati per epoca. `validation.csv`
registra anche il tempo di training per epoca (esclusa estrazione e validazione)
e il picco di memoria CUDA allocata da PyTorch.

A fine epoca `train_grid` calcola anche le metriche sui 7.781 rover di training,
con pesi fermi e ricerca su tutti i 9.920 candidati, come in validazione.
`train_epoch_N/metrics.json` contiene tutte le metriche, incluse Patch Accuracy@K,
errore mediano e percentuale entro 100 m; nella stessa cartella vengono salvate
previsioni e candidati migliori. `validation.csv` riporta anche le colonne
`train_median_m`, `train_mean_m`, `train_patch_accuracy_1`, `train_patch_accuracy_5`,
`train_within_100m` e `val_within_100m`. I checkpoint includono `training_metrics`;
selezione del modello migliore e arresto anticipato continuano a usare la validazione.

La prima [prova completa](outputs/train_grid_concat_20261216_123315_878292/comparison.json)
di 10 epoche ha ottenuto il miglior risultato all'epoca 9: Patch Accuracy@5
**17,67%**, rispetto al **15,86%** del precedente modello, ed errore mediano
**4.067 m**, rispetto a **4.316 m**. L'estrazione delle feature ha richiesto circa
327 secondi; il training delle proiezioni circa 4 secondi per epoca (42 secondi
complessivi), con un picco di 370 MB allocati da PyTorch durante il training.
Questi tempi escludono validazione e salvataggio dei checkpoint. Il checkpoint
migliore è `outputs/train_grid_concat_20261216_123315_878292/best_patch.pt`.
È una singola esecuzione: il miglioramento di 1,80 punti percentuali non permette
di attribuire l'effetto a uno solo dei cambiamenti introdotti.

## Fine-tuning parziale di DINO

[`train_finetune.py`](lunar_xview/train_finetune.py) e un percorso separato:
allena gli ultimi **2 blocchi di DINOv3 ViT-S/16**, la normalizzazione finale e
le due proiezioni. I primi 10 blocchi e gli altri parametri DINO restano congelati.
`train.py` e `train_grid.py` mantengono il comportamento precedente.

```powershell
.\.venv\Scripts\python.exe -m lunar_xview.train_finetune --benchmark-steps 20
.\.venv\Scripts\python.exe -m lunar_xview.train_finetune --epochs 30
```

Il benchmark esegue 3 passi di riscaldamento e 20 passi misurati su dati reali.
Aggiorna i pesi solo in memoria, poi termina senza salvare checkpoint e senza
valutare l'intero dataset. `outputs/benchmark_finetune_*/benchmark.json` riporta
tempo per passo, stima del solo training per epoca e picco di memoria CUDA allocata
da PyTorch. La stima esclude la preparazione iniziale del mining, la valutazione
e il salvataggio dei checkpoint. Il training successivo riparte dai pesi iniziali.

Il [benchmark del 16 dicembre 2026](outputs/benchmark_finetune_concat_2blocks_20261216_131901_971415/benchmark.json)
sulla RTX 5050 Laptop da 8 GB, con i valori predefiniti e DINO recuperato dal
checkpoint grid (encoder ancora preaddestrato e congelato in quella prova), ha
misurato **0,435 secondi per batch** dopo il warmup, **1.655 MB** di picco CUDA
allocato e nessun aggiornamento saltato. La stima e **7,1 minuti di solo training
per epoca** (973 batch). Preparazione iniziale della banca: 16,6 secondi.
E un benchmark breve; non misura il tempo della valutazione completa o eventuali
variazioni di prestazioni durante un addestramento lungo.

### Campionamento e gradienti

Il batch predefinito contiene **8 panoramiche**. Per ciascuna si estraggono dalla
griglia ammessa **4 positivi, 8 negativi casuali e 8 negativi difficili**, senza
ripetizioni. Un positivo contiene il rover, bordi inclusi; tutti gli altri ritagli
ammessi sono possibili negativi, anche se parzialmente sovrapposti. La protezione
geografica resta quella di `train_grid`: 7.781 rover e 6.976 candidati di training
con la configurazione attuale. I candidati della zona di validazione non entrano
nel campionamento o nel mining.

I negativi difficili sono i candidati con maggiore similarita, esclusi tutti i
positivi e i negativi casuali gia scelti. Il mining usa le feature delle mappe
calcolate prima della prima epoca e aggiornate dopo ogni epoca; durante l'epoca
questa banca puo quindi essere meno aggiornata del modello. Serve **solo a scegliere
gli indici**. Le immagini selezionate e le panoramiche attraversano nuovamente DINO
con i pesi correnti e i gradienti attivi. Non si usano feature obsolete nella loss.

I ritagli condivisi fra panoramiche vengono elaborati una volta nel batch, ma ogni
panoramica usa nella loss soltanto i propri 20 candidati. La loss e la media delle
log-probabilita dei suoi 4 positivi, nella sola direzione panoramica verso mappa.
Si esegue un aggiornamento a ogni batch, compreso l'ultimo incompleto. La loss non
e numericamente confrontabile con quella calcolata sui 6.976 candidati di `train_grid`.

### Impostazioni e confronto con DINO congelato

Si usa AdamW, learning rate `1e-5` per DINO e `1e-4` per le proiezioni, weight decay
`0.01`, clipping dei gradienti a norma 1 e precisione mista con GradScaler su CUDA.
Gli ultimi due blocchi e la normalizzazione contengono **3.548.928 parametri**
allenabili. La banca di mining non riceve gradienti.

```powershell
# Controllo con lo stesso campionamento, optimizer e seed, ma encoder congelato
.\.venv\Scripts\python.exe -m lunar_xview.train_finetune --trainable-blocks 0 --epochs 30

# Eventuale riduzione della memoria
.\.venv\Scripts\python.exe -m lunar_xview.train_finetune --batch-size 4
```

Il controllo mantiene la stessa politica di campionamento; gli indici dei negativi
difficili possono divergere quando i due modelli apprendono rappresentazioni diverse.
Questo confronto aiuta a distinguere l'effetto del fine-tuning da quello del nuovo
campionamento e dell'optimizer rispetto a `train_grid`.

Le opzioni `--positives`, `--random-negatives`, `--hard-negatives`, `--encoder-lr`,
`--projection-lr` e `--weight-decay` permettono esperimenti successivi. Il parametro
`--image-batch-size` (32) limita le immagini per singolo forward DINO, ma le
attivazioni dei blocchi allenabili si conservano fino al backward: per abbassare
la memoria complessiva si riducono soprattutto `--batch-size` o i candidati per
panoramica. `--eval-batch-size` (16) controlla l'estrazione in valutazione.

Di default si carica DINO preaddestrato dalla cache o lo si scarica, con proiezioni
inizializzate da zero. `--encoder-checkpoint percorso.pt` carica soltanto DINO da
un checkpoint locale, non ripristina proiezioni o optimizer. Per confrontare due
prove bisogna usare la stessa sorgente iniziale. Il resume non e implementato.

### Metriche e checkpoint

A fine epoca tutte le feature di mappe, panoramiche di training e panoramiche di
validazione vengono **ricalcolate con i pesi correnti**, senza gradienti. Entrambi
gli split vengono valutati sui 9.920 candidati della griglia completa. Questa
valutazione ha un costo aggiuntivo, registrato separatamente dal training.

In `outputs/train_finetune_*/` si salvano `config.json`, `loss.csv`, `validation.csv`,
`train_epoch_N/` e `val_epoch_N/` con metriche e previsioni, `checkpoint.pt`,
`best_patch.pt` e `best_distance.pt`. I checkpoint includono encoder, proiezioni,
optimizer, scaler e metriche di entrambi gli split; si caricano anche con
`python -m lunar_xview.validate --checkpoint percorso.pt`.

La selezione principale usa Patch Accuracy@5 di validazione; a parita vince la
mediana minore, come negli altri training. Stop dopo 5 epoche senza miglioramento
o al limite di epoche indicato. Nessuna metrica di training decide i checkpoint
migliori. Il picco CUDA nel CSV riguarda il training, non la valutazione.

I controlli automatici si eseguono con:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Due encoder e configurazione dedicata

[`train_dual.py`](lunar_xview/train_dual.py) legge automaticamente
[`config_dual.json`](lunar_xview/config_dual.json). Usa due encoder indipendenti:
uno per gli otto settori delle panoramiche e uno per i ritagli della mappa. Il
modello e implementato in [`dual_model.py`](lunar_xview/dual_model.py).

Il default e **EfficientNet-B0 preaddestrato su ImageNet per entrambi i rami**,
con pesi iniziali identici ma senza parametri condivisi. Si allena l'ultimo stadio
e la testa dell'encoder di ciascun ramo, oltre alle due proiezioni. Ogni encoder
senza classificatore ha circa 4 milioni di parametri; questa dimensione non
garantisce una generalizzazione migliore di DINO. Il confronto va fatto sulle
metriche di validazione.

```powershell
# Legge config_dual.json; i valori si possono modificare direttamente nel file
.\.venv\Scripts\python.exe -m lunar_xview.train_dual

# Mostra gli stadi disponibili e quelli allenabili, senza scaricare pesi o allenare
.\.venv\Scripts\python.exe -m lunar_xview.train_dual --list-stages

# Benchmark di 20 passi misurati dopo 3 di warmup, senza salvare checkpoint
.\.venv\Scripts\python.exe -m lunar_xview.train_dual --benchmark-steps 20
```

### Cambiare gli encoder e gli strati allenabili

I campi principali del JSON sono:

```json
{
  "panorama_encoder": "efficientnet_b0.ra_in1k",
  "map_encoder": "efficientnet_b0.ra_in1k",
  "panorama_stages": "last:1",
  "map_stages": "last:1",
  "embedding_dim": 256
}
```

Questo e un estratto: mantenere gli altri campi del file completo. I due nomi
possono essere diversi e le dimensioni delle proiezioni si adattano automaticamente
alle feature prodotte da ciascun modello. Sono state verificate le architetture:

| Nome timm | Famiglia | Stadi numerati |
|---|---|---|
| `efficientnet_b0.ra_in1k` | EfficientNet-B0 | `0` fino a `6` |
| `resnet18.a1_in1k` | ResNet-18 | `0` fino a `3`, equivalenti a layer1 fino a layer4 |
| `mobilenetv4_conv_small.e2400_r224_in1k` | MobileNetV4 Conv Small | `0` fino a `4` |

Il codice gestisce i modelli timm compatibili delle famiglie EfficientNet,
MobileNet e ResNet; non accetta automaticamente qualsiasi architettura timm.
Le normalizzazioni devono coincidere con quelle del dataset. Per un modello
diverso verificare prima `--list-stages`.

| Valore di `panorama_stages` o `map_stages` | Effetto sul ramo |
|---|---|
| `"last:1"` | Ultimo stadio numerato e testa encoder, se presente |
| `"last:2"` | Ultimi due stadi e testa encoder |
| `"all"` | Tutti gli stadi, compreso quello iniziale |
| `"none"` | Encoder congelato; la sua proiezione resta allenabile |
| `"5,6,head"` oppure `["5", "6", "head"]` | Solo gli stadi indicati, se esistono in quel modello |

`stem` indica le convoluzioni iniziali; `head` la parte finale dell'encoder prima
della proiezione del progetto. In ResNet `head` non contiene parametri, essendo
stato rimosso il classificatore ImageNet. Gli stadi di una CNN non corrispondono
ai singoli blocchi transformer di DINO.

Per esempio, per usare EfficientNet sulle panoramiche e ResNet sulle mappe basta
cambiare `map_encoder` in `resnet18.a1_in1k`: `last:1` si adatta automaticamente.
I parametri da terminale sovrascrivono soltanto i valori esplicitamente indicati:

```powershell
.\.venv\Scripts\python.exe -m lunar_xview.train_dual --panorama-stages last:2 --map-stages last:1
.\.venv\Scripts\python.exe -m lunar_xview.train_dual --panorama-stages none --map-stages none
.\.venv\Scripts\python.exe -m lunar_xview.train_dual --map-encoder resnet18.a1_in1k --list-stages
```

Le statistiche correnti di BatchNorm restano congelate anche negli stadi allenabili,
per mantenere un comportamento coerente con batch piccoli e durante il mining.
Scala e bias di BatchNorm vengono allenati negli stadi selezionati.

### Impostazioni, metriche e risultati

Il JSON include batch size, epoche, patience, temperatura, numero di positivi e
negativi, learning rate, weight decay e dimensione degli embedding. `encoder_lr`
controlla entrambi gli encoder, `learning_rate` le due proiezioni. Per conservare
una prova separata si puo copiare il JSON e usare `--config percorso.json`.
I percorsi nel JSON sono relativi alla cartella del JSON; quelli da terminale
sono relativi alla directory corrente.

Il campionamento e quello di `train_finetune`: 4 positivi, 8 negativi casuali e
8 difficili per panoramica, con protezione geografica e aggiornamento della banca
di mining dopo ogni epoca. La banca sceglie gli ID, mentre le feature usate nella
loss vengono ricalcolate con i pesi correnti e i gradienti attivi.

Sono mantenute **tutte le metriche di training e validazione** sulla griglia
completa di 9.920 candidati. Le feature vengono ricalcolate a fine epoca per
entrambi gli split. Si salvano `train_epoch_N/metrics.json`, `val_epoch_N/metrics.json`,
previsioni, `loss.csv`, `validation.csv`, configurazione effettiva e checkpoint in
`outputs/train_dual_*/`. Selezione ed early stopping restano su Patch Accuracy@5
di validazione. Il benchmark termina prima della valutazione completa.

Il validatore riconosce automaticamente il nuovo tipo di checkpoint, senza
scaricare pesi:

```powershell
.\.venv\Scripts\python.exe -m lunar_xview.validate --checkpoint outputs/train_dual_NOME/best_patch.pt
```

Con `panorama_weights` e `map_weights` a `null`, i pesi preaddestrati vengono
caricati dalla cache o scaricati. Questi campi possono indicare due state dict
locali degli encoder senza classificatore, compatibili con i modelli scelti.
Le proiezioni vengono comunque inizializzate da zero: non si tratta di resume.
Per EfficientNet-B0 e disponibile il file locale
`outputs/pretrained/efficientnet_b0.ra_in1k.pt`, scaricato per la verifica.

Il [benchmark duale del 16 dicembre 2026](outputs/benchmark_dual_concat_p6-head_m6-head_20261216_172113_517106/benchmark.json)
con due EfficientNet-B0, batch da 8 e `last:1` su entrambi i rami ha misurato
**0,560 secondi per passo** dopo il warmup e **601 MB di picco CUDA allocato**,
senza aggiornamenti saltati. La stima del solo training e **9,1 minuti per epoca**,
esclusa la valutazione completa. I tempi del benchmark breve variano anche con
caricamento dei dati e carico della macchina: un encoder piu piccolo non implica
automaticamente un training piu veloce. Non e stato avviato un training completo.

## Esperimento TransGeo con DeiT preaddestrato

[`train_transgeo.py`](lunar_xview/train_transgeo.py) avvia un esperimento separato
con due encoder DeiT-Small distilled indipendenti, inizializzati con i pesi
ImageNet di DeiT, per panoramiche complete e ritagli della mappa. Il modello usa la testa DeiT per
produrre embedding normalizzati; le immagini panoramiche vengono ridimensionate
alla risoluzione configurata, senza dividerle in settori. Positional embeddings
dinamiche e gradient checkpointing consentono input non quadrati e limitano la
memoria richiesta.

```powershell
.\.venv\Scripts\python.exe -m lunar_xview.train_transgeo
.\.venv\Scripts\python.exe -m lunar_xview.train_transgeo --epochs 1 --batch-size 2
.\.venv\Scripts\python.exe -m lunar_xview.validate --checkpoint outputs/train_transgeo_NOME/best_patch.pt
```

La configurazione dedicata e [config_transgeo.json](lunar_xview/config_transgeo.json):
parte da pesi preaddestrati (`pretrained: true`), usa AdamW con warm-up e scheduling cosine, precisione mista,
accumulo dei gradienti e validazione a ogni epoca. Riutilizza lo split geografico
in `outputs/splits.json`, quindi `footprint_m` e `val_fraction` devono corrispondere
ai parametri con cui quello split e stato generato. Ogni esecuzione salva una nuova
cartella `outputs/train_transgeo_*/` con configurazione, metriche, log e checkpoint.

`panorama_trainable_blocks` e `map_trainable_blocks` impostano separatamente quanti
blocchi finali del transformer sbloccare, da `0` a `12`. Con `0` si allenano solo
le teste DeiT; con `12` si sblocca l'intero encoder, inclusi patch embedding e
token posizionali. Il valore predefinito `12` fa fine-tuning completo di entrambi.

Questa e una prima pipeline comparabile, non una riproduzione integrale di ogni
componente sperimentale del paper: il mining hard-negative usa la banca globale
gia presente nel progetto e la loss e quella multi-positiva della griglia. SAM,
ring mining e SoftTripletBiLoss non sono inclusi in questa prima versione. L'uso
dei pesi ImageNet e una scelta di questa pipeline, diversa dal training da zero
descritto nel paper lunare.
