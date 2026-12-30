<p align="center">
  <img src="docs/assets/crai.png" width="240" alt="CRAI logo: golden letters on a blue shield, with a crown and crossed hammers">
</p>
<h1 align="center">CRAI</h1>
<p align="center"><strong>Un solo mazzo, giocato al meglio.</strong></p>
<p align="center">Allena un modello di Clash Royale su Hog 2.6 Cycle, offline, con PPO e partite contro sé stesso, partendo da un modello già forte.</p>
<p align="center"><a href="README.md">English</a> · <strong>Italiano</strong></p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL_3.0-blue.svg" alt="AGPL 3.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Learning-PPO-EE4C2C.svg" alt="PPO">
  <a href="https://github.com/voonhous/crforge"><img src="https://img.shields.io/badge/Simulator-crforge-2ea44f.svg" alt="Simulator: crforge"></a>
</p>
<p align="center">
  <a href="docs/getting_started.md">Installazione</a> ·
  <a href="docs/training.md">Allenamento</a> ·
  <a href="docs/training_history.md">Storia</a> ·
  <a href="checkpoints/README.md">Modelli</a> ·
  <a href="docs/architecture.md">Architettura</a> ·
  <a href="docs/towerbench_bot.md">Bot per TowerBench</a>
</p>

## Modelli pronti

Il primo modello, **Hog 2.6 Specialist v0.1**, è in allenamento e ha superato il round 500. Sarà incluso qui quando vincerà più di metà delle battaglie d'esame contro ognuno dei tre modelli forti.

**Hog 2.6 Specialist è un modello per un solo mazzo. Con Hog 2.6 fa già meglio di Mastermind v1, il modello da cui parte: 62,2% contro 40,0% nelle stesse 2.048 battaglie.**

La [storia dell'allenamento](docs/training_history.md) racconta come viene allenato e valutato.

Scegli **Hog 2.6 Specialist** per Hog Cycle, o [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1) per gli altri mazzi. I dettagli e la valutazione sono nella [guida ai modelli](checkpoints/README.md).

## Caratteristiche

- **Allenamento specializzato.** Una parte gioca sempre Hog 2.6, l'altra i venti mazzi della ladder.
- **Avversari forti.** Il modello stesso, le sue versioni vecchie, CRYPtonite, Mastermind, Ss-babaaini e GolemSmash v3.
- **Memoria anche mentre impara.** Le lezioni prendono pezzi interi di battaglia, con la memoria che aveva in gioco.
- **Un esame ogni 80 round.** Le stesse battaglie per ogni versione. La migliore viene tenuta, una molto peggiore viene annullata.
- **Basta una GPU modesta.** 768 battaglie alla volta in 6 GB, in BF16, o FP16 su schede come la T4.
- **Vede solo ciò che vede un giocatore.** L'elisir e la mano dell'avversario non sono tra i suoi dati.

**1 mazzo · 20 mazzi da affrontare · 19,4 milioni di parametri · 768 battaglie alla volta**

I mazzi della ladder e la loro frequenza vengono da [TowerBench](https://ofthevalley.cc/towerbench/).

## Come si allena

```mermaid
flowchart LR
    M[Mastermind v1] --> P[Modello Hog 2.6]
    P --> S[Battaglie in crforge]
    O[Versioni vecchie + modelli forti] --> S
    D[20 mazzi della ladder] --> S
    S --> C[Critico]
    C --> PPO[PPO]
    PPO --> P
    P --> E[Esame ogni 80 round]
    E -->|meglio| B[Versione migliore]
    E -->|molto peggio| R[Ritorno alla migliore]
    R --> P
```

La [guida all'architettura](docs/architecture.md) dice dove si trova ogni parte nel codice.

## Per iniziare

Su un computer nuovo segui la [guida all'installazione](docs/getting_started.md). Qui sotto c'è il riassunto.

**Servono:** Python 3.12, una GPU CUDA, Java 21, [crforge](https://github.com/voonhous/crforge) compilato con le sue tabelle delle carte, e Mastermind v1.
Le tabelle delle carte, che vengono dal gioco, e gli altri modelli non sono in questa repository.

Dalla cartella principale:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Scrivi in `.env` dove si trovano il simulatore e i modelli, poi controlla che ci sia tutto:

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
```

## Allenare e valutare

```powershell
.\.venv\Scripts\python.exe -m hog26.train --run runs/hog
```

Se lo riavvii, riparte dall'ultimo round. La [guida all'allenamento](docs/training.md) spiega le opzioni, il registro e come fermarlo.

Per confrontare la versione migliore di un allenamento con Mastermind nelle stesse battaglie:

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate runs/hog/best.pt Mastermind --games 256
```

Usa `--against` per gli avversari, `--level` per il livello delle carte e `--seed` per le battaglie. La [guida ai modelli](checkpoints/README.md#evaluation--valutazione) spiega come leggere i risultati. Per usare un modello in TowerBench c'è il [bot per TowerBench](docs/towerbench_bot.md).

## Guide

| Guida | Contenuto |
| --- | --- |
| [Installazione](docs/getting_started.md) | Requisiti, simulatore, modelli e `.env` |
| [Storia dell'allenamento](docs/training_history.md) | I modelli, tutti gli esami, i risultati e i limiti noti |
| [Allenamento](docs/training.md) | Round, avversari, esami, opzioni e registro |
| [Architettura](docs/architecture.md) | Mappa del codice, rete, critico e lezioni |
| [Modelli](checkpoints/README.md) | Scelta, caricamento e valutazione dei modelli |
| [Bot per TowerBench](docs/towerbench_bot.md) | Il controllo ufficiale e una valutazione locale a livello 11 |
| [Controlli](docs/validation.md) | Controlli dell'installazione, test e file della repository |

## Licenza

CRAI è un progetto indipendente e offline con licenza [AGPL-3.0](LICENSE), come Mastermind v1, © Mr-Badass2, di cui `hog26/mastermind.py`
segue il codice. GolemSmash, un avversario, è © willyy5, MIT; crforge è Apache-2.0; i mazzi della ladder e gli strumenti di valutazione sono di
[TowerBench](https://ofthevalley.cc/towerbench/), MIT. Vedi [NOTICE](NOTICE).

Solo per ricerca: non gioca mai nel gioco vero. Questo contenuto non è affiliato, approvato o sponsorizzato da Supercell.
