# Models · Modelli

[English home](../README.md) · [Home italiana](../README.it.md) · [Training / Allenamento](../docs/training.md) · [Training history / Storia](../docs/training_history.md)

CRAI trains a **specialist for one deck, 2.6 Hog Cycle**. The first version, v0.1, is still being trained and is not in this folder yet.

CRAI allena uno **specialista per un solo mazzo, Hog 2.6**. La prima versione, la v0.1, è ancora in allenamento e non è ancora in questa cartella.

## Checkpoint selection · Scelta del modello

| Model / Modello | Use / Uso | File |
| --- | --- | --- |
| Hog 2.6 Specialist v0.1 | Hog 2.6 Cycle only / Solo Hog 2.6 | In training: best version so far from round 480 / In allenamento: la migliore finora è del round 480 |

It is published when it wins more than half of its exam battles against each of Mastermind v1, Ss-babaaini and GolemSmash v3. The [training history](../docs/training_history.md) has every exam.

Sarà pubblicato quando vincerà più di metà delle battaglie d'esame contro ognuno fra Mastermind v1, Ss-babaaini e GolemSmash v3. Tutti gli esami sono nella [storia dell'allenamento](../docs/training_history.md).

Its deck is Hog Rider, Hero Musketeer, Evolved Cannon, Fireball, The Log, Evolved Skeletons, Ice Golem, and Ice Spirit. For any other deck, use [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), the model it starts from.

Il suo mazzo è Domatore di cinghiali, Moschettiere Eroe, Cannone Evo, Palla di fuoco, Tronco, Scheletri Evo, Golem di ghiaccio e Spirito del ghiaccio. Per ogni altro mazzo usa [Mastermind v1](https://github.com/Mr-Badass2/mastermind-v1), il modello da cui parte.

## Local inference · Uso locale

```powershell
.\.venv\Scripts\python.exe tools/check_install.py
$env:HOG26_MODEL = "runs/hog/best.pt"
```

`hog26.bot:make` then plays that version, one decision at a time. See the [TowerBench bot](../docs/towerbench_bot.md) for complete commands.

A quel punto `hog26.bot:make` gioca quella versione, una decisione alla volta. I comandi completi sono nella guida al [bot per TowerBench](../docs/towerbench_bot.md).

## Evaluation · Valutazione

```powershell
.\.venv\Scripts\python.exe -m hog26.evaluate runs/hog/best.pt Mastermind --games 256
```

Each version plays Hog 2.6 against strong models with the ladder's decks. All versions play the same battles, half from each side.

Ogni versione gioca Hog 2.6 contro modelli forti con i mazzi della ladder. Tutte giocano le stesse battaglie, metà da ogni lato.

| Option / Opzione | Contents / Contenuto |
| --- | --- |
| `--against` | Opponents: `Mastermind`, `Ss`, `v3`, `CRYPtonite` / Avversari |
| `--games` | Battles against each one / Battaglie contro ognuno |
| `--level` | Level of cards and towers / Livello di carte e torri |
| `--seed` | Which battles / Quali battaglie |

Compare versions only with the same battles, level and opponents. Report the number of battles and the opponent with any win rate.

Confronta le versioni solo con le stesse battaglie, lo stesso livello e gli stessi avversari. Insieme a una percentuale scrivi sempre il numero di battaglie e l'avversario.

## Training · Allenamento

Follow the [training guide](../docs/training.md). To put the best version of a run in this folder:

Segui la [guida all'allenamento](../docs/training.md). Per mettere in questa cartella la versione migliore di un allenamento:

```powershell
.\.venv\Scripts\python.exe tools/export_checkpoint.py runs/hog
```

Published files are identified by SHA-256 in [manifest.json](manifest.json). They have the form of Mastermind's file and load with `weights_only=True`, so opening one runs no code. Like Mastermind v1, © Mr-Badass2, they are under [AGPL-3.0](../LICENSE).

I file pubblicati sono identificati dal loro SHA-256 in [manifest.json](manifest.json). Hanno la forma del file di Mastermind e si caricano con `weights_only=True`, quindi aprirli non esegue codice. Come Mastermind v1, © Mr-Badass2, hanno licenza [AGPL-3.0](../LICENSE).
