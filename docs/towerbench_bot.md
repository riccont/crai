# TowerBench bot

[Home](../README.md) · [Models](../checkpoints/README.md)

[TowerBench](https://ofthevalley.cc/towerbench/) is a public ranking on the same simulator, with cards and towers at level 11. [hog26/bot.py](../hog26/bot.py) plays a saved version there, through Mastermind's own bot. Everything below runs on your computer: no model is sent anywhere.

## Choose the version

```powershell
$env:HOG26_MODEL = "checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt"
$env:JAVA_HOME = "<the Java 21 folder>"
$env:PYTHONPATH = ".;<crforge>/python"
```

Without `HOG26_MODEL`, the bot plays Mastermind v1.

## The official check

```powershell
.\.venv\Scripts\towerbench.exe test --bot hog26.bot:make --deck hog26/data/hog26.json `
  --install <crforge>/env/build/install/env --tables <card tables>
```

It plays two battles and looks for illegal moves, crashes, slow answers, and use of hidden information. Hog 2.6 Specialist v0.2 passes it, with one warning: in those two battles it never used the Hero Musketeer's ability.

## A local evaluation

```powershell
.\.venv\Scripts\towerbench.exe eval --bot hog26.bot:make --deck hog26/data/hog26.json --budget standard `
  --install <crforge>/env/build/install/env --tables <card tables>
```

It estimates a rating against some models of the ranking, which TowerBench downloads from their authors. The estimate can differ from the public ranking.
