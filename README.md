# local-tts-router

**Local, multi-model text-to-speech with automated round-trip quality gating.**

[![CI](https://github.com/Rodder5/local-tts-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Rodder5/local-tts-router/actions/workflows/ci.yml)

Runs several open-source TTS models fully offline, generates best-of-N candidates
per line, scores every candidate with a language-agnostic quality judge
(synthesize → transcribe → character error rate), and automatically keeps the
best one. It picks the engine that actually sounds right, per line, without a
human listening, which is exactly what you need when you support many languages
and voices on-device.

This is a small, self-contained demonstration of a pattern I built at production
scale for a full offline speech platform. It uses only public models and
public-domain text, no proprietary or community data.

## Write-ups

Two field notes explain the thinking behind this repo in depth:
[the round-trip CER gate](https://rodwoods.dev/posts/round-trip-cer/) (why and how), and
[the stale-judge incident](https://rodwoods.dev/posts/the-judge-was-stale/) (what happens
when the judge model quietly ages).

## Why it's structured this way

Modern on-device speech products don't ship one TTS model, they ship a *stack*
and route between them (fast vs high-quality, one language set vs another,
clone vs default). Two hard problems fall out of that:

1. **Which candidate is good?** You can't listen to every line in every language.
   So quality has to be *measured*: `judge.py` transcribes each candidate with
   Whisper and computes CER against the target text. Objective, automatic,
   language-agnostic. Run it on every model and every change.
2. **Which engine per line?** `router.py` races the available backends (and
   optional multiple seeds), scores them all with the judge, and returns the
   winner. Backends that aren't installed drop out gracefully.

The same harness scales from a handful of lines to a multi-language regression
suite, and the same routing logic is where a local-vs-cloud fallback decision
would live.

## Layout

```
tts_router/
  backends.py   # pluggable TTS engines behind one interface (MMS, Piper, XTTS-clone)
  judge.py      # Whisper round-trip CER, the language-agnostic quality gate
  router.py     # best-of-N across backends, keep the lowest-CER candidate
examples/run.py # end-to-end demo + scoreboard
tests/          # unit tests for the CER metric and routing logic
sample_lines.txt
```

CI (GitHub Actions) lints and runs the logic tests on every push. The tests
exercise the metric and the routing/selection behaviour with fake backends,
so they need no models and run in seconds; the real engines are exercised by
`examples/run.py` locally.

## Run it

```bash
pip install -r requirements.txt
python examples/run.py
```

Out of the box it runs **MMS-TTS** (Meta, ~1,100 languages, no reference audio)
with **best-of-3** candidates per line. Add more engines to the race by editing
`examples/run.py`:

```python
backends.append(CoquiBackend())                                     # English specialist
backends.append(PiperBackend("/path/to/voice.onnx"))                # offline single-speaker
backends.append(XTTSCloneBackend("/path/to/your_consented_ref.wav")) # zero-shot cloning
```

Real output (5 public-domain lines, en / es / fr / de):

```
backends in the race: ['mms']
[en] 'The quick brown fox jumps over the lazy dog.'
  winner: mms (CER 0.00)   scoreboard: mms:0.00  mms:0.00  mms:0.07
[es] 'El rápido zorro marrón salta sobre el perro perezoso.'
  winner: mms (CER 0.02)   scoreboard: mms:0.02  mms:0.04  mms:0.08
[fr] 'Le vif renard brun saute par-dessus le chien paresseux.'
  winner: mms (CER 0.21)   scoreboard: mms:0.21  mms:0.28  mms:0.28
[de] 'Der schnelle braune Fuchs springt über den faulen Hund.'
  winner: mms (CER 0.02)   scoreboard: mms:0.02  mms:0.02  mms:0.04
```

The best-of-N is doing real work: on the Spanish and French lines it discards the
weaker candidates and keeps the lowest-CER one. Adding a second engine is a
one-line change, and it joins the same race and scoreboard.

## Hear the gate work

`samples/` holds kept-vs-discarded pairs from the run above, same sentence, same
model, different seeds. The gate caught the difference without anyone listening:

| line | kept | discarded |
|------|------|-----------|
| en, "The quick brown fox..." | [CER 0.00](samples/en_kept_cer0.00.wav) | [CER 0.07](samples/en_discarded_cer0.07.wav) |
| es, "El rápido zorro..." | [CER 0.02](samples/es_kept_cer0.02.wav) | [CER 0.08](samples/es_discarded_cer0.08.wav) |

Download and listen to the English pair: the discarded candidate has an audible
glitch the winner doesn't. That is the point: the judge hears it so you don't
have to. (Audio generated with Meta MMS-TTS from public-domain text.)

## Notes

- **Data safety:** ships only public models and public-domain sentences. For the
  cloning backend, supply your *own consented* reference audio; nothing personal
  or third-party is included or committed.
- **Extending it:** adding a backend is one small class implementing `synth()`;
  swapping the judge for speaker-similarity or a MOS proxy is a drop-in.
- **Development:** designed and built by Rodney Woods, developed with AI-assisted
  tooling, the same way I build production systems: generative output, human
  architecture, and everything gated by tests, CI, and measured evaluation
  before it ships. This repo practices the pattern it demonstrates.
- A distillation of on-device, multi-model speech work from a larger offline
  speech platform.
