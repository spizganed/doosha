# Scores against the teacher

`train/samples.sh` makes the 5 test sentences of `test.jsonl` from a checkpoint (CPU). `train/score.py` compares them with the teacher clips. The numbers are means over the 5 sentences.

- UTMOS: utmos22_strong (SpeechMOS), 1 to 5, higher is better.
- WER: Whisper small.en word error rate.
- CPP: cepstral peak prominence on voiced frames (60 to 500 Hz). Higher means cleaner harmonics.
- MFCC: mean MFCC distance to the teacher clip after DTW (coefficients 1 to 24). Lower is closer.
- Bands: energy share in dB minus the teacher, for 0-150, 150-300, 300-800, 800-2000, 2000-5000 and 5000-12000 Hz.
- HFq: energy share above 5 kHz in the quietest 30 % of the speech frames.
- Flat: spectral flatness at 1 to 5 kHz in the loudest 30 % of the frames. Higher is noisier.
- Kurt: kurtosis above 6 kHz on the louder frames. Speech pulses there with the voice (high); steady hiss is near 3.
- Detail: frame-to-frame change of the log mel above 2 kHz, against the teacher (1 = the same; lower = smoothed, "airbrushed").
- Spk: speaker similarity, the cosine of WavLM x-vectors (microsoft/wavlm-base-plus-sv) against the teacher clip of the same sentence (teacher = 1).
- F0 range: 5th to 95th percentile of the pitch, in semitones. Dur: speech time in seconds.

| Model | Step | UTMOS | WER | CPP | MFCC | Bands (dB) | HFq | Flat | F0 range | Dur |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| teacher | - | 4.52 | 4.3 % | 1.42 | 0 | 0 0 0 0 0 0 | 25.7 % | 0.073 | 9.0 st | 4.13 s |
| full | 48500 | 3.75 | 4.3 % | 1.21 | 40.5 | -1.7 +0.9 -2.1 -0.4 -0.9 -0.6 | 19.6 % | 0.085 | 6.7 st | 3.88 s |
| p4 | 33314 | 3.74 | 7.1 % | 1.11 | 38.6 | +0.9 +0.6 -1.2 -0.6 -1.5 +0.0 | 22.2 % | 0.090 | 8.3 st | 3.96 s |
| harm | 53000 | 3.99 | 2.9 % | 1.17 | 38.9 | -3.3 +0.9 -1.8 -1.2 -1.1 -1.4 | 21.8 % | 0.104 | 7.1 st | 4.14 s |
| harm, flow temperature 1.0 | 53000 | 3.67 | 4.3 % | 1.16 | 40.0 | -3.7 +1.0 -1.9 -1.2 -1.2 -1.3 | 22.3 % | 0.100 | 6.8 st | 4.07 s |
| harm, pitch range 1.3 | 53000 | 4.11 | 2.9 % | 1.14 | 38.6 | -0.7 +0.6 -0.9 -1.2 -1.2 -1.5 | 21.0 % | 0.106 | 8.8 st | 4.14 s |
| harm (after the restart at 60500) | 65500 | 3.91 | 7.1 % | 1.20 | 37.7 | -2.5 +0.7 -1.2 -0.2 -1.0 -1.0 | 19.5 % | 0.095 | 6.9 st | 4.05 s |
| harm, pitch range 1.3 | 65500 | 3.99 | 7.1 % | 1.15 | 37.4 | -0.1 +0.4 -0.5 -0.3 -1.4 -1.2 | 19.9 % | 0.101 | 8.9 st | 4.05 s |
| phase | 64000 | 4.32 | 7.1 % | 1.50 | 38.1 | -1.6 +0.8 -1.6 -0.3 -1.5 -1.6 | 20.5 % | 0.078 | 6.8 st | 4.10 s |
| phase, pitch range 1.3 | 64000 | 4.34 | 7.1 % | 1.39 | 38.5 | +1.3 +0.6 -1.0 -0.5 -1.7 -1.8 | 21.1 % | 0.089 | 9.1 st | 4.10 s |

20 test sentences (from step 68000 on; the 5-sentence rows above are not comparable):

| Model | Step | UTMOS | WER | CPP | MFCC | Bands (dB) | HFq | Flat | F0 range | Dur |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| teacher | - | 4.49 | 8.5 % | 1.32 | 0 | 0 0 0 0 0 0 | 33.2 % | 0.087 | 8.8 st | 3.74 s |
| phase | 68000 | 4.34 | 9.7 % | 1.39 | 37.8 | -1.5 +0.6 -0.9 -1.1 -1.1 -1.6 | 31.7 % | 0.099 | 8.3 st | 3.70 s |
| phase, matched EQ | 68000 | 4.34 | 9.7 % | 1.39 | 38.0 | -0.7 +0.4 -0.6 -0.1 +0.1 -0.6 | 32.4 % | 0.098 | 8.4 st | 3.70 s |
| phase | 75500 | 4.33 | 9.7 % | 1.40 | 37.8 | -1.1 +0.9 -1.6 -0.9 -1.1 -1.9 | 31.7 % | 0.096 | 7.9 st | 3.77 s |
| phase, pitch range 1.3 | 75500 | 4.32 | 8.5 % | 1.31 | 38.2 | +2.6 +0.2 -0.1 -1.0 -1.2 -2.0 | 30.8 % | 0.106 | 10.2 st | 3.77 s |
| deep (8 Vocos blocks) | 76500 | 4.39 | 9.0 % | 1.42 | 37.8 | -2.0 +0.6 -0.9 -0.9 -1.0 -1.7 | 30.7 % | 0.096 | 8.5 st | 3.57 s |
| deep, pitch range 1.3 | 76500 | 4.40 | 9.0 % | 1.32 | 38.6 | +2.0 -0.3 +0.7 -1.0 -0.9 -1.7 | 32.0 % | 0.104 | 11.0 st | 3.57 s |
| deep | 86500 | 4.41 | 9.2 % | 1.42 | 37.0 | -1.3 +0.6 -0.9 -0.2 -0.7 -1.9 | 30.3 % | 0.092 | 8.9 st | 3.82 s |
| deep10 (10 Vocos blocks) | 90000 | 4.39 | 9.7 % | 1.39 | 36.5 | -0.9 +0.8 -1.3 -0.8 -0.4 -1.9 | 28.6 % | 0.093 | 8.0 st | 3.56 s |
| deep | 93000 | 4.37 | 9.0 % | 1.41 | 37.1 | -2.1 +0.6 -0.9 -0.9 -0.8 -1.6 | 30.8 % | 0.097 | 8.3 st | 3.67 s |
| gan (gan ratio 1.5) | 106500 | 4.42 | 9.9 % | 1.40 | 37.4 | -0.6 +0.6 -0.9 -1.1 -0.7 -1.7 | 30.1 % | 0.096 | 8.2 st | 3.65 s |
| anneal (falling learning rate) | 110500 | 4.42 | 8.5 % | 1.45 | 36.4 | -2.3 +0.5 -0.7 -0.6 -0.9 -2.1 | 29.7 % | 0.091 | 8.4 st | 3.77 s |
| final (new assistant data, texture loss) | 138000 | 4.41 | 9.0 % | 1.44 | 37.1 | -2.0 +0.5 -0.7 -0.7 -0.8 -1.7 | 30.4 % | 0.093 | 8.4 st | 3.67 s |
| final (new assistant data, texture loss) | 162500 | 4.40 | 8.5 % | 1.43 | 36.9 | -1.7 +0.5 -0.8 -0.7 -0.7 -1.6 | 30.8 % | 0.092 | 8.2 st | 3.67 s |
| v3 labels (label fixes, lead-in 14 frames) | 176500 | 4.41 | 9.0 % | 1.43 | 38.1 | -1.8 +0.5 -0.6 -0.6 -0.6 -1.4 | 31.2 % | 0.094 | 8.5 st | 3.67 s |
| tex (gan + texture loss 40) | 121000 | 4.37 | 8.2 % | 1.39 | 37.7 | -0.4 +0.6 -0.9 -1.0 -0.8 -1.6 | 28.9 % | 0.095 | 8.5 st | 3.70 s |
| ptd (gan + phase time-difference loss) | 126000 | 4.37 | 7.8 % | 1.39 | 36.7 | -2.0 +0.5 -0.7 -1.0 -0.6 -1.8 | 29.4 % | 0.094 | 8.4 st | 3.71 s |
| short (STFT 64:16, 128:32) | 100500 | 4.39 | 8.9 % | 1.42 | 36.5 | -2.4 +0.6 -0.9 -0.8 -0.7 -1.4 | 32.9 % | 0.095 | 8.2 st | 3.74 s |
| acou (7 acoustic layers) | 98000 | 4.40 | 9.7 % | 1.42 | 36.9 | -1.6 +0.6 -0.9 -1.1 -1.0 -1.7 | 30.3 % | 0.093 | 8.3 st | 3.69 s |

- Step 68000: UTMOS 96.7 % of the teacher.
- Step 76500: the deep run (8 Vocos blocks) reaches UTMOS 4.39 (97.8 %), the phase run stays at 4.33. The phase run stopped. On 20 sentences the pitch range is close to the teacher without a correction (8.5 against 8.8 semitones), so pitch range 1.3 overshoots.
- Step 86500: deep reaches UTMOS 4.41 (98.2 %) and the teacher's pitch range (8.9 against 8.8 semitones). 10 Vocos blocks (deep10, 3500 steps further) are not better, so the 8-block model stays (faster on the phone) and deep10 stopped.
- Step 98000: 2 more acoustic layers (acou) give no gain either (4.40). The model is on a plateau near 98 %; acou stopped. Next: a falling learning rate (anneal run).
- Short (STFT loss with 64:16 and 128:32 windows) at step 100500: UTMOS 4.39, HF kurtosis 3.95. 5000 steps did not make the high band pulse (teacher 5.75).
- Pulse-synchronous high-band post-filter (`train/postfx.py`, 1 ms bursts, deep at about 95500): kurtosis 4.1 → 14.6 / 19.9 / 22.0 at depth 0.5 / 1 / 2, UTMOS 4.40 → 4.29 / 3.78 / 3.57. Far too strong; the teacher needs only a small modulation.
- Softer bursts (2 ms, not squared): HF kurtosis 4.11 → 4.19 / 4.66 / 5.51 / 6.58 / 8.71 at depth 0.1 / 0.2 / 0.3 / 0.4 / 0.6; UTMOS 4.40 up to depth 0.3, then 4.39 and 4.34. Depth 0.3 matches the teacher (5.75) and makes the loud frames cleaner (flatness 0.094 → 0.091). It is `pulse_postfilter` 0.3 in the model and the ONNX export.
- Step 121000 (tex): the texture loss brings the detail above 2 kHz from 0.91 to 1.00 of the teacher, with UTMOS in the noise (4.37). Step 126000 (ptd): no clear gain. Both stopped; tex died first from a GPU out-of-memory error (4 teacher processes and 3 trainings on one GPU).
- Step 110500 (anneal): UTMOS 4.42 (98.4 %), WER the same as the teacher, the closest timbre so far (MFCC 36.4).
- From checkpoint to checkpoint of one run, UTMOS moves by about 0.04 (deep: 4.41 at 86500, 4.37 at 93000). Smaller differences are noise. The EQ (fit on validation sentences) brings the bands within 0.7 dB; UTMOS does not change.

Samples: `score-step.sh` writes them to `samples/score-step<step>/` (not kept).

- Step 64000: the phase prior (`runs/phase`) brings UTMOS from 3.91 to 4.32 (96 % of the teacher) and the cepstral peak from 1.20 to 1.50 (teacher 1.42). The loud frames are almost as clean as the teacher (flatness 0.078 against 0.073). The harmonic run stopped at step 66880.
- The WER of 7.1 % is one name: "Rabbah bar Mari" as "Raba-Barmari". "voice-over" as "voiceover" counts as an error for all models, the teacher too. `train/score-step.sh RUN` scores the newest checkpoint of a run with these variants.

- Step 53000: a pitch range of 1.3 gives the teacher's range (8.8 against 9.0 semitones) and UTMOS 4.11 (91 % of the teacher). A flow temperature of 1.0 does not widen the range and lowers UTMOS.
- Step 162500 (final): UTMOS 4.40, the same as anneal on the test sentences. The new data is assistant speech (questions, code words). The test sentences do not measure it, so a listening test decides.
- Step 176500 (v3 labels): UTMOS 4.41, the same as final. Its MFCC distance (38.1) is higher because the lead-in is cut to 14 frames in training: the DTW over the whole clip includes the teacher's longer silence. Per phoneme segment, its timbre is closer than final (`train/metrics.py`). The later v3 checkpoints were judged with `train/metrics.py` and by ear (`train/AUDIT.md`, results 16 and 17).
