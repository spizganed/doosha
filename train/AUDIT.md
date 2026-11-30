# Audit of the student against the teacher

`train/audit.py MODEL_DIR` makes the student speak the phoneme sequence of each annotated
sentence (60 sentences: test and validation). The ONNX model returns its durations, so the
student and the teacher split into the same segments. The tool compares each phoneme
class at each position. `train/gap.py` compares bands over whole sentences.

## Results (final162k, fp32, 2026-11-27)

1. Word ends lose the falling pitch. Before a pause, the teacher falls 0.72 st in the
   last 130 ms; the student falls 0.18 st. Cause: pyin marks 18 % of the frames in the last
   third of a word-final vowel as unvoiced (5 % in other vowels). `voiced_vowels` forces
   these frames voiced, and `continuous_pitch` fills them with a line to the next voiced
   frame. The real fall (-0.92 st) is not in the labels. Heard as a buzzy, wobbly word end.
2. Questions do not rise. In the last 2 vowels the teacher rises 1.31 st; the student rises
   0.22 st. Statements are correct: -1.01 st (teacher) and -0.87 st (student).
3. Consonants have too much voicing. Voiced share in consonants: 0.44 (student), 0.35 (teacher).
   The worst: voiced stops at a word start (+0.19), "dʒ" (+0.26), voiced fricatives
   at the sentence start (+0.18), final t and k (+0.10). Anneal110k has the same values,
   so the cause is not the final run. Possible causes: the pulse prior of the Vocos head
   runs in all frames (no voicing gate), and synthesis forces all vowel frames voiced.
   Heard as buzz at a word start, and as a buzzy "breath" before the first word.
4. The sentence start has a hiss floor. Before the first phone, the student is at -72 dB
   (the teacher is at -87 dB), and most of it is above 5 kHz. The voicing at the first
   phone starts earlier than in the teacher.
5. int8 adds voicing at the sentence start (+0.15) and makes the timbre distance worse
   at the first phone and at the last stop. Total timbre distance: 6.10 (int8), 6.02 (fp32).
6. Final against anneal: final is better at the sentence start (7.3 against 8.1) and at the
   first voiced fricative (4.7 against 6.0). Final is a little worse in pauses and at the
   sentence end. The two totals are almost equal: 6.02 and 6.05.
7. Unvoiced stops are 1.3 to 2.0 dB too weak (weak bursts).
8. Above 5 kHz, the student is 1.5 dB too quiet, and it is a steady hiss (kurtosis 3.95,
   teacher 5.15). Two post-filters for this sound worse. The matched EQ sounds good.

## Checks without a GPU (2026-11-27 evening)

9. Gate test: the pulse prior of the Vocos head was gated by the predicted voicing at synthesis.
   Consonant voicing did not change (0.457 against 0.449; teacher 0.364). The phase prior is not the cause.
10. The voicing decision is correct: predicted voiced share in consonants equals the teacher's
    (b d g 0.62 and 0.62, v z ð 0.57 and 0.57, p t k 0.17 and 0.21). The audio has more voicing than the
    decision: the leak is in the waveform head. It is largest in short consonants (+0.11 at 3 to 4 frames,
    +0.05 at 8 frames or more). The Vocos head adds 43 ms windows (n_fft 1024, hop 256), so vowel
    periodicity spreads into short consonants. The fix needs a GPU: a shorter synthesis window.
11. Alignment: at a vowel before a voiceless consonant, the teacher's voicing stops 2 frames before the
    aligned vowel end. After a voiceless consonant, it starts 2 to 3 frames after the aligned vowel start
    (aspiration). `voiced_vowels` forces these frames voiced. Part of the offset comes from the 43 ms pyin
    window, so the true offset is smaller.
12. Teacher clips (30,580): no clipping, loudness within 3 dB (5 to 95 %), no long pauses inside a clip.
    Lead-in silence: median 280 ms, more than 500 ms in 17.6 % of clips (maximum 1.36 s). The student
    must make all of it, and it makes a hiss floor there (result 4).
13. Questions: the labels keep the rise (+3.59 st in the last 2 vowels). The model predicts +2.57 st at
    flow temperature 0, +1.90 st at 0.3, and +0.78 st at the shipped 0.7. The random flow sampling hides
    the rise. Temperature 0.3 keeps statements (-1.69 st) and most of the pitch range (8.2 st, 8.6 st at
    0.7, teacher 8.8 st). On the compare page as stage 7b. Listening test: no difference heard against stage 7.
14. Front end on assistant text: correct for versions, times, percent, e-mail, "x=5", "foo()", OAuth,
    GitHub, "config.py". Wrong: "README" (read as "read-m"), "2m 30s" (read as meters and "thirties"),
    "localhost:8080" ("eight thousand eighty").
15. Static ("cheap headphones", "low bit rate"): not codec-style flicker. In 2 to 12 kHz the final model's
    frame-to-frame change and its coherence across bins are closer to the teacher than anneal's
    (4 to 8 kHz coherence: teacher 0.61, final 0.57, anneal 0.55), with no spectral holes (0.5 to 0.7 % for
    all) and no int8 difference. The remaining measured gap is the steady hiss above 5 kHz (result 8).

## v3 branches (2026-11-27 evening)

16. Listening test: 8a (label fixes) with the matched EQ is the best, but only a little better than 7 and 7b.
    8b and 8c (21 ms synthesis window) have more buzz by ear, although the pyin voicing of consonants
    fell (0.43 and 0.42 against 0.45). The shorter window resolves the harmonics less well. Dead end.
17. The high-band critics lower the high-band kurtosis (3.6 against 3.9): the highs get steadier, not more
    pulse-like. The highs-timing loss with them did not help. Dead end.

## Before the v4 run (2026-11-28, no GPU)

18. Breath buzz, seen in spectrograms: after "Hana," the student holds a long breathy stretch with harmonic
    lines below 2 kHz (voicing continues into the breath); the teacher's breath there is short, quiet noise.
    The voicing predictor of 8a says voiced in the last third of word-final vowels before a pause (mean logit
    +8.65, vowels 22.5 frames long), because the labels forced every vowel frame voiced; pyin finds 18 % of
    those tail frames unvoiced in the teacher. Fix in v4: pause_edge 6.
19. battery.py, teacher against 8a: jitter 1.38 against 0.88 (the predicted contour is too regular);
    harmonic-to-noise ratio higher in every band (2 to 4 kHz: 5.06 against 5.67 dB; 4 to 8 kHz: 2.08 against
    2.52): too harmonic, heard as buzz and metal. pitch_jitter 0.25 st at synthesis brings it to the
    teacher's level (training drives the oscillator with the recorded, jittery pitch; synthesis with the
    smooth predicted one). Also: first-formant bandwidth 236 against 219 Hz, sibilants 1.3 dB weak,
    comma pauses 75 against 65 ms; noise floor, attack and decay times match.
20. The frame-rate beat (93.75 Hz) and the 2-frame repeat in pause noise appear with the voicing gate at
    synthesis only (the head never learned pause noise without the prior); 8a itself is near the teacher.

## Listening tests and vocoder checks (2026-11-28, no GPU)

21. Pitch jitter (0.25 st at synthesis, round 1 of the Test tab): no audible difference in 4 blind tests
    (1 for, 3 the same). It stays off.
22. Voice identity (`train/identity.py`, 60 sentences): no drift. 8a is the closest stage to the teacher:
    long-term spectrum difference 0.53 dB (final 0.60, anneal 0.71), MFCC distance 3.02 (final 3.80),
    first formant 595 Hz (teacher 598). Round 2 (blind): stage 4 beat 8a once, 8a beat 5 once, 6 and 8a the
    same. What the user hears as drift is the texture: buzz, noise and missing clicks.
23. Pocket TTS (Kyutai, 100 M, voice cloning): 0.45x to 0.78x real time on the phone (4 threads, foreground),
    first chunk after 0.64 s. Too slow. Its cloning weights need a Hugging Face sign-in by the user.
24. Vocoder speed on the phone (random weights, ONNX, 3 s of audio, 4 threads / 1 thread): HiFi-GAN V1
    (14.6 M) 1.3x / 0.6x, HiFi-GAN V3-style (2.1 M) 9.1x / 4.5x, iSTFTNet (3.7 M) 11.4x / 3.3x, HiFi-GAN V2
    (1.1 M) 20.7x / 7.2x, MB-iSTFT (3.4 M) 30.3x / 9.9x. Pretrained, in PyTorch: Vocos (13.5 M) about 11x,
    BigVGAN-base (14 M) 0.3x, BigVGAN-v2 (112 M) 0.2x.
25. Copy-synthesis (round 3: pretrained vocoders rebuild teacher recordings from their mel): BigVGAN-base
    beat Vocos on the sentence with a comma breath, and the user noted that it removed the buzz. BigVGAN-base
    and v2 sounded the same. The Vocos rebuild beat 8a, so part of the gap is also in the predicted
    features. The buzz comes from the frame-wise Vocos design; a time-domain vocoder of the HiFi-GAN family
    does not make it.
26. HiFTNet (round 4, the pretrained LibriTTS model rebuilds teacher recordings): it lost all 4 tests, twice to
    BigVGAN-base and twice to Vocos. The user heard the features, but a low bit rate sound. The cause is the
    checkpoint: 22 kHz and a mel to 8 kHz. On the phone (ONNX, 4 s, random weights, 4 threads / 1 thread):
    512 channels 1.2x / 0.6x, 256 channels 5.1x / 2.0x, 256 channels with resblock 2 (2.0 M) 16.3x,
    192 channels 8.0x, 128 channels 13.0x (4 threads).

## HiFTNet on the student features (2026-11-28/29, GPU)

27. Data: with `--workers 18`, `doosha.prepare` wrote the manifest rows in the order the workers finished.
    Each run gave a new manifest hash, and `annotate` refused `annotations-v2` as stale, although the rows were
    byte-equal. `prepare` now writes its journals in source order at the end of a split (tiny-voca, with a test).
28. Round 5 (step 10000 to 12000): neither HiFT size beat the Vocos head. Small: 1 loss, 3 the same; mid: 3 losses,
    1 the same. Small is also 3x faster on the phone, so small continued and mid stopped.
29. Round 6: the HiFT source with the pitch tracker's voicing instead of the forced vowel voicing it trained with
    was worse ("horrible" on one sentence, a cut breath on the other). The voicing input is not the main cause.
30. Speed: in one step at batch 16, the generator takes 38 ms and each discriminator pass about 300 ms. bf16 made
    the generator slower (93 ms) and the discriminators 20 % faster. Batch 64 gave 10 to 15 % more clips per
    second but 3.6x fewer steps. A run alone takes 0.25 s per step; two runs at once take 0.44 s each.
31. Full metrics on the 60 validation and test clips (`python -m hift.evaluate`, `hnr60.py`, `breath.py`,
    `crackle.py`, `gap.py`). With the recorded timing and voicing there is no extra periodicity in breaths
    (teacher 0.261, all vocoders 0.23 to 0.25): breath buzz in real synthesis comes from the predicted voicing
    (result 18). All vocoders are a little too harmonic at 0 to 2 kHz (0-1 kHz: teacher 19.99 dB, Vocos head
    21.02) and too noisy at 4 to 8 kHz (teacher -0.71 dB, vocoders -1.3 to -1.8).
32. Aperiodicity (`hift/aperiodicity.py`: 5 bands per frame from the teacher wave). As an oracle input (teacher
    values) it lowered the mel error from 0.427 to 0.416 and brought the 5 to 11.5 kHz noise floor near the
    teacher's. A predictor from the student features (`hift/predict_ap.py`) gets the slow part (error 2.0 dB
    against 7.0 dB for a constant at 0-1 kHz) but lost the gain (mel 0.429). The gain is in the frame-to-frame
    random part, which the student must sample, not predict.
33. Plain small, trained alone to step 94000, caught up on the high band: mel 0.424, HF kurtosis 5.59 (teacher
    5.67, Vocos head 4.22), 5-8 kHz floor -0.76 (teacher -1.03). Round 7 (step 90000): better than the Vocos head
    twice, the same once, no loss.
34. WavLM feature loss (`--wavlm-weight 10`, fine-tune from small step 94000, the FINALLY recipe): mel 0.422,
    5-8 kHz kurtosis 4.75 (teacher 5.13, plain small 4.42), 5-8 kHz floor slowly up (-0.12). Round 8 (step 16000):
    better than plain small twice and the Vocos head twice, the rest the same, no loss, nothing broken heard.
    The user: the buzz is almost gone; it still lacks some warmth and studio quality.
35. Round 9 (step 56000) and round 10 (step 88800): against the earlier step, 1 better and 3 the same in each
    round; against the Vocos head, 3 better and 1 the same in each round. No loss. The user hears the gain as
    small. By mel error on the 60 clips, the Vocos head (0.4015) is better than step 88800 (0.4219): the metric
    and the ear disagree again.
36. "Hana" (test sentence 1) still sounds synthetic. In its first vowel (220 to 300 ms, f0 250 Hz), step 88800
    has 3 to 12 dB less energy at 1 to 12 kHz than the teacher; BigVGAN and Vocos on the teacher mel have 0 dB.
    On all 60 clips, the 1 to 12 kHz energy of step 88800 is near the teacher (voiced frames -0.2 dB, 2 % of
    them below -6 dB; f0 above 250 Hz: 3 %). The loss of energy is local, not general, so a student retrain for
    it alone is not justified. The synthetic sound is probably in the fine structure, not in the band energy.
37. hift-smallv: smallw fine-tuned with the soft predicted voicing of the student (sigmoid of the voicing logit,
    `gta.py --voicing`) as the sine source, so the vocoder trains on the voicing errors it meets at synthesis.
    The predicted voicing agrees with the recorded flag on 97.2 % of frames; 8 % of frames are soft. Round 12
    (smallv step 4000 against smallw step 141600): 9 the same, 5 for smallw, 2 for smallv (p = 0.45); 2 of 4 catch
    pairs got a winner. No audible change. Mel error: smallw 0.4244, smallv 0.4291.
38. Round 13 (`copysyn.py`: BigVGAN-base rebuilds the teacher recording from its mel, against smallw step 141600):
    BigVGAN 9, smallw 2, the same 2 (13 of 16 answered, p = 0.065); the catch pairs were clean. The user hears
    breaths in and out as synthetic, and the teacher as softer, cleaner and fuller. Most of the gap is in the
    student features, not in the vocoder class. BigVGAN-base is 14 M parameters against 2.2 M, so vocoder size is
    not ruled out.
39. Joint fine-tune (`hift.joint`, Modal L4, batch 16): the student's acoustic stack trains with the vocoder losses.
    `ears.py` (all measures against the teacher, closest count of 15): smallw 0-4, joint saves 3-9 (best 8000: 9),
    BigVGAN copy-synthesis 10-11. Gains: s/t at 2-4 kHz +0.4 dB (smallw +0.68), a less harmonic 0-1 kHz band.
    Steady gaps: 0.5-2 kHz -0.3 to -0.4 dB (less body). The tilt swings between saves. Round 16 (step 8000 against
    smallw): the same 9, joint 5, smallw 2 (p = 0.45), but 4 of 4 catch pairs got a winner: not conclusive.
40. Weight averaging of saves 8000-9500 (vocoder and acoustic stack) gives the best mel (0.4201) and body. A matched
    EQ fitted on clips 0-29 (`eqfile.py`) fixes the body on clips 30-59 (-0.38 to -0.06 dB) but not s/t.
41. `hift.widen` grows a trained generator (Net2Net copies, 256 to 384 channels, 2.23 M to 4.72 M parameters) with
    the same output at the start; run joint-wide continues from the joint step 10500.
42. Phone speed decides the vocoder width. ONNX, 4 threads, 4 s of audio: 256 channels run 13.7x real time, 384
    channels 7.1x. With the student, the full TTS is about 9x against 5.6x. The 384-channel run stopped at step 1300.
43. DeepFilterNet 0.5.6 on joint-8000 (the Rust CLI on the phone, 2 min for 60 clips) does not touch the static:
    the 4-8 kHz HNR stays at -1.45 dB. It takes breaths as noise and cuts them by 6 dB at each limit. NISQA
    discontinuity falls from 4.26 to 3.68. The 4-8 kHz HNR of BigVGAN is also -1.45 dB, so that measure does not
    follow the static.
44. `quality.py` (NISQA, DNSMOS, Audiobox Aesthetics, PESQ, STOI, MCD, periodicity, WER, speaker, prosody, waveform
    checks). NISQA separates the teacher (MOS 4.56) and BigVGAN (4.59) from our models (4.1 to 4.2). DNSMOS and
    Audiobox do not separate them. In the silent frames of the teacher, our noise floor is 2 to 5 dB too high,
    and the gap grows with frequency (+5.3 dB at 4.5-6.5 kHz; BigVGAN +1.4 to +3.0 dB).
45. `patterns.py` (per phoneme and context, BigVGAN as the reachable reference): the largest gaps are at the stops
    (mel distance 1.67 against 1.18, worst before a pause), at tʃ and dʒ (+2 to +3 dB at 2-4 kHz) and at a nasal
    after a pause (4-12 kHz flatness +0.14 against +0.035). The Vocos head on the same features has the same gaps,
    and the recorded frame prosody does not close them. So they come from the student features before the
    acoustic stack, not from the vocoder or the prosody predictor. The stop gap is partly the random detail of
    each burst, which no text model can copy. The nasal flatness is a bias, so it is a real fault.
46. Changes to the joint fine-tune (run joint-noise, steps 0 to 13500): a noise head that samples the band
    aperiodicity, a loss on the s/t band level, an extra mel loss on the stops, affricates, nasals and pauses, a
    student learning rate of 3e-5, and training of the frame level with a prosody anchor. None of them moved the
    phoneme gaps of result 45. The level loss on all frames made s/t 1.3 dB louder; on the s/t frames only, it
    did not remove the bias. All saves tie with joint-8000 within noise (NISQA 4.04 to 4.12 on 30 clips). The
    average of saves 12500-13500 has the best s/t level (+0.13 dB), PESQ (2.16) and MCD. Round r18 compares it
    with joint-8000. The joint fine-tune is at a plateau: the next gain needs a change of the student itself.
47. Floor EQ in the quiet frames (train/quietfloor.py, 2026-11-30). It cuts the measured floor curve (silence.py) in frames
    30 to 42 dB under the loudest frame. On joint-noise-avg-13500 it lowers the floor by 1 to 3 dB at 3-9 kHz, but
    breath level goes from -0.53 to -1.67 dB and pause floor from -0.80 to -2.79 dB. A level gate cannot tell a
    breath from the hiss: both are quiet. It fails the decision rule. The same trade appeared with --quiet-weight.
48. Swap test of a flow-matching frame decoder (train/cfm.py, cloud/modal_cfm.py, 2026-11-30). A 100-band mel decoder
    (8 conv blocks, 20000 steps) takes the "hidden" features of features-gta plus pitch and voicing, as regression (L1)
    or as flow matching (Matcha-TTS, 1 or 4 Euler steps); BigVGAN-base makes the wave. Results on 60 clips: regression
    through BigVGAN equals the joint models (stops mel 1.72, joint 1.66, BigVGAN on the teacher 1.18; silence floor
    +0.9..+10.4 dB). Flow does not help: stops 1.83 (4 steps) and 1.75 (1 step); the floor is worse with 4 steps
    (+2.6..+12.0 dB); breaths and pause floor are near the teacher with 4 steps (+0.16, +0.01) but s/t 2-4 kHz is +0.36 dB
    and 8-12 kHz +0.69 dB. Cause: "hidden" is the output of the acoustic stack, which regression already averaged. A
    flow decoder on it cannot get back what the stack lost. Next test: condition on the features before the stack.
49. The same swap test on the input of the acoustic stack (features-pre, gta.py --pre; 30000 steps, 36236 clips; 2026-11-30).
    Regression: stops mel 1.72, floor +1.9..+10.8 dB, breath -0.54, pause floor -0.96, s/t 2-4 kHz -0.58 (as on
    "hidden", AUDIT 48). Flow 4 steps: stops 1.85, floor +2.1..+11.7, breath -0.42, s/t +0.30. Flow 1 step: stops 1.78,
    floor +1.4..+10.2, breath -1.06, s/t -0.85. BigVGAN on the teacher: stops 1.18, floor -0.3..+1.4. Neither the input
    nor the decoder type changes the gaps, so the acoustic stack is not the cause, and regression averaging is not
    the cause of the stop and floor gaps. What stays: the token level (encoder, durations, flow prosody) or the
    randomness of the teacher itself (its stop bursts and its floor level differ between runs for the same text).
50. The teacher twice (cloud/modal_teacher.py, train/teacherspread.py, 2026-11-30): Qwen3-TTS Base, 60 texts, two seeds. In
    the own silent frames (more than 50 dB under the own peak) the floor of render B is within -0.9..+0.2 dB of render
    A in every band; joint-noise-avg-13500 is within -0.8..+1.3 dB and joint-8000 within -0.9..+1.3 dB. So the deep floor
    is as the teacher's own spread. The silence.py gap (+10 dB at 3-9 kHz) is another thing: 92 % of the floor energy of
    joint-noise-avg-13500 sits in the frame next to speech (1 frame from a non-silent frame of the teacher, +10.2 dB;
    2 to 12 frames away: +4..+9 dB, 8 % of the energy). A time shift of ours by -192..+128 samples does not lower it (best
    0..+32 samples: +9.5 dB). So it is not a lag: speech edges decay or start less sharp (ears.py onset -4.2 against
    -2.5 for BigVGAN on the teacher). Targets for a fix: the temporal envelope at speech onsets and offsets in the
    vocoder, in frames next to a pause. The quiet loss (--quiet-weight) acted on frames 50 dB down, which are not these.
51. First edge loss (hift.joint --edge-weight, summed power of the quiet frames next to speech, weight 2, 2000 steps from
    the average of saves 12500-13500; 2026-11-30). Edge frames (teacher under -50 dB, 1 frame from speech) from +12.8 to
    -1.8 dB (an overshoot), floor +0.3..+3.9 dB at 7 bands (was +1.6..+10.3), onset -1.2 (was -4.2; BigVGAN -2.5).
    But breath level -1.67 (was -0.53), pause floor -2.70 (was -0.80), mel 0.660 (was 0.631). The loss on the summed power
    sees only the loudest frames and cannot tell -50 dB from -40 dB: it lowers all pause frames. Next: the loss per frame,
    two-sided, on every non-speech frame up to 2 frames from speech.
52. Second edge loss (per frame, two-sided, frames up to 2 from speech under -35 dB, 7 bands; 2000 steps from the
    average of saves 12500-13500; 2026-11-30). Against joint-noise-avg-13500: edge frames +9.8 dB (+12.8), floor +1.6..+8.1
    (+1.6..+10.3), breath level -0.41 (-0.53), pause floor -0.40 (-0.80), onset -4.7 (-4.2), mel 0.637 (0.631), s/t 2-4 kHz
    +0.65 (+0.13), ears closest 8 against 7. Breaths and pauses stay (the per-frame loss holds them), but the edge gap
    closes only a quarter and s/t gets 0.5 dB louder. It fails the rule (mel, s/t 2-4 kHz), so no NISQA run. The
    first version (AUDIT 51) closes the gap but costs breaths. A weight between the two, or a longer run, is untested:
    the Modal credit is spent. joint-noise-avg-13500 stays the best model.
