# Model and data

## Model

```mermaid
flowchart LR
    T[Text] --> P[Phonemes + stress]
    P --> E[Text encoder, 4 blocks]
    V[Voice] --> E
    E --> D[Duration predictor]
    E --> X[Repeat by duration]
    D --> X
    X --> A[Frame transformer A, 2 blocks]
    A --> R[Pitch, voicing, energy]
    R --> B[Frame transformer B, 5 blocks]
    A --> B
    B --> H[Filter parameters]
    R --> O[Pulse train + noise]
    O --> S[Source-filter synthesis]
    H --> S
    S --> W[Waveform]
```

The text encoder and the two frame-level transformers use pre-norm blocks with
rotary position embeddings (192 channels, 4 heads). Durations, pitch, voicing
and energy are predicted explicitly, as in FastSpeech 2.

The waveform is produced by a source-filter synthesizer instead of a neural
vocoder. A band-limited pulse train at the predicted pitch and a noise signal
are each shaped by a time-varying filter, whose cepstrum the network predicts
once per frame (hop 256 samples, 10.7 ms). This part has 25,862 parameters.

The option `vocoder: "vocos"` replaces this head with ConvNeXt blocks. They
predict the log magnitude and the phase of each frame, and an inverse STFT
gives the waveform. Each frame gets its phase alone, so the harmonics of
voiced speech do not always line up from frame to frame.

The option `vocos_harmonic` adds a harmonic prior to the Vocos head. The same
pulse train as above goes through the STFT of the head. Its log magnitude is
an extra input, scaled to zero between the harmonics and below 1 at a peak.
A gain per bin adds the pulse spectrum to the output spectrum.
The phase of the pulse train continues from frame to frame, so the harmonics
line up. Both new layers start at zero, so a branched run first gives the
same audio as its parent. A branch keeps the Adam moments of each weight
that kept its name and shape, so the trained weights do not restart from
empty moments. The ONNX export makes the pulse train without
64-bit floats.

The option `output_eq` is a fixed gain per frequency on the output spectrum,
set after training from (Hz, dB) points. It brings the long-term spectrum
of the student to the teacher and costs almost nothing at synthesis.

The option `vocos_phase_prior` makes the head predict its phase as an
offset over the phase of the pulse train in each bin. The additive prior
alone did not get used: the head saw only the magnitude of the pulse
spectrum, so the added harmonics had a random phase against its own, and
their gradient was zero on average. With the phase prior, voiced harmonics
keep the continuous phase of the pulse train from frame to frame. A branch
to this option changes what the trained phase outputs mean.

The option `pulse_postfilter` (a depth, 0 = off) works at synthesis only. The
band above 4 kHz (a 63-tap high-pass) gets bursts at each pulse of the pulse
train in voiced frames. The burst envelope is the positive part of the pulse
train smoothed over 2 ms, divided by its 20 ms mean, so the band keeps its
level. Natural speech has such bursts; the head makes a steady hiss there.

The option `vocos_fft` sets the synthesis window of the Vocos head (0 = `n_fft`,
1024 samples, 43 ms). A branch to a smaller window takes the trained output
rows of the same frequencies (bin k of the new window is bin r·k of the old
one). In a listening test, 512 samples gave more buzz: the shorter window
resolves the harmonics less well.

Voicing options. Training labels force vowel frames voiced (`voiced_vowels`),
because the pitch tracker misses creaky vowels. `voicing_edge` leaves out that
many frames at a vowel side next to a voiceless consonant (aspiration), and
`pause_edge` the last frames of a vowel before a pause. A vowel keeps at least
half of its frames. Synthesis forces voicing with the same rule, so it agrees
with training. `prior_gate` multiplies the pulse train by the voicing, faded
over 2 hops, so breaths and pauses get no pulses (training: the labels;
synthesis: the predicted voicing). `prior_cutoff` removes the prior above a
frequency, for listening tests only. `pitch_jitter` adds random pitch movement
to the oscillator at synthesis, in semitones.

Data options. `lead_in_frames` keeps at most that many frames before the first
phoneme. `breath_db` turns down the frames of pause tokens (punctuation, start,
end) in the wave, the log-mel and the energy by the same amount. In a gap of
more than 8 unvoiced frames, the pitch labels continue the slope of the voiced
frames before it for 10 frames, then join the next voiced frame with a line.
Was: one line to the next voiced frame, so a falling word end was flat in the
labels.

The ONNX export of the Vocos head does the FFTs (the STFT of the pulse
train and the inverse FFT) with the ONNX DFT operator. Framing and
overlap-add are slices and sums of hop-sized pieces. A fixed DFT matrix
costs about 2.6 times more time, and int8 quantization would round it. The stacks get no
attention mask there, because all positions are real. On one phone core
this cuts the time for a sentence from about 600 ms to about 450 ms.

| Component | Parameters |
|---|---:|
| Embeddings (phoneme, stress, voice) | 16,704 |
| Text encoder | 1,588,864 |
| Duration and pause predictor | 123,906 |
| Frame transformer A, prosody head | 795,971 |
| Frame transformer B | 1,985,984 |
| Source-filter waveform head | 25,862 |
| Total at inference | 4,537,291 |

Two modules exist only during training: an auxiliary mel head (15,440
parameters) and the waveform discriminators (2,675,312).

## Data

The training audio is synthetic. Both voices were created from text
descriptions with Qwen3-TTS VoiceDesign, and all recordings were generated with
Qwen3-TTS 1.7B Base using those two reference clips. No recording of a real
speaker is involved. Each clip was screened with Whisper small.en and rejected
above 15% word error rate.

| Split | Clips | Hours |
|---|---:|---:|
| Train | 16,018 | 17.6 |
| Validation | 714 | |
| Test | 594 | |

The dataset has 17,371 clips (19.1 hours) in two batches. The first batch
reads LibriTTS-R transcripts (CC BY 4.0) and sentences written for this project
with an LLM. The second batch, training data only, reads Mozilla Common Voice
sentences (CC0) and project templates covering numbers, dates, money, names and
questions.

Phoneme durations come from forced alignment with
`facebook/wav2vec2-lv-60-espeak-cv-ft`. The aligner is used only to label the
training data. The annotation format is described in
[annotations-v3.md](annotations-v3.md).

## Training

`--stft-resolutions` sets the windows of the STFT loss (default 512:128,
1024:256, 2048:512). These windows are longer than a pitch period, so the
loss does not see whether the high frequencies pulse with the voice, as they
do in speech. Windows of 64:16 and 128:32 samples see this structure.

`--weights '{"texture": W}'` adds the texture term: for each log-mel band at
2 kHz and above, the mean frame-to-frame change in each utterance, against
the recording. Point-wise losses reward the average and smooth this detail
away. The idea comes from tiny-voca-it ("Round 10: texture loss above 2 kHz").

`--weights '{"phase_td": W}'` adds an anti-wrapped loss on the phase change
from frame to frame (APNet, APNet2), weighted by the recorded magnitude. The
magnitude losses and the GAN reach the phase only indirectly. A constant
phase offset per bin cancels, so the random start phase does not matter.

`--weights '{"high_envelope": W}'` adds an L1 loss on the modulation of the
energy above 5 kHz (its log envelope in 5 ms windows minus its 20 ms mean).
`--high-critics` adds spectrogram critics that see only the band above 4 kHz.
In a test, these critics made the high band steadier, not more pulse-like.

Batches are padded to few distinct shapes: tokens to a multiple of 16, frames
to a multiple of 64, batch sizes to a power of two, and the critic crop to a
power of two for short utterances. On ROCm, each new tensor shape made all
later kernel launches slower (4.4 to 0.9 steps per second in 9,000 steps);
with few shapes the speed stays flat.

Training has two phases: spectral losses only for the first 8,000 steps, then
an added adversarial loss with multi-period and multi-resolution
discriminators. The released checkpoint was trained for 104,737 steps on one
RTX 4090, 7.7 hours in total: 66,000 steps on the first batch with eSpeak NG
phonemes, then 38,737 steps on both batches with dizione phonemes.

## Evaluation

Word error rate of synthesized speech, transcribed with Whisper small.en.

| Sentences | Clips | WER, tiny-voca | WER, recordings |
|---|---:|---:|---:|
| Validation | 8 | 0.6% | 0.6% |
| Test | 8 | 0.9% | 0.9% |
| New sentences, not in the dataset | 16 | 0.0% | |

These sets are small and the scores are a sanity check, not a benchmark.

## Third-party components

dizione (Apache-2.0; its dictionary comes from CMUdict), Qwen3-TTS
(Apache-2.0, used to generate the training audio),
`facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, alignment only), Whisper
(MIT, screening and evaluation only), LibriTTS-R transcripts (CC BY 4.0) and
Mozilla Common Voice sentences (CC0). Checkpoints up to step 66,000 used
eSpeak NG (GPL-3.0) as an external program; the released one does not.

The design builds on FastSpeech 2, DDSP and the neural homomorphic vocoder,
and HiFi-GAN and UnivNet. No code or weights from these projects are used.
