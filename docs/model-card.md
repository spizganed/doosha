# Doosha model card (draft)

Doosha is a small English text-to-speech model with one voice, for the phone. A student model (phonemes to frame features) and a HiFTNet vocoder make a 24 kHz waveform. One ONNX file holds the whole path.

## Use

- Input: phonemes and stress of the text (the front end `dizione`), a voice id (0), speed, pitch shift and pitch range. Output: the waveform at 24 kHz and the durations of the tokens.
- Long text: split it into sentences (`doosha.splitting`) and speak them one after the other. The model takes up to 512 tokens and about 32 s of audio at once.
- Files: `model.onnx` (34.6 MB, fp32) and `model.json` (the inputs, the outputs and the symbols). The matched EQ is part of the graph.
- The voice: a young adult woman (about 20 years old), soft and slightly husky, warm, kind and caring, elegant and a little mature, with slow and clear diction. It is designed with Qwen3-TTS VoiceDesign from a written description (`prompts.txt`). It is not a recording or an imitation of a real person.

## Speed on a Nothing Phone 3a (ONNX Runtime, CPU)

| Threads | Real time | Worst line | First audio | RAM peak | CPU cores in use |
| --- | --- | --- | --- | --- | --- |
| 4 | 7.5 to 9.8x | 5.1 to 9.2x | 0.5 to 0.7 s | 252 MB | 3.1 to 3.5 |
| 1 | 4.5x | 4.0x | 1.1 s | 252 MB | 1.0 |

The student with its own Vocos head runs at 23.5x (4 threads, 200 MB). GPU and NPU use are not measured.

## Quality against the teacher (60 held-out clips, 30 for NISQA)

- NISQA mos 4.10 (the teacher 4.59, `joint-8000` 4.12).
- Stops at the end of a phrase are farther from the teacher than a vocoder fed with the teacher's own mel (mel distance 1.7 against 1.2); tʃ and dʒ are 2 to 3 dB too loud at 2 to 4 kHz; the frame next to speech has a floor about 10 dB too loud at 3 to 9 kHz.
- In a blind round the listener chose this model over `joint-8000` 5 to 2 (9 pairs the same).

## Limits

English only, one voice, one speaking style, no streaming inside a sentence. Numbers, dates and abbreviations go through the front end and can be wrong. Not tested for long audio beyond the sentence split.

## Data and licenses

Apache License 2.0 for the code, with MIT code from HiFTNet in `train/hift/`. The training audio is made by Qwen3-TTS (Apache 2.0) from sentences of the Mozilla Common Voice sentence collector (CC0), the tiny-voca dataset (CC BY 4.0, Muhammed Nazeem) and sentences written for this project. `NOTICE` has the full credits.
