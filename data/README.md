# Data sheet: the sentences

Doosha is trained on speech that a teacher model (Qwen3-TTS) read in one designed voice. This folder holds the text and the voice prompt, not the audio.

| File | What |
| --- | --- |
| `lines.jsonl` | 30,580 sentences: `id`, `text`, `category`, `origin`, `source_license`, `source_url`. |
| `assistant-0.jsonl` to `assistant-3.jsonl`, `assistant.jsonl` | 5,998 short assistant-style lines (replies, explanations, plans) with ids. `assistant.jsonl` is the four files together. 5,731 of them passed the filter and are in the training set. |
| `ref.wav`, `ref.txt` | The clone prompt: a clip of the designed voice (made by Qwen3-TTS VoiceDesign) and its text. |

## Where the sentences come from

| Origin | Sentences | License | Credit |
| --- | --- | --- | --- |
| `common_voice_sentence_collector` (category `conversation`) | 21,119 | CC0 1.0 | Mozilla Common Voice sentence collector |
| `common_voice_wiki` (category `reading`) | 6,861 | CC0 1.0 | Mozilla Common Voice, sentences taken from Wikipedia under CC0 |
| `tiny_voca_templates` (category `pronunciation`) | 2,600 | CC BY 4.0 | "tiny-voca dataset, Muhammed Nazeem" (https://huggingface.co/datasets/n4ze3m/tiny-voca) |
| `assistant-*.jsonl` | 5,998 | written for this project | written with an AI assistant (Claude) at the request of the project; no third-party text |

The provenance of `lines.jsonl` comes from the candidate lists of the earlier steps (their ids match). The candidate lists are not part of the release.

## Checks (2026-11-30)

- Every id and every text is unique (30,580 and 5,998).
- Held-out sentences: 30 validation and 30 test sentences are in `lines.jsonl`. None of them is in the training lists (`train/train-full.jsonl`, `train/train-assistant.jsonl`).
- No email address, web address or phone number in any line (a pattern search).
- A word-list search for slurs and abuse finds 4 sentences, all from Common Voice and all in the training set. They are real sentences, not a sign of a pattern; remove them if you want a cleaner list: `561a60c77f918a26` (a food joke with a slur), `82ccdb2e17f9f5b6` ("shite"), `a92d8007194a7f36` ("slut"), `02e12f4063ffd01a` (a court report with "rape charge"). The assistant lines have no hit.
- The search is a word list and a few patterns. A person did not read all lines. Common Voice sentences can name real people or places.

## Not in the release

The audio of the training clips (it is generated: run `clone.py`), the upstream candidate lists, and the speech of any real person. The voice is described in the main README; it is not a recording or an imitation of a real person.
