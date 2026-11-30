from dataclasses import asdict, dataclass
import hashlib
import json

CHECKPOINT_FORMAT = 4  # 2-3: byte tokens + learned aligner (rejected explicitly).
ANNOTATION_VERSION = 3


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    # Acoustic features (unchanged since feature schema 2; existing files are reused).
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    speakers: tuple[str, ...] = ("F2", "M2")
    # Phoneme tokens from doosha.text.SYMBOLS (front-end version 3).
    vocab_size: int = 76
    # Text encoder and frame-level transformer.
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    # Source-filter waveform head: harmonic branch and noise branch STFT sizes,
    # causal/anticausal complex-cepstrum orders.
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    # Waveform head: "source_filter" (the original 26 k-parameter synthesizer) or "vocos"
    # (ConvNeXt blocks that predict an STFT, then an inverse STFT; better sound, about 2.6 M parameters).
    vocoder: str = "source_filter"
    vocos_channels: int = 256
    vocos_feedforward: int = 768
    vocos_layers: int = 6
    # Harmonic prior for the Vocos head: the STFT of a pulse train at the pitch is an
    # extra input and a gain per bin adds it to the output spectrum. Its phase runs on
    # from frame to frame, so the harmonics line up. Both new layers start at zero.
    # Synthesis window of the Vocos head (0 = n_fft). 512 at hop 256 (21 ms instead of
    # 43 ms) mixes fewer frames into each sample, so vowel periodicity does not leak
    # into short consonants, and the head is a little cheaper. Features keep n_fft.
    vocos_fft: int = 0
    vocos_harmonic: bool = False
    # Phase prior: the head predicts its phase as an offset over the phase of the
    # pulse train in each bin. Voiced harmonics then keep the continuous phase of
    # the pulse train from frame to frame. A branch to this option changes what the
    # trained phase outputs mean, so it does not start with the same audio.
    vocos_phase_prior: bool = False
    # Fixed output EQ of the Vocos head: (Hz, dB) points, interpolated over log
    # frequency, flat beyond the first and last point. Set after training (it is
    # not trained) to match the long-term spectrum of the teacher; empty = off.
    output_eq: tuple[tuple[float, float], ...] = ()
    # Pulse post-filter at synthesis: the band above 4 kHz gets bursts at each pulse
    # of the pulse train in voiced frames, with this depth (0 = off). Natural speech
    # has such bursts; the head makes a steady hiss there. Not used in training.
    pulse_postfilter: float = 0.0
    # Forced voicing of vowel frames (training labels and synthesis) leaves out this
    # many frames at a vowel side that touches a voiceless consonant: the aspiration
    # after p, t, k and the closing into a voiceless sound are breathy in speech, and
    # forced voicing there makes a buzz. 0 = every vowel frame is forced voiced.
    voicing_edge: int = 0
    # The same before a pause (punctuation, end): the last pause_edge frames of a vowel
    # before a pause are not forced voiced. Its tail turns breathy in speech (the tracker
    # finds 18 % of those frames unvoiced); forced voicing there makes a hum in the breath.
    pause_edge: int = 0
    # prior_gate multiplies the pulse train of the Vocos head by the voicing, faded
    # over 2 hops, so breaths and pauses get no pulses (training: the voicing labels;
    # synthesis: the predicted voicing). prior_cutoff (Hz, 0 = off, synthesis tests
    # only) removes the prior above that frequency, where the head makes its own phase.
    # Synthesis: random pitch movement of the oscillator in semitones (two thirds slow drift,
    # one third per frame), as in recorded voices. The predicted contour is too regular:
    # about 0.25 brings the harmonic-to-noise ratio at 2 to 4 kHz to the teacher's. 0 = off.
    pitch_jitter: float = 0.0
    prior_gate: bool = False
    prior_cutoff: float = 0.0
    # Training data only: turn down the frames of pause tokens (breaths at commas, the
    # lead-in, the tail) by this many dB in the wave, the mel and the energy, faded over
    # about 3 frames, so the model learns soft breaths (studio "de-breathing"). 0 = off.
    breath_db: float = 0.0
    # Training data only: keep at most this many frames before the first phoneme
    # (the clips start with up to 1.4 s of silence that the model must learn to make).
    # 0 = keep all.
    lead_in_frames: int = 0
    # Flow-matching prosody per token (0 = off, the deterministic duration
    # predictor only). With layers > 0, durations, mean pitch, pitch slope and
    # mean energy of each token are sampled, so the delivery varies like speech.
    flow_layers: int = 0
    flow_steps: int = 8
    flow_temperature: float = 0.7
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        from .text import SYMBOLS
        if self.vocab_size != len(SYMBOLS):
            raise ValueError(f"vocab_size must equal the phoneme inventory size {len(SYMBOLS)}")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        for fft, hop in ((self.synth_fft, self.synth_hop), (self.noise_fft, self.noise_hop)):
            if fft != 4 * hop or self.hop % hop:
                raise ValueError("synthesis windows need 4x overlap and a hop dividing the acoustic hop")
        if self.cep_causal + self.cep_anti >= self.synth_fft // 2 or self.noise_cep >= self.noise_fft // 2:
            raise ValueError("cepstrum orders must be well below half the synthesis FFT size")
        if min(self.encoder_layers, self.prosody_layers, self.acoustic_layers, self.kernel) < 1 or not self.kernel % 2:
            raise ValueError("layer counts must be positive and the kernel odd")
        if self.flow_layers < 0 or self.flow_steps < 1 or not 0 <= self.flow_temperature <= 2:
            raise ValueError("flow_layers must be >= 0, flow_steps >= 1 and flow_temperature between 0 and 2")
        if self.vocos_fft and (self.vocos_fft % self.hop or self.vocos_fft < 2 * self.hop):
            raise ValueError("vocos_fft must be a multiple of hop and at least 2 * hop")
        if min(self.voicing_edge, self.pause_edge, self.lead_in_frames) < 0 or self.breath_db < 0:
            raise ValueError("voicing_edge, pause_edge, lead_in_frames and breath_db must be >= 0")
        if self.vocoder not in ("source_filter", "vocos"):
            raise ValueError("vocoder must be source_filter or vocos")
        if min(self.mel_scale, self.energy_scale) <= 0 or not 0 < self.harmonic_limit < 0.5:
            raise ValueError("invalid normalization scale or harmonic limit")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, "speakers": tuple(value["speakers"]),
                      "output_eq": tuple(tuple(map(float, point)) for point in value.get("output_eq", ()))})

    @property
    def synthesis_fft(self):
        """FFT size of the Vocos head's synthesis window."""
        return self.vocos_fft or self.n_fft

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def acoustic_config(self):
        """Settings that determine stored wave/mel/prosody tensors. Tokens and
        durations are versioned separately by the annotation layer."""
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")
        return {**{key: getattr(self, key) for key in fields}, "feature_version": 2,
                "pitch_reference_hz": 200, "log_floor": 1e-5}

    @property
    def acoustic_fingerprint(self):
        return _digest(self.acoustic_config)

    @property
    def legacy_feature_fingerprint(self):
        """Fingerprint written by the byte-token preparation (front end 2).

        Feature files carrying it hold compatible acoustics and STALE tokens;
        only the annotation step may read them, and it ignores their tokens.
        """
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max", "speakers")
        return _digest({**{key: getattr(self, key) for key in fields}, "vocab_size": 259, "feature_version": 2,
                        "frontend_version": 2, "pitch_reference_hz": 200, "log_floor": 1e-5})
