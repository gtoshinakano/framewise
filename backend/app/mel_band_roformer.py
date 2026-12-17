"""Mel-Band RoFormer, inference only: separates the voices of a mix from its music and effects (``vocal_track.py``).

A trimmed port of the model the review agent's ComfyUI runs (kijai/ComfyUI-MelBandRoFormer, after
KimberleyJensen/Mel-Band-Roformer-Vocal-Model and lucidrains/BS-RoFormer, MIT): the training loss is left out and the
mel band layout is computed by the same librosa formula, so ``MelBandRoformer_fp32.safetensors`` loads with
``strict=True``. Needs torch, einops and rotary-embedding-torch (the audio worker images).
"""
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from einops import pack, rearrange, reduce, repeat, unpack
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

# The configuration of the vocal model (the ComfyUI loader's): 44.1 kHz stereo, one stem (the voices).
CONFIG = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1, num_bands=60,
              dim_head=64, heads=8, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
              mask_estimator_depth=2)
SAMPLE_RATE = 44100


def _hz_to_mel(hz):
    hz = np.asanyarray(hz, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    mels = hz / f_sp
    return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, mels)


def _mel_to_hz(mels):
    mels = np.asanyarray(mels, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_sp * mels)


def mel_filter_bank(sr, n_fft, n_mels):
    """librosa.filters.mel (Slaney, no HTK) in float32, as the model was trained with; only which weights are > 0 matters."""
    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(n_mels):
        weights[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(0.0), nn.Linear(inner, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary_embed):
        super().__init__()
        self.heads = heads
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)
        q = self.rotary_embed.rotate_queries_or_keys(q)
        k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out * rearrange(self.to_gates(x), 'b n h -> b h n 1').sigmoid()
        return self.to_out(rearrange(out, 'b h n d -> b n (h d)'))


class Transformer(nn.Module):
    def __init__(self, *, dim, depth, dim_head, heads, rotary_embed):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head, rotary_embed), FeedForward(dim)]) for _ in range(depth)])
        self.norm = RMSNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim)) for dim_in in dim_inputs])

    def forward(self, x):
        return torch.stack([net(part) for part, net in zip(x.split(self.dim_inputs, dim=-1), self.to_features)], dim=-2)


def _mlp(dim_in, dim_out, dim_hidden, depth):
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
    layers = []
    for index, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if index < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs, depth, expansion=4):
        super().__init__()
        self.to_freqs = nn.ModuleList([nn.Sequential(_mlp(dim, dim_in * 2, dim * expansion, depth), nn.GLU(dim=-1)) for dim_in in dim_inputs])

    def forward(self, x):
        return torch.cat([mlp(band) for band, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


class MelBandRoformer(nn.Module):
    def __init__(self, dim, *, depth, stereo, num_stems, time_transformer_depth, freq_transformer_depth, num_bands, dim_head, heads,
                 sample_rate, stft_n_fft, stft_hop_length, stft_win_length, mask_estimator_depth):
        super().__init__()
        self.audio_channels = 2 if stereo else 1
        time_rotary, freq_rotary = RotaryEmbedding(dim=dim_head), RotaryEmbedding(dim=dim_head)
        kwargs = dict(dim=dim, heads=heads, dim_head=dim_head)
        self.layers = nn.ModuleList([nn.ModuleList([Transformer(depth=time_transformer_depth, rotary_embed=time_rotary, **kwargs),
                                                    Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary, **kwargs)])
                                     for _ in range(depth)])
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length, normalized=False)
        freqs = stft_n_fft // 2 + 1
        bank = torch.from_numpy(mel_filter_bank(sample_rate, stft_n_fft, num_bands))
        bank[0][0] = 1.0
        bank[-1, -1] = 1.0
        freqs_per_band = bank > 0
        if not freqs_per_band.any(dim=0).all():
            raise ValueError('Every frequency must belong to a mel band')
        freq_indices = repeat(torch.arange(freqs), 'f -> b f', b=num_bands)[freqs_per_band]
        if stereo:
            freq_indices = rearrange(repeat(freq_indices, 'f -> f s', s=2) * 2 + torch.arange(2), 'f s -> (f s)')
        self.register_buffer('freq_indices', freq_indices, persistent=False)
        num_freqs_per_band = reduce(freqs_per_band, 'b f -> b', 'sum')
        self.register_buffer('num_bands_per_freq', reduce(freqs_per_band, 'b f -> f', 'sum'), persistent=False)
        dims = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())
        self.band_split = BandSplit(dim, dims)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, dims, mask_estimator_depth) for _ in range(num_stems)])

    def forward(self, raw_audio):
        """``raw_audio`` (batch, channels, samples) → the voices, same shape."""
        device = raw_audio.device
        batch, channels, _ = raw_audio.shape
        flat, shape = pack([raw_audio], '* t')
        window = self.stft_window_fn(device=device)
        stft = torch.view_as_real(torch.stft(flat, **self.stft_kwargs, window=window, return_complex=True))
        stft = unpack(stft, shape, '* f t c')[0]
        stft = rearrange(stft, 'b s f t c -> b (f s) t c')
        x = rearrange(stft[torch.arange(batch, device=device)[..., None], self.freq_indices], 'b f t c -> b t (f c)')
        x = self.band_split(x)
        for time_transformer, freq_transformer in self.layers:
            x = rearrange(x, 'b t f d -> b f t d')
            x, ps = pack([x], '* t d')
            x = unpack(time_transformer(x), ps, '* t d')[0]
            x = rearrange(x, 'b f t d -> b t f d')
            x, ps = pack([x], '* f d')
            x = unpack(freq_transformer(x), ps, '* f d')[0]
        stems = len(self.mask_estimators)
        masks = rearrange(torch.stack([fn(x) for fn in self.mask_estimators], dim=1), 'b n t (f c) -> b n f t c', c=2)
        stft = torch.view_as_complex(rearrange(stft, 'b f t c -> b 1 f t c'))
        masks = torch.view_as_complex(masks.contiguous()).type(stft.dtype)
        scatter = repeat(self.freq_indices, 'f -> b n f t', b=batch, n=stems, t=stft.shape[-1])
        summed = torch.zeros_like(repeat(stft, 'b 1 ... -> b n ...', n=stems)).scatter_add_(2, scatter, masks)
        averaged = summed / repeat(self.num_bands_per_freq, 'f -> (f r) 1', r=channels).clamp(min=1e-8)
        stft = rearrange(stft * averaged, 'b n (f s) t -> (b n s) f t', s=self.audio_channels)
        audio = torch.istft(stft, **self.stft_kwargs, window=window, return_complex=False)
        audio = rearrange(audio, '(b n s) t -> b n s t', b=batch, s=self.audio_channels, n=stems)
        return audio[:, 0] if stems == 1 else audio


def load(path, device):
    from safetensors.torch import load_file
    model = MelBandRoformer(**CONFIG).eval()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device)
