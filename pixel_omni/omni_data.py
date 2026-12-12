"""Input preparation for Omni Pixel. Only the requested file decoders are imported."""
from pathlib import Path
import math
import operator

import numpy as np
import torch

from .encoding import encode_text

TEXT, IMAGE, AUDIO, VIDEO = range(4)
EOS, IGNORE = 256, -100


def _sample_indices(count, limit):
    if count <= 0:
        raise ValueError("A video must contain at least one decodable frame")
    return np.linspace(0, count - 1, min(count, limit)).round().astype(int)


def _frames(value, limit):
    if not isinstance(value, (str, Path)):
        for i in _sample_indices(len(value), limit):
            yield value[i]
        return
    import cv2
    cap = cv2.VideoCapture(str(value))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {value}")
        for i in _sample_indices(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), limit):
            if i and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)):
                raise ValueError(f"Cannot seek to frame {i}")
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {i}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _rgb_patches(value, size, patch):
    from PIL import Image, ImageOps

    def convert(im):
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.BILINEAR)
        return np.array(im, dtype=np.uint8)

    if isinstance(value, (str, Path)):
        with Image.open(value) as im:
            rgb = convert(im)
    elif isinstance(value, Image.Image):
        rgb = convert(value)
    else:
        rgb = np.asarray(value)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [H,W,3]")
        if rgb.shape[:2] != (size, size):
            rgb = convert(Image.fromarray(rgb))
    grid = size // patch
    tiles = rgb.reshape(grid, patch, grid, patch, 3).transpose(0, 2, 1, 3, 4)
    return torch.from_numpy(tiles.reshape(grid * grid, -1).copy())


def _pcm(value, rate, max_bytes):
    """Convert mono/stereo input to mono little-endian signed PCM16."""
    if isinstance(value, (str, Path)):
        import soundfile as sf
        with sf.SoundFile(str(value)) as f:
            sr = f.samplerate
            if len(f) * rate * 2 > max_bytes * sr:
                raise ValueError("Audio exceeds the input budget")
            wave = f.read(dtype="float32")
    else:
        wave, sr = value
        sr = operator.index(sr)
        wave = np.asarray(wave)
    if sr <= 0 or wave.ndim not in (1, 2) or wave.size == 0:
        raise ValueError("Expected nonempty [samples] or [samples,channels] and positive sample rate")
    if len(wave) * rate * 2 > max_bytes * sr:
        raise ValueError("Audio exceeds the input budget")
    if wave.dtype == np.int16:
        wave = wave.astype(np.float32) / 32768
    elif wave.dtype.kind != "f" or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite floats or int16 samples")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sr != rate:
        from scipy.signal import resample_poly
        divisor = math.gcd(sr, rate)
        wave = resample_poly(wave, rate // divisor, sr // divisor)
    pcm = np.clip(np.rint(np.clip(wave, -1, 1) * 32768), -32768, 32767).astype("<i2")
    return torch.from_numpy(pcm.view(np.uint8))


class OmniProcessor:
    """A batch is a list of ordered lists of one-key parts, plus optional target strings."""

    def __init__(self, config):
        self.config = config
        self.width = 3 * config.patch_size ** 2
        self.text_width = 3 * config.text_patch_pixels

    def pack_text(self, texts):
        """Pack UTF-8 directly into a compact, right-padded CPU batch."""
        if not texts or isinstance(texts, str) or not all(isinstance(s, str) and s for s in texts):
            raise ValueError("Expected a batch of nonempty strings")
        rows = [s.encode("utf-8") for s in texts]
        sizes = list(map(len, rows))
        width = self.text_width
        count = (max(sizes) + width - 1) // width
        if count > self.config.max_source_patches:
            raise ValueError("max_source_patches exceeded")
        buf = bytearray().join(row.ljust(count * width, b"\0") for row in rows)
        values = torch.frombuffer(buf, dtype=torch.uint8).view(len(rows), count, width)
        meta = torch.zeros(len(rows), count, 4, dtype=torch.long)
        lengths = torch.tensor(sizes)[:, None] - torch.arange(count) * width
        meta[..., 1] = lengths.clamp_(0, width)
        meta[:, 0, 2] = 1
        return {"source_values": values, "source_metadata": meta}

    def _pack(self, parts):
        cfg = self.config
        blocks, metadata = [], []
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ValueError("Expected a nonempty sequence of input parts")

        def append(kind, values, valid_last, frame=0):
            count = len(values)
            if not count or len(metadata) + count > cfg.max_source_patches:
                raise ValueError("Empty source or max_source_patches exceeded")
            blocks.append(values)
            for j in range(count):
                metadata.append((kind, valid_last if j == count - 1 else values.size(1),
                                 int(j == 0 and frame <= 1), frame))

        for part in parts:
            if not isinstance(part, dict) or len(part) != 1:
                raise ValueError("Each part needs exactly one of text, image, audio, video")
            key, value = next(iter(part.items()))
            if key == "text":
                rgb, n = encode_text(value, return_length=True)
                w = self.text_width
                raw = torch.nn.functional.pad(rgb.flatten(), (0, -rgb.numel() % w))
                append(TEXT, raw.view(-1, w), n % w or w)
            elif key == "image":
                append(IMAGE, _rgb_patches(value, cfg.image_size, cfg.patch_size), self.width)
            elif key == "audio":
                remaining = cfg.max_source_patches - len(metadata)
                raw = _pcm(value, cfg.sample_rate, remaining * self.width)
                padded = torch.nn.functional.pad(raw, (0, -raw.numel() % self.width))
                append(AUDIO, padded.view(-1, self.width), raw.numel() % self.width or self.width)
            elif key == "video":
                for frame, image in enumerate(_frames(value, cfg.max_frames), start=1):
                    append(VIDEO, _rgb_patches(image, cfg.image_size, cfg.patch_size), self.width, frame)
            else:
                raise ValueError(f"Unknown input kind: {key}")
        values = torch.zeros(len(metadata), self.width, dtype=torch.uint8)
        pos = 0
        for block in blocks:
            values[pos:pos + len(block), :block.size(1)] = block
            pos += len(block)
        return values, torch.tensor(metadata, dtype=torch.long)

    def __call__(self, inputs, targets=None):
        if not inputs:
            raise ValueError("Empty batch")
        if all(isinstance(row, (tuple, list)) and len(row) == 1 and isinstance(row[0], dict)
               and row[0].keys() == {"text"} for row in inputs):
            batch = self.pack_text([row[0]["text"] for row in inputs])
        else:
            packed = [self._pack(parts) for parts in inputs]
            n = max(len(v) for v, _ in packed)
            source = torch.zeros(len(inputs), n, self.width, dtype=torch.uint8)
            metadata = torch.zeros(len(inputs), n, 4, dtype=torch.long)
            for i, (values, meta) in enumerate(packed):
                source[i, :len(values)] = values
                metadata[i, :len(meta)] = meta
            batch = {"source_values": source, "source_metadata": metadata}
        if targets is not None:
            if isinstance(targets, str) or len(targets) != len(inputs):
                raise ValueError("Provide exactly one target string per input")
            rows = []
            for s in targets:
                if not isinstance(s, str):
                    raise TypeError("Target must be a string")
                raw = list(s.encode("utf-8")) + [EOS]
                if len(raw) > self.config.max_position_embeddings * 3:
                    raise ValueError("Target plus EOS exceeds the decoder context")
                rows.append(torch.tensor(raw, dtype=torch.long))
            columns = 3 * ((max(map(len, rows)) + 2) // 3)
            labels = torch.full((len(inputs), columns), IGNORE, dtype=torch.long)
            for i, row in enumerate(rows):
                labels[i, :len(row)] = row
            batch["labels"] = labels.view(len(inputs), -1, 3)
        return batch
