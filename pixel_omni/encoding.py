import operator

import torch


class Text2PixelColor:
    """Pack UTF-8 into RGB triplets. Keep the original byte length for exact decoding."""

    def __call__(self, text: str, *, return_length=False):
        if not isinstance(text, str):
            raise TypeError("text must be str")
        raw = bytearray(text.encode("utf-8"))
        length = len(raw)
        raw.extend(b"\x00" * (-length % 3))
        pixels = (torch.frombuffer(raw, dtype=torch.uint8).view(-1, 3) if length
                  else torch.empty((0, 3), dtype=torch.uint8))
        return (pixels, length) if return_length else pixels


class PixelColor2Text:
    """Decode one RGB sequence.

    A known byte_length preserves genuine trailing NUL characters. Without a
    length, trim_padding=True strips all trailing zero bytes, including data.
    """

    def __call__(self, pixels, trim_padding=False, errors="replace", *, byte_length=None):
        x = torch.as_tensor(pixels).detach().cpu()
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError("Decode one sample at a time")
            x = x[0]
        if x.ndim != 2 or x.shape[-1] != 3:
            raise ValueError("Expected [sequence, 3]")
        if x.is_complex() or x.dtype == torch.bool:
            raise TypeError("Pixel channels must contain real numeric byte values")
        if x.is_floating_point():
            if not torch.isfinite(x).all() or not torch.equal(x, x.trunc()):
                raise ValueError("Pixel channels must be finite integers")
        if x.dtype != torch.uint8:
            values = x if x.is_floating_point() else x.to(torch.int64)
            if ((values < 0) | (values > 255)).any():
                raise ValueError("Pixel channels must be in [0, 255]")
        flat = x.to(torch.uint8).reshape(-1)
        if byte_length is not None:
            if isinstance(byte_length, bool):
                raise TypeError("byte_length must be an integer")
            length = operator.index(byte_length)
            if not 0 <= length <= flat.numel():
                raise ValueError("byte_length exceeds the available bytes or is negative")
            flat = flat[:length]
        raw = flat.contiguous().numpy().tobytes()
        if byte_length is None and trim_padding:
            raw = raw.rstrip(b"\x00")
        return raw.decode("utf-8", errors=errors)


encode_text = Text2PixelColor()
decode_pixels = PixelColor2Text()
