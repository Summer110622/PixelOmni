import pytest
import torch

from pixel_omni.encoding import decode_pixels, encode_text


@pytest.mark.parametrize("text", ["", "Pixel", "こんにちは", "🌈", "Pixel: こんにちは 🌈"])
def test_utf8_roundtrip(text):
    pixels = encode_text(text)
    assert pixels.dtype == torch.uint8
    assert pixels.ndim == 2 and pixels.shape[-1] == 3
    assert decode_pixels(pixels, trim_padding=True) == text


def test_invalid_shape_is_rejected():
    with pytest.raises(ValueError):
        decode_pixels(torch.zeros(2, 4))


def test_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        decode_pixels(torch.tensor([[0, 256, 0]]))


@pytest.mark.parametrize("text", ["", "\0", "\0\0", "\0\0\0", "A", "A\0", "A\0\0",
                                  "𠮷\0", "小\0鳥\0\0"])
def test_explicit_length_is_lossless_even_with_trailing_nuls(text):
    pixels, length = encode_text(text, return_length=True)
    assert length == len(text.encode("utf-8"))
    assert torch.equal(encode_text(text), pixels)
    assert decode_pixels(pixels, byte_length=length) == text
    assert decode_pixels(pixels.unsqueeze(0), byte_length=length, trim_padding=True) == text


def test_zero_padding_requires_length_to_disambiguate():
    assert torch.equal(encode_text("A"), encode_text("A\0"))
    assert decode_pixels(encode_text("A\0"), trim_padding=True) == "A"
    assert decode_pixels(encode_text("A\0")) == "A\0\0"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 42.5])
def test_invalid_numeric_bytes_do_not_silently_round_or_wrap(bad):
    with pytest.raises(ValueError):
        decode_pixels(torch.tensor([[0.0, bad, 0.0]]))


@pytest.mark.parametrize("bad", [True, 1j])
def test_nonbyte_types_are_rejected(bad):
    with pytest.raises(TypeError):
        decode_pixels(torch.tensor([[bad, bad, bad]]))


@pytest.mark.parametrize("length,exc", [(-1, ValueError), (4, ValueError),
                                        (1.5, TypeError), (True, TypeError)])
def test_invalid_explicit_length(length, exc):
    with pytest.raises(exc):
        decode_pixels(encode_text("x"), byte_length=length)


def test_invalid_utf8_default_and_strict_opt_in():
    x = torch.tensor([[255, 65, 66]], dtype=torch.uint8)
    assert decode_pixels(x) == "\ufffdAB"
    with pytest.raises(UnicodeDecodeError):
        decode_pixels(x, errors="strict")
