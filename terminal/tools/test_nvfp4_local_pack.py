"""Tests for tools/nvfp4_local_pack.py: the CSF scale decode, the MXFP8 dequantization, the PLE rows."""
import json
import pathlib
import struct
import sys

import numpy as np
import unittest

try:
    import pytest
except ImportError:                                  # not in requirements.txt: python -m unittest skips this module instead of failing to import it (#3325)
    raise unittest.SkipTest("pytest is not installed")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nvfp4_local_pack as P  # noqa: E402


def _scales(rows, cols, seed, outliers=0.01):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 100, size=(rows, 1))
    s = base + rng.integers(0, 16, size=(rows, cols))
    m = rng.random((rows, cols)) < outliers
    s[m] = rng.integers(0, 127, size=int(m.sum()))
    return s.astype(np.uint8)


@pytest.mark.parametrize("rows,cols", [(32, 8), (640, 160), (2560, 40)])
def test_csf_roundtrip_is_exact(rows, cols):
    s = _scales(rows, cols, rows + cols)
    fixed, exc = P.csf_encode(s)
    assert fixed.shape == (rows // 16, 16 * (1 + cols // 2))     # the shapes of the real tensors
    assert np.array_equal(P.csf_decode(fixed, exc), s)


def test_csf_matches_the_spec_by_hand():
    # one 16-row slab, 4 columns: base bytes 10..25, rows' codes = col index, one exception at row 3 col 2
    rows, cols = 16, 4
    fixed = np.zeros((1, 16 * (1 + cols // 2)), np.uint8)
    fixed[0, :16] = np.arange(10, 26)
    for r in range(rows):
        fixed[0, 16 + r * 2] = 0 | (1 << 4)       # cols 0 (low nibble), 1 (high)
        fixed[0, 16 + r * 2 + 1] = 2 | (3 << 4)   # cols 2, 3
    exc = np.array([(3 * cols + 2) | (99 << 24)], np.uint32)
    got = P.csf_decode(fixed, exc)
    assert got[0].tolist() == [10, 11, 12, 13]
    assert got[5].tolist() == [15, 16, 17, 18]
    assert got[3].tolist() == [13, 14, 99, 16]


def test_csf_rejects_bad_streams():
    with pytest.raises(ValueError):
        P.csf_decode(np.zeros((1, 33), np.uint8), np.zeros(0, np.uint32))
    fixed = np.zeros((1, 32), np.uint8)
    fixed[0, 0] = 250
    with pytest.raises(ValueError):
        P.csf_decode(fixed, np.zeros(0, np.uint32))
    with pytest.raises(ValueError):
        P.csf_decode(np.zeros((1, 32), np.uint8), np.array([16 * 4], np.uint32))


def test_mxfp8_dequant_exact():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    vals = rng.integers(0, 126, size=(4, 64)).astype(np.uint8) | (rng.integers(0, 2, size=(4, 64)).astype(np.uint8) << 7)
    sc = rng.integers(100, 130, size=(4, 2)).astype(np.uint8)
    got = P.mxfp8_dequant(vals, sc).numpy()
    ref = torch.from_numpy(vals).view(torch.float8_e4m3fn).to(torch.float32).numpy().reshape(4, 2, 32)
    ref = ref * np.exp2(sc.astype(np.float64) - 127)[:, :, None]
    assert np.array_equal(got.reshape(4, 2, 32), ref.astype(np.float32))
    # exactly representable in BF16 (what the converter hands on)
    bf = torch.from_numpy(got).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.array_equal(bf, got)


def test_mxfp8_rejects_nan_scale():
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        P.mxfp8_dequant(np.zeros((1, 32), np.uint8), np.full((1, 1), 255, np.uint8))


def test_ple_rows_are_codes_then_scales():
    c = np.arange(160, dtype=np.uint8).reshape(2, 80)
    s = np.arange(20, dtype=np.uint8).reshape(2, 10) + 200
    r = P.interleave_rows(c, s)
    assert r.shape == (2, P.PLE_ROW_BYTES)
    assert np.array_equal(r[1, :80], c[1]) and np.array_equal(r[1, 80:], s[1])


def test_nvfp4_dequant_by_hand():
    # element 2i in the low nibble: byte 0x21 = codes 1 (0.5) and 2 (1.0); 0xF7 = 7 (6.0) and 15 (-6.0)
    codes = np.zeros((1, 8), np.uint8)
    codes[0, 0], codes[0, 1] = 0x21, 0xF7
    sc = np.array([[0x38]], np.uint8)            # E4M3 0x38 = 1.0
    got = P.nvfp4_dequant(codes, sc, 2.0)
    assert got[0, :4].tolist() == [1.0, 2.0, 12.0, -12.0]


def test_e4m3_table_and_bf16_rounding():
    t = P.e4m3_table()
    assert t[0x38] == 1.0 and t[0x7E] == 448.0 and np.isnan(t[0x7F]) and t[0x01] == 2.0 ** -9
    x = np.array([1.0, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -9, -2.5], np.float32)
    b = P.f32_to_bf16_bits(x)
    back = (b.astype(np.uint32) << 16).view(np.float32)
    assert back.tolist() == [1.0, 1.0, 1.0078125, -2.5]    # ties to even; 1+3*2^-9 rounds up


def test_nvfp4_blocks_layout_by_hand():
    # one row of 64 values: codes 0..15 repeated; scales 0x38 0x39 0x3A 0x3B with a sign bit set on the first (dropped)
    codes = np.arange(64) % 16
    packed = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8).reshape(1, 32)
    sc = np.array([[0xB8, 0x39, 0x3A, 0x3B]], np.uint8)
    out = P.nvfp4_blocks(packed, sc)
    assert out.shape == (1, 36)
    assert out[0, :4].tolist() == [0x38, 0x39, 0x3A, 0x3B]
    # within a 16-block: element j in the low nibble, element j+8 in the high one
    blk0 = out[0, 4:12]
    assert [int(b & 15) for b in blk0] == list(range(8)) and [int(b >> 4) for b in blk0] == list(range(8, 16))


def _write_shard(path, tensors):
    """tensors: name -> (dtype, shape, uint8 bytes), written safetensors-style (data after the header)."""
    hdr, data, off = {}, bytearray(), 0
    for name, (dt, shape, buf) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(buf)]}
        data += buf
        off += len(buf)
    hj = json.dumps(hdr).encode("utf-8")
    hj += b" " * (-len(hj) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + data)


def test_checkpoint_reads_the_shard_bytes_exactly(tmp_path):
    a = np.arange(200, dtype=np.uint8)
    _write_shard(tmp_path / "s1.safetensors", {"t.a": ("U8", [100, 2], a.tobytes())})
    d = np.arange(4, dtype=np.uint32)
    c = np.arange(32, dtype=np.uint8)
    _write_shard(tmp_path / "s2.safetensors", {"t.d": ("U32", [4], d.tobytes()), "t.c": ("U8", [8, 4], c.tobytes())})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "t.a": "s1.safetensors", "t.c": "s2.safetensors", "t.d": "s2.safetensors"}}), encoding="utf-8")
    ck = P.Checkpoint(tmp_path)
    assert "t.a" in ck and ck.shape("t.a") == [100, 2] and ck.dtype("t.a") == "U8"
    assert np.array_equal(ck.raw("t.a"), a)                       # the bytes at the tensor's exact range
    assert np.array_equal(ck.array("t.c", np.uint8), c.reshape(8, 4))
    assert np.array_equal(ck.array("t.d", np.uint32), d)          # .view through a fresh buffer
    assert np.array_equal(ck.raw("t.a"), ck.raw("t.a"))           # a second read is still correct


def test_checkpoint_names_a_truncated_shard(tmp_path):
    c = np.arange(32, dtype=np.uint8)
    _write_shard(tmp_path / "s1.safetensors", {"t.c": ("U8", [8, 4], c.tobytes())})
    p = tmp_path / "s1.safetensors"
    p.write_bytes(p.read_bytes()[:-8])                            # the last tensor's range now ends past EOF
    ck = P.Checkpoint(tmp_path)
    with pytest.raises(EOFError):
        ck.raw("t.c")


# ------------------------------------------------------------------ Qwen4-35B-A3B: plain-scale ModelOpt experts (RadixArk)
class _T:
    """A GGUF tensor info, as iq_pack.Model keeps it."""

    def __init__(self, name, shape, type_name="F32", type_id=0, nbytes=0):
        self.name, self.shape, self.type_name, self.type_id, self.offset, self._n = name, shape, type_name, type_id, 0, nbytes

    def expected_bytes(self):
        return self._n


class _G:
    def __init__(self, meta):
        self.metadata, self.data_start = meta, 0


class _FakeTrunk:
    """The few things experts_from_checkpoint and iq_pack.expert_layout read of a trunk view: 2 routed blocks of 4
    experts at K 128 / n_ff 64, an in-file MTP block 2 (not a routing layer), and the trunk's own IQ4_XS experts."""

    def __init__(self, path, k=128, ff=64, n_exp=4, gguf_shapes=None):
        g = _G({"general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1})
        self.files, self.where = [g], {}
        for b in range(3):
            self.where["blk.%d.ffn_gate_inp.weight" % b] = (g, _T("blk.%d.ffn_gate_inp.weight" % b, [k, n_exp]), None, path)
            for role, shape in (gguf_shapes or {"gate": [k, ff, n_exp], "up": [k, ff, n_exp], "down": [ff, k, n_exp]}).items():
                n = "blk.%d.ffn_%s_exps.weight" % (b, role)
                self.where[n] = (g, _T(n, shape, "IQ4_XS", 23, 1), None, path)

    def bytes(self, name):
        raise AssertionError("the trunk's own bytes are not read for %s" % name)


def _radixark_ckpt(folder, n_layers=2, n_exp=4, k=128, ff=64, input_scale=True, seed=5):
    """A ModelOpt NVFP4 checkpoint in RadixArk's form: per expert U8 weight [rows, K/2], plain F8_E4M3 weight_scale
    [rows, K/16], F32 weight_scale_2 and input_scale scalars."""
    rng = np.random.default_rng(seed)
    t = {}
    for l in range(n_layers):
        for e in range(n_exp):
            for role, (rows, kk) in (("gate", (ff, k)), ("up", (ff, k)), ("down", (k, ff))):
                b = P.EXPERT_NAME % (l, e, role)
                t[b + "weight"] = ("U8", [rows, kk // 2], rng.integers(0, 256, (rows, kk // 2), dtype=np.uint8).tobytes())
                t[b + "weight_scale"] = ("F8_E4M3", [rows, kk // 16], rng.integers(16, 120, (rows, kk // 16), dtype=np.uint8).tobytes())
                t[b + "weight_scale_2"] = ("F32", [], np.float32(1e-3 * (1 + l + e)).tobytes())
                if input_scale:
                    t[b + "input_scale"] = ("F32", [], np.float32(0.5).tobytes())
    _write_shard(folder / "model-00001-of-00001.safetensors", t)
    return P.Checkpoint(folder)


def test_qwen4_geometry_from_trunk_and_checkpoint(tmp_path):
    ck = _radixark_ckpt(tmp_path)
    n_layers, n_exp, geo, plain = P.expert_geometry(_FakeTrunk(tmp_path / "t.gguf"), ck)
    assert (n_layers, n_exp, plain) == (2, 4, True)                     # the MTP block 2 is not a routing layer
    assert geo == {"gate": (128, 64), "up": (128, 64), "down": (64, 128)}


def test_qwen4_geometry_refuses_a_checkpoint_of_another_shape(tmp_path):
    ck = _radixark_ckpt(tmp_path)
    trunk = _FakeTrunk(tmp_path / "t.gguf", gguf_shapes={"gate": [256, 64, 4], "up": [256, 64, 4], "down": [64, 256, 4]})
    with pytest.raises(ValueError, match="ffn_gate_exps"):
        P.expert_geometry(trunk, ck)


def test_qwen4_experts_replace_the_trunks_own(tmp_path):
    pytest.importorskip("_paths").gguf_lib()
    ck = _radixark_ckpt(tmp_path, input_scale=False)
    m = P.experts_from_checkpoint(_FakeTrunk(tmp_path / "t.gguf"), ck)
    t = m.where["blk.1.ffn_down_exps.weight"][1]
    assert (t.type_name, t.shape) == ("NVFP4", [64, 128, 4])
    assert t.expected_bytes() == 4 * 128 * (64 // 64) * 36
    want = np.stack([P.nvfp4_blocks(ck.array(P.EXPERT_NAME % (1, e, "down") + "weight", np.uint8),
                                    ck.array(P.EXPERT_NAME % (1, e, "down") + "weight_scale", np.uint8)).reshape(-1) for e in range(4)])
    assert np.array_equal(m.bytes("blk.1.ffn_down_exps.weight"), want.reshape(-1))
    s = np.frombuffer(m.bytes("blk.1.ffn_up_exps.scale").tobytes(), np.float32)
    assert np.allclose(s, [1e-3 * (2 + e) for e in range(4)])
    assert "blk.1.ffn_up_exps.input_scale" not in m.where                # absent in the checkpoint: not invented
    assert "blk.2.ffn_gate_exps.weight" in m.where and m.where["blk.2.ffn_gate_exps.weight"][1].type_name == "IQ4_XS"


def test_qwen4_pack_blob_matches_verify_pack(tmp_path):
    """What iq_pack writes per expert (its layout from expert_layout, the per-role bytes and the .scale tail) is
    expert_blob byte for byte, and verify-pack reads it back through native_experts.txt."""
    pytest.importorskip("_paths").gguf_lib()
    import iq_pack
    ck = _radixark_ckpt(tmp_path)
    src = tmp_path / "t.gguf"
    m = P.experts_from_checkpoint(_FakeTrunk(src), ck)
    got = iq_pack.expert_layout(m, src)
    assert not isinstance(got, str), got
    layout, text, n_expert, total = got
    assert n_expert == 4 and len(layout) == 2
    blob = layout[0][4]
    assert blob == 3 * 64 * 128 // 64 * 36 + iq_pack.NVFP4_TAIL
    pack = tmp_path / "pack"
    pack.mkdir()
    out = bytearray()
    for l, _gt, _dt, off, b, ts in layout:
        parts = [m.bytes(t.name).reshape(n_expert, -1) for t in ts]
        tail = np.zeros((n_expert, 4), np.float32)
        for i, r in enumerate(iq_pack.ROLES):
            tail[:, i] = np.frombuffer(m.bytes("blk.%d.ffn_%s_exps.scale" % (l, r)).tobytes(), np.float32)
        chunk = np.concatenate(parts + [tail.view(np.uint8)], axis=1)
        assert off == len(out)
        for e in range(n_expert):
            assert chunk[e].tobytes() == P.expert_blob(ck, l, e, True)
        out += chunk.tobytes()
    assert len(out) == total
    (pack / "experts.bin").write_bytes(bytes(out))
    (pack / "native_experts.txt").write_text(text, encoding="utf-8")
    ns = type("A", (), {"model": str(tmp_path), "pack": str(pack), "experts": 4, "seed": 3})
    assert P.cmd_verify_pack(ns) == 0
    out[layout[1][3] + 3 * blob + 40] ^= 1                                 # one code byte of layer 1, expert 3
    (pack / "experts.bin").write_bytes(bytes(out))
    assert P.cmd_verify_pack(ns) == 1
