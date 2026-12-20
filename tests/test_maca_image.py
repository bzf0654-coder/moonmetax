"""Synthetic ELF containers for the offline native resource reader."""

import hashlib
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime"), *sys.path]):
    import moonmetax_image as image


SYMBOL = "_Z8panel_mmILi2048ELi2048ELi2048EEvPK15__maca_bfloat16S2_PS0_"
SHAPE = (2048,) * 3


def elf(sections):
    names = b"\0.shstrtab\0" + b"".join(key + b"\0" for key in sections)
    data = bytearray(64)
    data[:7] = b"\x7fELF\x02\x01\x01"
    rows = bytearray(64)
    for key, value in {b".shstrtab": names, **sections}.items():
        rows.extend(struct.pack(
            "<IIQQQQIIQQ", names.index(key), 1, 0, 0, len(data), len(value), 0, 0, 0, 0,
        ))
        data.extend(value)
    struct.pack_into("<Q", data, 40, len(data))
    struct.pack_into("<HHH", data, 58, 64, 2 + len(sections), 1)
    return bytes(data + rows)


def library(device, targets=(image._TARGET,)):
    entries = [(image._TARGET + b"-bc", b"\x7fELF decoy")] + [(t, device) for t in targets]
    header = bytearray(b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries)))
    start = len(header) + sum(24 + len(t) for t, _ in entries)
    payload = bytearray()
    for target, body in entries:
        header.extend(struct.pack("<QQQ", start + len(payload), len(body), len(target)) + target)
        payload.extend(body)
    return elf({b".mc_fatbin": bytes(header + payload)})


class ImageTests(unittest.TestCase):
    def setUp(self):
        note = struct.pack("<III", 6, 4, 48) + b"MetaX\0\0\0test"
        self.device = elf({
            b".note": note, b".dynstr": b"\0" + SYMBOL.encode() + b"\0",
            b".dynsym": bytes(24) + struct.pack("<IBBHQQ", 1, 0x12, 3, 7, 0x1100, 9376),
        })
        self.library = library(self.device)
        self.header = {
            ".name": SYMBOL, ".kd_symbol": SYMBOL + ".kd", ".max_block_size": 512,
            ".mtreg_count": 182, ".streg_count": 16, ".private_memory_size": 0,
            ".share_memory_size": 65536,
        }
        self.note = {"macahca.kernels": [self.header], "macahca.version": [1, 0]}
        self.unpack = Mock(return_value=self.note)
        modules = patch.dict(sys.modules, {"msgpack": SimpleNamespace(unpackb=self.unpack)})
        modules.start()
        self.addCleanup(modules.stop)

    def test_finds_device_by_bundle_target_not_first_magic(self):
        row = image.inspect_library(self.library)
        self.unpack.assert_called_once_with(b"test", raw=False)
        self.assertEqual(row["device_sha256"], hashlib.sha256(self.device).hexdigest())
        self.assertEqual(row["binary_sha256"], hashlib.sha256(self.library).hexdigest())
        self.assertEqual(row["symbol_bytes"], 9376)
        self.assertEqual(row["registers"], 182)
        self.assertEqual(row["scalar_registers"], 16)
        self.assertEqual(row["shared_bytes"], 65536)
        image.require_panel(row, SHAPE)

    def test_no_implicit_fallback_to_other_images(self):
        for payload in (
            b"", self.library[:-1], self.library[:63], library(self.device, ()),
            library(self.device, (image._TARGET,) * 2),
            library(self.device, (b"other",)), library(self.device[:80]),
            self.library.replace(b"MetaX", b"Other"), self.library.replace(b".note", b".noop"),
            self.library.replace(b"panel_mm", b"panel_mx"),
        ):
            with self.assertRaises(image.ImageError):
                image.inspect_library(payload)

    def test_missing_decoder_or_invalid_note_cannot_pass(self):
        with patch.dict(sys.modules, {"msgpack": None}), self.assertRaises(image.ImageError):
            image.inspect_library(self.library)
        for data in ({}, {"macahca.kernels": []}, {**self.note, "macahca.version": [2, 0]},
                     {**self.note, "macahca.kernels": [self.header, self.header]}):
            self.unpack.return_value = data
            with self.assertRaises(image.ImageError):
                image.inspect_library(self.library)
        self.unpack.return_value = self.note
        for value in (-1, True, None, "0"):
            self.header[".private_memory_size"] = value
            with self.assertRaises(image.ImageError):
                image.inspect_library(self.library)

    def test_reject_unusable_image_without_inferring_runtime_occupancy(self):
        row = image.inspect_library(self.library)
        self.assertNotIn("active_blocks_per_mp", row)
        with self.assertRaises(image.ImageError):
            image.require_panel(row, (2048, 256, 64))
        for field, bad in (
            ("max_block_size", 256), ("registers", 0), ("private_bytes", 16),
            ("symbol_bytes", 0), ("symbol_bytes", 32768), ("shared_bytes", 65537),
        ):
            with self.assertRaises(image.ImageError):
                image.require_panel({**row, field: bad}, SHAPE)
