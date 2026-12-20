"""Read the C500 device image produced by our trusted MACA 3.5 compiler.

This checks the compiler's output before the host library is loaded. Runtime
occupancy still has to be queried for the actual stub on the current device.
"""

import hashlib
import struct

_BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
_TARGET = b"maca-mxc-metax-macahca--xcore1000"
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")


class ImageError(ValueError):
    """The image cannot be verified for this native route."""


def _slice(blob, start, length):
    if start < 0 or length < 0 or start + length > len(blob):
        raise ImageError("truncated object")
    return blob[start:start + length]


def _label(table, start):
    end = table.find(b"\0", start)
    if end < 0:
        raise ImageError("invalid ELF name")
    return table[start:end]


def _sections(blob):
    """Only ELF64 little-endian, with a regular section table."""
    if len(blob) < 64 or blob[:7] != b"\x7fELF\x02\x01\x01":
        raise ImageError("ELF64 little-endian required")
    table, = struct.unpack_from("<Q", blob, 40)
    stride, count, strings = struct.unpack_from("<HHH", blob, 58)
    if stride != _SECTION.size or not 0 < strings < count or table < 64:
        raise ImageError("invalid ELF section table")
    rows = list(_SECTION.iter_unpack(_slice(blob, table, stride * count)))
    names = _slice(blob, *rows[strings][4:6])
    sections = {}
    for row in rows:
        if row[1] in (0, 8):  # NULL and NOBITS have no file data.
            continue
        key = _label(names, row[0])
        if key in (b".mc_fatbin", b".note", b".dynstr", b".dynsym"):
            if key in sections:
                raise ImageError("duplicate device section")
            sections[key] = _slice(blob, *row[4:6])
    return sections


def _object(bundle):
    if not bundle.startswith(_BUNDLE):
        raise ImageError("missing Clang offload bundle")
    count, = struct.unpack("<Q", _slice(bundle, len(_BUNDLE), 8))
    cursor = len(_BUNDLE) + 8
    selected = []
    for _ in range(count):
        start, length, size = struct.unpack("<QQQ", _slice(bundle, cursor, 24))
        cursor += 24
        target = _slice(bundle, cursor, size)
        cursor += size
        if target == _TARGET:
            selected.append((start, length))
    if len(selected) != 1 or selected[0][0] < cursor:
        raise ImageError("expected one xcore1000 ELF image")
    return _slice(bundle, *selected[0])


def _decode(note):
    try:
        import msgpack
    except ImportError as exc:
        raise ImageError("install msgpack in the MACA Python environment") from exc
    size, length, kind = struct.unpack("<III", _slice(note, 0, 12))
    if size != 6 or kind != 48 or _slice(note, 12, size) != b"MetaX\0":
        raise ImageError("unexpected device note")
    if len(note) != 20 + ((length + 3) & ~3):
        raise ImageError("unexpected note size")
    data = msgpack.unpackb(_slice(note, 20, length), raw=False)
    kernels = data["macahca.kernels"]
    if data["macahca.version"] != [1, 0] or len(kernels) != 1:
        raise ImageError("expected a single MACA 1.0 kernel")
    return kernels[0]


def inspect_library(library):
    """Extract identity and resource facts. No CDLL, subprocess or device access."""
    try:
        image = _object(_sections(library)[b".mc_fatbin"])
        parts = _sections(image)
        header = _decode(parts[b".note"])
        symbol = header[".name"]
        names = parts[b".dynstr"]
        sizes = [
            size for name, info, _, index, _, size in _SYMBOL.iter_unpack(parts[b".dynsym"])
            if info == 0x12 and index != 0 and _label(names, name) == symbol.encode("ascii")
        ]
        if len(sizes) != 1 or header[".kd_symbol"] != symbol + ".kd":
            raise ImageError("device entry and kernel note disagree")
        resources = {
            "max_block_size": header[".max_block_size"], "registers": header[".mtreg_count"],
            "scalar_registers": header[".streg_count"], "shared_bytes": header[".share_memory_size"],
            "private_bytes": header[".private_memory_size"], "symbol_bytes": sizes[0],
        }
        if any(type(v) is not int or v < 0 for v in resources.values()):
            raise ImageError("invalid kernel resources")
        return {
            "symbol": symbol, "binary_sha256": hashlib.sha256(library).hexdigest(),
            "device_sha256": hashlib.sha256(image).hexdigest(), **resources,
        }
    except ImageError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, struct.error) as exc:
        raise ImageError("unrecognized MACA binary metadata") from exc


def require_panel(record, dims):
    """Match the exact ABI emitted by panel.mbt. Reject spills before launch."""
    m, n, k = dims
    expected = f"_Z8panel_mmILi{m}ELi{n}ELi{k}EEvPK15__maca_bfloat16S2_PS0_"
    if record["symbol"] != expected:
        raise ImageError("C500 kernel shape or signature differs from the manifest")
    if (
        record["max_block_size"] < 512 or record["private_bytes"] != 0
        or not 0 < record["shared_bytes"] <= 65536 or not 0 < record["symbol_bytes"] < 32768
        or record["registers"] < 1
    ):
        raise ImageError(f"unsuitable C500 panel resources: {record}")
