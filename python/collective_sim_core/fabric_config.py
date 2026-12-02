"""Bounded byte-oriented ConfigLines reader and native C-locale conversions for fabric .topo files."""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
from fractions import Fraction
import locale
import math
import os
import re
import stat
import sys
from typing import Any, Dict, Optional, Tuple


# `GpusPerServer` of a fabric file that does not state it: `rail_ocs_config.h` and
# `rail_ocs3_config.h` start from eight, and `rail3_config.cpp` refuses the file.
_FABRIC_FILE_SERVER_SIZE_WHEN_UNSTATED = {"rail3": None, "rail_ocs": 8, "rail_ocs3": 8}
# Native defaults from rail3_config.h, rail_ocs_config.h, and rail_ocs3_config.h.
_FABRIC_FILE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "rail3": {"gpus_per_server": None, "link_speed_gbps": 0.0, "link_latency_ns": 0, "switch_latency_ns": 0},
    "rail_ocs": {
        "gpus_per_server": 8, "link_speed_gbps": 0.0, "link_latency_ns": 1000, "switch_latency_ns": 0,
        "ocs_link_latency_ns": 0, "ocs_switch_latency_ns": 0,
    },
    "rail_ocs3": {
        "gpus_per_server": 8, "link_speed_gbps": 0.0, "link_latency_ns": 1000, "switch_latency_ns": 0,
        "ocs_link_latency_ns": 0, "ocs_switch_latency_ns": 0,
    },
}
_FABRIC_HARDWARE_KEYS: Dict[str, Dict[bytes, Tuple[str, str]]] = {
    "rail3": {
        b"GpusPerServer": ("gpus_per_server", "uint32"),
        b"LinkSpeedGbps": ("link_speed_gbps", "double"),
        b"LinkLatencyNs": ("link_latency_ns", "uint32"),
        b"SwitchLatencyNs": ("switch_latency_ns", "uint32"),
    },
    "rail_ocs": {
        b"GpusPerServer": ("gpus_per_server", "uint32"),
        b"LinkSpeedGbps": ("link_speed_gbps", "double"),
        b"LinkLatencyNs": ("link_latency_ns", "uint32"),
        b"SwitchLatencyNs": ("switch_latency_ns", "uint32"),
        b"OcsLinkLatencyNs": ("ocs_link_latency_ns", "uint32"),
        b"OcsSwitchLatencyNs": ("ocs_switch_latency_ns", "uint32"),
    },
    "rail_ocs3": {
        b"GpusPerServer": ("gpus_per_server", "uint32"),
        b"LinkSpeedGbps": ("link_speed_gbps", "double"),
        b"LinkLatencyNs": ("link_latency_ns", "uint32"),
        b"SwitchLatencyNs": ("switch_latency_ns", "uint32"),
        b"OcsLinkLatencyNs": ("ocs_link_latency_ns", "uint32"),
        b"OcsSwitchLatencyNs": ("ocs_switch_latency_ns", "uint32"),
    },
}
# The part of a field `std::stoul` reads in the C locale: white space, an optional sign, decimal
# digits; the second group holds the digits after the leading zeroes.
_STOUL_DECIMAL = re.compile(rb"[ \t\n\v\f\r]*([+-]?)(?=[0-9])0*([0-9]*)")
# Fallback C99 hexadecimal and decimal floating-point prefixes for non-glibc platforms.
_STOD_HEX = re.compile(
    rb"[ \t\n\v\f\r]*([+-]?0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?)"
)
_STOD_DECIMAL = re.compile(
    rb"[ \t\n\v\f\r]*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
)
_NONZERO_HEX_DIGIT = re.compile(rb"[1-9a-fA-F]")
_NONZERO_DEC_DIGIT = re.compile(rb"[1-9]")
# The most decimal digits of a value of `unsigned long` (64 bits).
_UNSIGNED_LONG_DIGITS = len(str(2**64 - 1))
# How much of an unreadable line an error message quotes.
_QUOTED_LINE_BYTES = 80
# How much of a line the fabric-file reader takes at a time.
_READ_CHUNK_BYTES = 1 << 16
# The part of a field that decides `_stoul_as_uint32` of it, matched against what is kept of the
# field so far and the next piece: the white space before the sign, the sign, the leading zeroes,
# the digits after them and the character that ends them. Of a field, only the sign, one leading
# zero, at most one digit more than `_UNSIGNED_LONG_DIGITS` and the ending character are kept.
_STOUL_PREFIX = re.compile(rb"[ \t\n\v\f\r]*([+-]?)(0*)([0-9]*)(.?)")


def _load_c_strtod_l() -> Tuple[Any, Optional[int]]:
    """Load thread-safe C-locale `strtod_l` from libc when available so ERANGE matches native `std::stod`."""
    try:
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name, use_errno=True)
        newlocale = libc.newlocale
        newlocale.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p]
        newlocale.restype = ctypes.c_void_p
        strtod_l = libc.strtod_l
        strtod_l.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        strtod_l.restype = ctypes.c_double
        mask = (1 << locale.LC_CTYPE) | (1 << locale.LC_NUMERIC)
        c_loc = newlocale(mask, b"C", None)
        if c_loc:
            return strtod_l, int(c_loc)
    except Exception:
        pass
    return None, None


_C_STRTOD_L, _C_LOCALE = _load_c_strtod_l()


def _stoul_as_uint32(field: bytes) -> Optional[int]:
    """`(uint32_t)std::stoul` of a field as the fabric readers compute it, or None where `std::stoul` throws.

    A value beyond `unsigned long` (64 bits) throws; a minus sign negates the value in unsigned
    arithmetic, and the cast keeps the low 32 bits. Leading zeroes may be any number of digits,
    and the result does not depend on the interpreter's configurable limit on the decimal digits
    `int` converts.
    """
    number = _STOUL_DECIMAL.match(field)
    if number is None or number.end(2) - number.start(2) > _UNSIGNED_LONG_DIGITS:
        return None
    value = int(number.group(2) or b"0")
    if value >= 2**64:
        return None
    return (-value if number.group(1) == b"-" else value) % 2**32


# IEEE-754 binary64 after-rounding tininess threshold: 2^-1022 - 2^-1076 (0x0.fffffffffffffcp-1022).
_TINY_AFTER_ROUNDING_LIMIT = Fraction(1, 1 << 1022) - Fraction(1, 1 << 1076)


def _exact_hex_fraction(token: bytes) -> Fraction:
    s = token.decode("ascii")
    neg = s.startswith("-")
    if s[0] in "+-":
        s = s[1:]
    s = s[2:]  # strip 0x/0X
    exp = 0
    for sep in ("p", "P"):
        if sep in s:
            s, exp_s = s.split(sep, 1)
            exp = int(exp_s)
            break
    if "." in s:
        whole, frac = s.split(".", 1)
    else:
        whole, frac = s, ""
    digits = (whole + frac).lstrip("0")
    if not digits:
        return Fraction(0)
    stripped_tail = len(digits) - len(digits.rstrip("0"))
    if stripped_tail:
        digits = digits[:-stripped_tail]
    num = int(digits, 16)
    bin_exp = exp - 4 * len(frac) + 4 * stripped_tail
    val = Fraction(num << bin_exp, 1) if bin_exp >= 0 else Fraction(num, 1 << (-bin_exp))
    return -val if neg else val


def _exact_dec_fraction(token: bytes) -> Fraction:
    s = token.decode("ascii")
    neg = s.startswith("-")
    if s[0] in "+-":
        s = s[1:]
    exp = 0
    for sep in ("e", "E"):
        if sep in s:
            s, exp_s = s.split(sep, 1)
            exp = int(exp_s)
            break
    if "." in s:
        whole, frac = s.split(".", 1)
    else:
        whole, frac = s, ""
    digits = (whole + frac).lstrip("0")
    if not digits:
        return Fraction(0)
    stripped_tail = len(digits) - len(digits.rstrip("0"))
    if stripped_tail:
        digits = digits[:-stripped_tail]
    num = int(digits, 10)
    dec_exp = exp - len(frac) + stripped_tail
    val = Fraction(num * (10 ** dec_exp), 1) if dec_exp >= 0 else Fraction(num, 10 ** (-dec_exp))
    return -val if neg else val


def _stod_finite_py_fallback(field: bytes) -> Optional[float]:
    """Pure-Python C-locale float parser used only when libc strtod_l is unavailable.

    Applies IEEE-754 after-rounding tininess (|exact| < 2^-1022 - 2^-1076 and inexact)
    to reject subnormal and DBL_MIN-rounding range errors.
    """
    hex_match = _STOD_HEX.match(field)
    if hex_match is not None:
        token = hex_match.group(1)
        mantissa = token.lstrip(b"+-")[2:].split(b"p", 1)[0].split(b"P", 1)[0]
        if _NONZERO_HEX_DIGIT.search(mantissa) is None:
            return -0.0 if token.startswith(b"-") else 0.0
        try:
            value = float.fromhex(token.decode("ascii"))
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(value) or value == 0.0:
            return None
        if abs(value) <= sys.float_info.min:
            exact = _exact_hex_fraction(token)
            if abs(exact) < _TINY_AFTER_ROUNDING_LIMIT and Fraction(value) != exact:
                return None
        return value
    dec_match = _STOD_DECIMAL.match(field)
    if dec_match is None:
        return None
    token = dec_match.group(1)
    mantissa = token.split(b"e", 1)[0].split(b"E", 1)[0]
    if _NONZERO_DEC_DIGIT.search(mantissa) is None:
        return -0.0 if token.startswith(b"-") else 0.0
    try:
        value = float(token)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value) or value == 0.0:
        return None
    if abs(value) <= sys.float_info.min:
        exact = _exact_dec_fraction(token)
        if abs(exact) < _TINY_AFTER_ROUNDING_LIMIT and Fraction(value) != exact:
            return None
    return value


def _stod_finite(field: bytes) -> Optional[float]:
    """Finite C-locale `std::stod` prefix of a field, or None on invalid input, ERANGE, or non-finite result."""
    raw = field.split(b"\x00", 1)[0]
    if _C_STRTOD_L is not None and _C_LOCALE is not None:
        buf = ctypes.create_string_buffer(raw)
        start = ctypes.addressof(buf)
        end = ctypes.c_void_p(0)
        ctypes.set_errno(0)
        value = float(_C_STRTOD_L(start, ctypes.byref(end), _C_LOCALE))
        err = ctypes.get_errno()
        if end.value == start or err == errno.ERANGE or not math.isfinite(value):
            return None
        return value
    return _stod_finite_py_fallback(raw)


def _declared_value(
    lines,
    start: bytes,
    *,
    prefix: bytes = b"",
    line_done: bool = False,
) -> Tuple[Optional[int], bytes, int]:
    """`_stoul_as_uint32` of the field after `start`, a line's key and a space, up to the next space;
    the line's first `_QUOTED_LINE_BYTES` bytes; and the line's length without its line feed. The
    field is kept only as far as `_STOUL_PREFIX` needs it, and the rest of the line is read past."""
    field, quoted, length, in_field = b"", start, len(start), True
    first = True
    while True:
        if first:
            first = False
            chunk = prefix if prefix or line_done else lines.readline(_READ_CHUNK_BYTES)
            from_prefix = bool(prefix or line_done)
        else:
            chunk = lines.readline(_READ_CHUNK_BYTES)
            from_prefix = False
        end = len(chunk) - chunk.endswith(b"\n")
        if in_field and end > 0:
            space = chunk.find(b" ", 0, end)
            piece = chunk[:end if space < 0 else space]
            sign, zeroes, digits, after = _STOUL_PREFIX.match(field + piece).groups()
            field = sign + zeroes[:1] + digits[:_UNSIGNED_LONG_DIGITS + 1] + after
            in_field = space < 0 and not after
        quoted += chunk[:max(0, min(end, _QUOTED_LINE_BYTES - len(quoted)))]
        length += end
        if (from_prefix and line_done) or end < len(chunk) or (not from_prefix and not chunk):
            return _stoul_as_uint32(field), quoted, length


def _declared_double_value(
    lines,
    start: bytes,
    *,
    prefix: bytes = b"",
    line_done: bool = False,
) -> Tuple[Optional[float], bytes, int]:
    """C-locale `std::stod` of the field after `start` (kept whole per `ConfigLines::value`), draining the rest."""
    field = bytearray()
    quoted, length, in_field = start, len(start), True
    first = True
    while True:
        if first:
            first = False
            chunk = prefix if prefix or line_done else lines.readline(_READ_CHUNK_BYTES)
            from_prefix = bool(prefix or line_done)
        else:
            chunk = lines.readline(_READ_CHUNK_BYTES)
            from_prefix = False
        end = len(chunk) - chunk.endswith(b"\n")
        if in_field and end > 0:
            space = chunk.find(b" ", 0, end)
            if space >= 0:
                field.extend(chunk[:space])
                in_field = False
            else:
                field.extend(chunk[:end])
        quoted += chunk[:max(0, min(end, _QUOTED_LINE_BYTES - len(quoted)))]
        length += end
        if (from_prefix and line_done) or end < len(chunk) or (not from_prefix and not chunk):
            return _stod_finite(bytes(field)), quoted, length


def _read_fabric_keys(
    topology: str,
    fabric_file: str,
    keys: Dict[bytes, Tuple[str, str]],
) -> Dict[str, Any]:
    """Read selected `ConfigLines` keys from a fabric file in bounded memory using native semantics."""
    values = dict(_FABRIC_FILE_DEFAULTS[topology])
    max_prefix = max(len(k) for k in keys) + 1
    with open(fabric_file, "rb") as lines:
        while True:
            start = lines.readline(max_prefix)
            if not start:
                return values
            line_done = start.endswith(b"\n")
            if start[0:1] in (b" ", b"#", b"\n"):
                if not line_done:
                    while True:
                        chunk = lines.readline(_READ_CHUNK_BYTES)
                        if not chunk or chunk.endswith(b"\n"):
                            break
                continue
            space_idx = start.find(b" ")
            if space_idx >= 0:
                key = start[:space_idx]
                remainder = start[space_idx + 1:]
                has_space = True
            else:
                key = start[:-1] if line_done else start
                remainder = b""
                has_space = False
            spec = keys.get(key)
            if spec is None:
                if not line_done:
                    while True:
                        chunk = lines.readline(_READ_CHUNK_BYTES)
                        if not chunk or chunk.endswith(b"\n"):
                            break
                continue
            field_name, kind = spec
            if not has_space:
                value, quoted, length = None, key, len(key)
            else:
                parser = _declared_double_value if kind == "double" else _declared_value
                value, quoted, length = parser(lines, key + b" ", prefix=remainder, line_done=line_done)
            if value is None:
                quoted_str = repr(quoted.decode(errors="backslashreplace"))
                if length > _QUOTED_LINE_BYTES:
                    quoted_str += f" (the first {_QUOTED_LINE_BYTES} of {length} bytes)"
                raise ValueError(f"topology={topology} file {fabric_file} has an unreadable line {quoted_str}")
            values[field_name] = value


def _fabric_file_server_size(topology: str, fabric_file: str) -> Optional[int]:
    """The `GpusPerServer` the simulator takes from a fabric file, or None when a `rail3` file states none.

    The simulator's readers take the file's bytes one line at a time, end a line only at a line
    feed, split it at each single space, take a line whose first field is the key, and keep the
    last one, so an indented line is not a declaration there either. Like them, this reader keeps
    only the key and as much of its value as decides the number, and reads past the rest of every line.
    """
    return _read_fabric_keys(topology, fabric_file, {b"GpusPerServer": ("gpus_per_server", "uint32")})["gpus_per_server"]


def _read_fabric_file_settings(topology: str, fabric_file: str) -> Dict[str, Any]:
    """Validate regular-file status and read native hardware settings for rail3/rail_ocs/rail_ocs3."""
    if not stat.S_ISREG(os.stat(fabric_file).st_mode):
        raise ValueError(f"topology={topology} file {fabric_file} is not a regular file")
    return _read_fabric_keys(topology, fabric_file, _FABRIC_HARDWARE_KEYS[topology])


def _check_fabric_file_server_size(
    topology: str,
    fabric_file: str,
    size: Optional[int],
    gpus_per_server: int,
) -> None:
    """Enforce live fabric-file GpusPerServer presence and equality with the job's gpus_per_server."""
    if size is None:
        raise ValueError(f"topology={topology} file {fabric_file} does not state GpusPerServer")
    if size != gpus_per_server:
        raise ValueError(
            f"topology={topology} file {fabric_file} has GpusPerServer {size}, "
            f"but the job has gpus_per_server={gpus_per_server}")


def _require_fabric_file_server_size(topology: str, fabric_file: str, gpus_per_server: int) -> None:
    """A fabric read from a file has its own server size; the job's must be the same.

    The traffic matrix places each node on a server, and on a rail, by the job's
    `gpus_per_server`; the simulator places the same node by the file's `GpusPerServer`.
    The runner reads the file before the simulator does, so it must be a regular file.
    """
    if not stat.S_ISREG(os.stat(fabric_file).st_mode):
        raise ValueError(f"topology={topology} file {fabric_file} is not a regular file")
    size = _fabric_file_server_size(topology, fabric_file)
    _check_fabric_file_server_size(topology, fabric_file, size, gpus_per_server)


def _speed_from_gbps_bps(gbps: float) -> int:
    """Match native sim/config.cpp speedFromGbps(double): (linkspeed_bps)(gbps * 1e9)."""
    return int(float(gbps) * 1_000_000_000.0)


def resolve_stock_fabric_hardware(
    stock_topo: Dict[str, Any],
    stock_net: Dict[str, Any],
    gpus_per_server: int,
) -> Tuple[int, Tuple[float, float, float, float]]:
    """Freeze effective (linkspeed_bps, (hop_us, switch_us, ocs_hop_us, ocs_switch_us)) for a stock snapshot."""
    kind = str(stock_topo["kind"])
    linkspeed_bps = int(stock_net["linkspeed_mbps"]) * 1_000_000
    if kind in ("rail", "fattree", "fattree3"):
        hop = int(stock_topo["latency_ns"]) / 1000.0
        sw = int(stock_topo["switch_latency_ns"]) / 1000.0
        return linkspeed_bps, (hop, sw, hop, sw)
    if kind in ("rail3", "rail_ocs", "rail_ocs3"):
        file_key = {
            "rail3": "rail3_topo_file",
            "rail_ocs": "ocs_topo_file",
            "rail_ocs3": "ocs3_topo_file",
        }[kind]
        topo_file = stock_topo.get(file_key)
        if not topo_file:
            return linkspeed_bps, (1.0, 0.0, 1.0, 0.0)
        try:
            cfg = _read_fabric_file_settings(kind, str(topo_file))
        except OSError as exc:
            raise ValueError(
                f"cannot read stock topology={kind} file {topo_file!r}: {exc}"
            ) from exc
        _check_fabric_file_server_size(kind, str(topo_file), cfg["gpus_per_server"], gpus_per_server)
        if kind in ("rail_ocs", "rail_ocs3") and cfg["link_speed_gbps"] <= 0.0:
            raise ValueError(f"stock topology={kind} file {topo_file} does not state a positive LinkSpeedGbps")
        if cfg["link_speed_gbps"] > 0.0:
            linkspeed_bps = _speed_from_gbps_bps(cfg["link_speed_gbps"])
        if kind == "rail3":
            hop = cfg["link_latency_ns"] / 1000.0 if cfg["link_latency_ns"] > 0 else 1.0
            sw = cfg["switch_latency_ns"] / 1000.0 if cfg["switch_latency_ns"] > 0 else 0.0
            return linkspeed_bps, (hop, sw, hop, sw)
        link_ns = int(cfg["link_latency_ns"])
        sw_ns = int(cfg["switch_latency_ns"])
        ocs_link_ns = int(cfg["ocs_link_latency_ns"])
        ocs_sw_ns = int(cfg["ocs_switch_latency_ns"])
        return linkspeed_bps, (
            link_ns / 1000.0,
            sw_ns / 1000.0,
            (ocs_link_ns if ocs_link_ns > 0 else link_ns) / 1000.0,
            (ocs_sw_ns if ocs_sw_ns > 0 else sw_ns) / 1000.0,
        )
    return linkspeed_bps, (1.0, 0.0, 1.0, 0.0)
