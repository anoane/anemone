#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A FITQ weight file (FORMAT.md of FITQ 1.0, github.com/Morrowmake/fitq @ ab9047bd), written from the specification:
the container (section 3), the header and its integrity keys (section 4), the parts of the kinds this tool family
writes and reads (packed, signs; section 5) and the reader's refusals (section 11.1) for them. No FITQ source is used.

    fitq_file.py check <file.fitq> [--payload]   the container, header, records and, with --payload, every sha256

Writer: FitqWriter lays out every part from the records alone (the file size is a function of the header), writes
the header with zeroed hashes, takes the parts at their offsets in any order (pwrite, any process), and finish()
writes the real tensor_sha256, weights_sha256 and signature: hex digits of a fixed width, so the header keeps its
length. Reader: read_header checks the container, the canonical-header rules a 1.0 reader checks and the integrity
keys; check_records the records of the kinds it knows; rotated_weights a packed record's values (FORMAT.md 6.2, 6.7).
CPU only, the standard library alone.
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys

MAGIC = b"FITQ"
CONTAINER_VERSION = 1
PREFIX = struct.Struct("<4sIQ")  # magic, container version, header length H
PART_ALIGNMENT = 64
HEADER_PAD = b" "
HASH_HEX_DIGITS = 64
ZERO_HASH = "0" * HASH_HEX_DIGITS
SIGNATURE_KEY = b'"signature":"'
SNAPSHOT = "1.0"
TOP_KEYS = ("format", "meta", "tensors", "version")
COMMON_KEYS = ("kind", "layer", "parts", "role", "shape")
NAMES_KEYS = ("embedding", "experts", "head", "layers")
HASH_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
READ_CHUNK_BYTES = 64 * 1024 * 1024
SIGN_WORD_BITS = 32
SIGN_WORD_BYTES = 4
# a side or sign count past 2^40 refused: this tool family's bound (FORMAT.md sets none), sizes in exact integers
MOST_DIMENSION = 1 << 40
ROW_SCALE_BYTES = 2
STREAM_WORD_BYTES = 4
TILE_SIDE = 16
TILE_STEPS = 64
WORD_BITS = 32
FP16_EXPONENT_MASK = 0x7C00
FP16_MAGNITUDE_MASK = 0x7FFF
# FORMAT.md 6.1: the monolithic code types this tool family writes (t2, t2p5, t3: SyAv, L 32, centre 32347 / 256)
CODE_TYPES = {"t2": {"kS": 8, "L": 32, "V": 4, "centre": 32347 / 256},
              "t2p5": {"kS": 10, "L": 32, "V": 4, "centre": 32347 / 256},
              "t3": {"kS": 12, "L": 32, "V": 4, "centre": 32347 / 256}}
# FORMAT.md 6.2: SyAv's phase constants, mask and spread; a step's L = 32-bit state, its value word's 4 bytes
SYAV_CONSTANTS = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
SYAV_MASK = 0x87878787
SYAV_SPREAD = 0x11
STATE_BITS = 32
STEP_VALUES = 4
WORD_MASK = 0xFFFFFFFF
FP32 = struct.Struct("<f")
# their default units (FORMAT.md 6.7, information; a record's own unit is what counts)
DEFAULT_UNITS = {"t2": 0.01878814958035946, "t2p5": 0.020539404824376106, "t3": 0.02089974470436573}
PACKED_KEYS = COMMON_KEYS + ("L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "unit")
SIGNS_KEYS = COMMON_KEYS + ("block", "n")


class FitqError(Exception):
    """A refusal: the field and the reason (FORMAT.md 11.1)."""


def canonical(value):
    """FORMAT.md 3.2's canonical form: Python's own spelling with sorted keys and no spaces."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def stream_words(code):
    """W, the u32 words of a 256-value tile of a monolithic code type (64 steps of kS bits)."""
    return TILE_STEPS * CODE_TYPES[code]["kS"] // WORD_BITS


def tile_values(code, words):
    """FORMAT.md 6.1-6.2: a monolithic tile's 256 values q in tile order (bytes), from its W stream words. Stream bit
    x is bit 31 - x % 32 of word x // 32; step t's state is the 32 bits before bit (t + 1) kS, cyclic."""
    step_bits = CODE_TYPES[code]["kS"]
    stream_bits = TILE_STEPS * step_bits
    stream = int.from_bytes(b"".join(word.to_bytes(STREAM_WORD_BYTES, "big") for word in words), "big")
    values = bytearray()
    for step in range(TILE_STEPS):
        start = ((step + 1) * step_bits - STATE_BITS) % stream_bits
        rotated = stream << start | stream >> (stream_bits - start)
        state = rotated >> (stream_bits - STATE_BITS) & WORD_MASK
        product = state * SYAV_CONSTANTS[step % STEP_VALUES] & WORD_MASK
        values += (((product & SYAV_MASK) * SYAV_SPREAD + product) & WORD_MASK).to_bytes(STEP_VALUES, "little")
    return bytes(values)


def fp32(value):
    """value rounded to FP32 (a Python float)"""
    return FP32.unpack(FP32.pack(value))[0]


def rotated_weights(record, streams, row_scales):
    """FORMAT.md 5.1 and 6.7: a packed record's rotated-basis weights [N * K] row-major (FP32 values as Python
    floats), from its streams and s_row parts' bytes: ((q - centre) unit) s_row, FP32 left to right."""
    rows, columns = record["shape"]
    code, unit = record["code"], record["unit"]
    centre, words = CODE_TYPES[code]["centre"], stream_words(code)
    scales = [scale for (scale,) in struct.iter_unpack("<e", row_scales)]
    stream = [word for (word,) in struct.iter_unpack("<I", streams)]
    tile_columns = columns // TILE_SIDE
    weights = [0.0] * (rows * columns)
    for tile in range(rows // TILE_SIDE * tile_columns):
        top, left = tile // tile_columns * TILE_SIDE, tile % tile_columns * TILE_SIDE
        for index, value in enumerate(tile_values(code, stream[tile * words:(tile + 1) * words])):
            row = top + index // TILE_SIDE
            weights[row * columns + left + index % TILE_SIDE] = fp32(fp32(fp32(value - centre) * unit) * scales[row])
    return weights


def sign_bytes(count):
    """the bytes of count sign bits: whole u32 words (FORMAT.md 5.5)"""
    return SIGN_WORD_BYTES * -(-count // SIGN_WORD_BITS)


def part_sizes(record):
    """The parts and their sizes a record of a kind this tool writes takes (FORMAT.md 5.1, 5.5)."""
    if any(size > MOST_DIMENSION for size in record["shape"]):
        raise FitqError(f"shape {record['shape']}: a side past 2^40")
    if record["kind"] == "signs":
        return {"bits": sign_bytes(record["n"])}
    if record["kind"] == "packed":
        rows, columns = record["shape"]
        sizes = {"streams": (rows // TILE_SIDE) * (columns // TILE_SIDE) * stream_words(record["code"]) *
                 STREAM_WORD_BYTES, "s_row": ROW_SCALE_BYTES * rows}
        if record["rot_out"] > 1:
            sizes["out_signs"] = sign_bytes(rows)
        return sizes
    raise FitqError(f"kind {record['kind']!r}: not one this tool writes")


def lay_out(records):
    """Every part's [offset, nbytes] in FORMAT.md 3.3's order (tensor names, then part names, code-point order; each
    part at the next multiple of 64); returns the records with their parts and the payload's length."""
    offset, laid = 0, {}
    for name in sorted(records):
        record, parts = dict(records[name]), {}
        for part, size in sorted(part_sizes(record).items()):
            offset = -(-offset // PART_ALIGNMENT) * PART_ALIGNMENT
            parts[part] = [offset, size]
            offset += size
        record["parts"] = parts
        laid[name] = record
    return laid, offset


def header_text(meta, tensors):
    return canonical({"format": "FITQ", "meta": meta, "tensors": tensors, "version": CONTAINER_VERSION})


def padded_length(text_length):
    """H: the smallest length at least the text's with 16 + H a multiple of 64 (FORMAT.md 3.1)."""
    return -(-(PREFIX.size + text_length) // PART_ALIGNMENT) * PART_ALIGNMENT - PREFIX.size


def weights_hash(tensor_sha256, tensors):
    """FORMAT.md 4.2.1's weights_sha256: over {"tensor_sha256":T,"tensors":R} as stored."""
    return hashlib.sha256(canonical({"tensor_sha256": tensor_sha256, "tensors": tensors}).encode("ascii")).hexdigest()


def signature_of(text):
    """FORMAT.md 4.2.1's signature: the header text with its signature's 64 hex digits as ASCII zeros."""
    at = text.index(SIGNATURE_KEY) + len(SIGNATURE_KEY)
    return hashlib.sha256(text[:at] + ZERO_HASH.encode("ascii") + text[at + HASH_HEX_DIGITS:]).hexdigest()


class FitqWriter:
    """A FITQ file laid out from its records (name -> record without parts) and meta (without the integrity keys)."""

    def __init__(self, path, records, meta):
        self.path = path
        self.tensors, payload = lay_out(records)
        self.meta = dict(meta, snapshot=SNAPSHOT, signature=ZERO_HASH, weights_sha256=ZERO_HASH,
                         tensor_sha256={name: ZERO_HASH for name in self.tensors})
        text = header_text(self.meta, self.tensors).encode("ascii")
        self.header_length = padded_length(len(text))
        self.payload_offset = PREFIX.size + self.header_length
        self.file_bytes = self.payload_offset + payload

    def create(self):
        """The file at its final size, zero everywhere (the gap bytes), with the zero-hash header."""
        with open(self.path, "wb") as handle:
            handle.truncate(self.file_bytes)
        self.write_header()

    def write_header(self):
        text = header_text(self.meta, self.tensors).encode("ascii")
        if len(text) > self.header_length:
            raise FitqError("header: longer than its laid-out length")
        with open(self.path, "r+b") as handle:
            handle.write(PREFIX.pack(MAGIC, CONTAINER_VERSION, self.header_length) + text +
                         HEADER_PAD * (self.header_length - len(text)))

    def write_parts(self, handle, name, parts):
        """One record's parts (part name -> bytes) at their offsets; returns the record's tensor_sha256 (its parts
        in part-name order, no gap bytes). handle: the file opened for writing by the caller (os.open)."""
        laid, digest = self.tensors[name]["parts"], hashlib.sha256()
        if sorted(parts) != sorted(laid):
            raise FitqError(f"{name}: parts {sorted(parts)}, laid out {sorted(laid)}")
        for part in sorted(parts):
            data = bytes(parts[part])
            offset, size = laid[part]
            if len(data) != size:
                raise FitqError(f"{name}.{part}: {len(data)} bytes, laid out {size}")
            if os.pwrite(handle, data, self.payload_offset + offset) != size:
                raise FitqError(f"{name}.{part}: short write")
            digest.update(data)
        return digest.hexdigest()

    def finish(self, tensor_sha256):
        """The integrity keys from every record's tensor_sha256 (name -> hex), the header rewritten in place."""
        if sorted(tensor_sha256) != sorted(self.tensors):
            raise FitqError("tensor_sha256: not exactly the records' names")
        self.meta["tensor_sha256"] = dict(tensor_sha256)
        self.meta["weights_sha256"] = weights_hash(self.meta["tensor_sha256"], self.tensors)
        self.meta["signature"] = ZERO_HASH
        self.meta["signature"] = signature_of(header_text(self.meta, self.tensors).encode("ascii"))
        self.write_header()


# ---- reading ---------------------------------------------------------------------------------------------------------
def unique_object(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise FitqError(f"header: duplicate key {key!r}")
        seen[key] = value
    return seen


def read_header(path):
    """The header of a FITQ file after the container and integrity checks of FORMAT.md 3 and 11.1 (all but the
    payload hashes): (header, payload offset, header text)."""
    file_bytes = os.path.getsize(path)
    with open(path, "rb") as handle:
        prefix = handle.read(PREFIX.size)
        if len(prefix) != PREFIX.size:
            raise FitqError("container: shorter than its prefix")
        magic, version, length = PREFIX.unpack(prefix)
        if magic != MAGIC:
            raise FitqError(f"container: magic {magic!r}")
        if version != CONTAINER_VERSION:
            raise FitqError(f"container: version {version}")
        if (PREFIX.size + length) % PART_ALIGNMENT or PREFIX.size + length > file_bytes:
            raise FitqError(f"container: header length {length}")
        raw = handle.read(length)
    text = raw.rstrip(HEADER_PAD)
    if padded_length(len(text)) != length:
        raise FitqError("header: padding not minimal")
    try:
        header = json.loads(text.decode("ascii"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, ValueError) as error:
        raise FitqError(f"header: not ASCII JSON ({error})") from None
    if not isinstance(header, dict) or sorted(header) != sorted(TOP_KEYS):
        raise FitqError(f"header: top-level keys {sorted(header) if isinstance(header, dict) else header!r}")
    if header["format"] != "FITQ" or header["version"] != CONTAINER_VERSION or type(header["version"]) is not int:
        raise FitqError("header: format or version")
    tensors, meta = header["tensors"], header["meta"]
    if not isinstance(tensors, dict) or not tensors or not isinstance(meta, dict):
        raise FitqError("header: tensors empty or not an object, or meta not an object")
    for key in ("tensor_sha256", "weights_sha256", "signature"):
        if key not in meta:
            raise FitqError(f"meta.{key}: missing")
    if "sizes" in meta or "stats" in meta:
        raise FitqError("meta: sizes or stats in a 1.0 header")
    hashes = meta["tensor_sha256"]
    if not isinstance(hashes, dict) or sorted(hashes) != sorted(tensors):
        raise FitqError("meta.tensor_sha256: not exactly the records' names")
    for value in list(hashes.values()) + [meta["weights_sha256"], meta["signature"]]:
        if not isinstance(value, str) or not HASH_PATTERN.match(value):
            raise FitqError(f"meta: hash {value!r} is not 64 lowercase hex digits")
    if text.count(SIGNATURE_KEY) != 1:
        raise FitqError('header: "signature":" not exactly once')
    names = meta.get("names")
    if not isinstance(names, dict) or sorted(names) != sorted(NAMES_KEYS) or \
            not all(isinstance(value, str) and value for value in names.values()):
        raise FitqError("meta.names: missing or malformed")
    if signature_of(text) != meta["signature"]:
        raise FitqError("meta.signature: does not match")
    stored = {"tensor_sha256": hashes, "tensors": tensors}
    if hashlib.sha256(canonical(stored).encode("ascii")).hexdigest() != meta["weights_sha256"]:
        raise FitqError("meta.weights_sha256: does not match")
    check_layout(tensors, file_bytes - PREFIX.size - length)
    return header, PREFIX.size + length, text


def is_integer(value):
    return type(value) is int


def check_layout(tensors, payload_bytes):
    """FORMAT.md 3.3: parts in order, 64-aligned, no overlap, the file ending at the last part."""
    end = 0
    for name in sorted(tensors):
        record = tensors[name]
        if not isinstance(record, dict):
            raise FitqError(f"{name}: not an object")
        for key, kind in (("kind", str), ("role", str), ("shape", list), ("parts", dict)):
            if not isinstance(record.get(key), kind):
                raise FitqError(f"{name}.{key}: missing or of the wrong type")
        if not is_integer(record.get("layer")):
            raise FitqError(f"{name}.layer: missing or not an integer")
        for part in sorted(record["parts"]):
            place = record["parts"][part]
            if not (isinstance(place, list) and len(place) == 2 and all(map(is_integer, place))):
                raise FitqError(f"{name}.{part}: not [offset, nbytes]")
            offset, size = place
            if size <= 0 or offset != -(-end // PART_ALIGNMENT) * PART_ALIGNMENT:
                raise FitqError(f"{name}.{part}: not at the first multiple of 64 after the part before it")
            end = offset + size
    if end != payload_bytes:
        raise FitqError(f"payload: the last part ends at {end}, the payload holds {payload_bytes} bytes")


def check_records(tensors):
    """The record rules of FORMAT.md 11.1 for packed (monolithic code types) and signs records; other kinds are
    unknown records: returned by name (the caller says it skipped them, or refuses when it needs them)."""
    unknown = []
    for name in sorted(tensors):
        record = tensors[name]
        kind = record["kind"]
        # a code or dtype that is no string is malformed, not unknown (upstream reader2 @ 1f1a5f4)
        for key, of_kind in (("code", "packed"), ("dtype", "exact")):
            if kind == of_kind and key in record and type(record[key]) is not str:
                raise FitqError(f"{name}.{key}: not a string")
        if kind == "signs":
            keys = SIGNS_KEYS
        elif kind == "packed" and isinstance(record.get("code"), str) and record["code"] in CODE_TYPES:
            keys = PACKED_KEYS
        else:
            unknown.append((name, f"kind {kind!r}" + (f", code {record.get('code')!r}" if kind == "packed" else "")))
            continue
        if sorted(record) != sorted(keys):
            raise FitqError(f"{name}: keys {sorted(record)}")
        shape = record["shape"]
        if not all(is_integer(size) and 0 <= size <= MOST_DIMENSION for size in shape):
            raise FitqError(f"{name}.shape: not integers of at most 2^40")
        if kind == "signs":
            n, block = record["n"], record["block"]
            if not (is_integer(n) and is_integer(block)) or shape != [n] or n < 1 or block < 1 or \
                    block & (block - 1) or n % block:
                raise FitqError(f"{name}: n, block or shape")
        else:
            code = CODE_TYPES[record["code"]]
            for key in ("L", "kS", "V"):
                if not is_integer(record[key]) or record[key] != code[key]:
                    raise FitqError(f"{name}.{key}: not the code type's")
            if type(record["centre"]) is not float or record["centre"] != code["centre"]:
                raise FitqError(f"{name}.centre: not the code type's")
            unit = record["unit"]
            if type(unit) is not float or not math.isfinite(unit) or unit <= 0 or \
                    struct.unpack("<f", struct.pack("<f", unit))[0] != unit:
                raise FitqError(f"{name}.unit: not a finite positive fp32 value")
            if not isinstance(record["effort"], str):
                raise FitqError(f"{name}.effort: not a string")
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or shape[0] % TILE_SIDE or shape[1] % TILE_SIDE:
                raise FitqError(f"{name}.shape: not whole tiles")
            rows, columns = shape
            for key, size in (("rot_in", columns), ("rot_out", rows)):
                block = record[key]
                if not is_integer(block) or block < 1 or block & (block - 1) or size % block:
                    raise FitqError(f"{name}.{key}: not a power of two dividing its side")
            sign_in = record["sign_in"]
            if (sign_in is None) != (record["rot_in"] == 1) or (sign_in is not None and not isinstance(sign_in, str)):
                raise FitqError(f"{name}.sign_in: null if and only if rot_in is 1")
            if sign_in is not None:
                signs = tensors.get(sign_in)
                if not isinstance(signs, dict) or signs.get("kind") != "signs" or signs.get("n") != columns or \
                        signs.get("block") != record["rot_in"]:
                    raise FitqError(f"{name}.sign_in: {sign_in!r} names no fitting signs record")
        expected = part_sizes(record)
        got = {part: place[1] for part, place in record["parts"].items()}
        if got != expected:
            raise FitqError(f"{name}.parts: {got}, the kind gives {expected}")
    return unknown


def check_payload(path, header, payload_offset):
    """Every record's tensor_sha256 over its parts, the gap bytes zero, unused sign bits zero and row scales finite
    and non-zero (FORMAT.md 11.1)."""
    tensors, hashes = header["tensors"], header["meta"]["tensor_sha256"]
    with open(path, "rb", buffering=0) as handle:
        end = 0
        for name in sorted(tensors):
            digest = hashlib.sha256()
            for part in sorted(tensors[name]["parts"]):
                offset, size = tensors[name]["parts"][part]
                if offset > end:
                    handle.seek(payload_offset + end)
                    if handle.read(offset - end).strip(b"\0"):
                        raise FitqError(f"{name}.{part}: non-zero gap bytes before it")
                handle.seek(payload_offset + offset)
                data = handle.read(size)
                digest.update(data)
                end = offset + size
                record = tensors[name]
                if part in ("bits", "out_signs"):
                    count = record["n"] if part == "bits" else record["shape"][0]
                    if count % SIGN_WORD_BITS and int.from_bytes(data[-SIGN_WORD_BYTES:], "little") >> (
                            count % SIGN_WORD_BITS):
                        raise FitqError(f"{name}.{part}: non-zero unused sign bits")
                if part == "s_row":
                    for (half,) in struct.iter_unpack("<H", data):
                        if half & FP16_EXPONENT_MASK == FP16_EXPONENT_MASK or not half & FP16_MAGNITUDE_MASK:
                            raise FitqError(f"{name}.s_row: a row scale is zero or not finite")
            if digest.hexdigest() != hashes[name]:
                raise FitqError(f"{name}: tensor_sha256 does not match")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("file")
    check.add_argument("--payload", action="store_true")
    arguments = parser.parse_args()
    try:
        header, payload_offset, _ = read_header(arguments.file)
        unknown = check_records(header["tensors"])
        if arguments.payload:
            check_payload(arguments.file, header, payload_offset)
    except FitqError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    for name, reason in unknown:
        print(f"skipped unknown record {name}: {reason}")
    print(f"{arguments.file}: {len(header['tensors'])} records, {os.path.getsize(arguments.file)} bytes, "
          f"weights_sha256 {header['meta']['weights_sha256']}" + (", payload checked" if arguments.payload else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
