#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode DeepSeek-V4.1-Flash's routed experts of some layers with block LDLQ (the error feedback of FITQ's spec
converter, QTIP's BlockLDLQ) into a FITQ file, the input Hessians from the engine's own capture of each layer's routed
rows (DIAG_MOE_ROWS): the records, signs, row scales and codes of fitq_encode.py (its --plan too: some (layer, kind)
records only), only the search's targets moved.

    fitq_ldlq.py --pack <native .anemone> --out <file.fitq> (--rows <layer>:<dump> | --rows-dir <folder>) [...]
                 [--layers 0-39] [--narrow 18-22] [--middle L] [--plan PLAN] [--keep 16] [--devices 0,1,2,3,4]
                 [--group 2:128]
                 [--damp 0.01] [--shrink C] [--floor-gate-up N] [--floor-down N] [--prior-rows 256] [--most-rows N]
                 [--refit] [--norefit-out <file.fitq>] [--library <libfitq_trellis_cuda.so>] [--identity]
                 [--card-hessians | --integer-hessians | --fused-factor]
                 [--lookahead] [--tail KEEP:STEPS] [--search-kernel auto|tile|beam] [--beam-kernel fast|committed]
                 [--out-sign-seed N] [--rot-in-blocks M] [--deadline T] [--serial-refit] [--same-bits-as COMMIT]
                 [--rows-each-kind] [--finished-rows MANIFEST]

A rows dump holds, per prefill row of its layer (any order), the FFN input (bfloat16 [5120]) and its 6 routes
(uint32 expert, float32 weight). Per expert e of the layer, in each record's rotated input basis (the record's input
signs, H128): gate/up's H = sum over e's routed rows of w^2 x x^T (x the input row), blended with the layer's
(n / (n + prior rows) the expert's own, mean-normalised); down's H the same of the intermediate a = SwiGLU(w1 x,
w3 x) (the native weights, the engine's clamp); each plus a ridge times its mean diagonal, max(damp, a / (1 - a)),
a = min(C K / (K + n), A_MOST) (--shrink C: count-aware shrinkage, (1 - a) H + a mean(diag H) I up to a scale, which
the search and the refit ignore; K the input columns, n the expert's Kish effective rows (sum w^2)^2 / sum w^4,
gate/up's plus the prior rows). An expert under its kind's floor of effective rows (--floor-gate-up, --floor-down)
takes M = I and no refit (the plain search). H = M D M^T (M unit upper triangular in 16-column blocks, from the
Cholesky factor of the reversed H); the card searches each block of 16 input columns in turn, its targets the values
minus the earlier blocks' errors times M (fitq_cuda_ldlq), several experts together (--group card:experts a call; 64
otherwise: one thread searches a tile, so a call's experts x N/16 tiles must fill the card). --identity: M = I (no
feedback; the plain encode's bits, a test). --card-hessians: the Hessians' sums (and down's SwiGLU products) on the
card's tensor cores (fitq_cuda_input_gram, fitq_cuda_down_gram: bfloat16 products, float sums, the inexact operands
split in two halves), rotated and normalised on the host: float-accurate, not the host path's bits.
--integer-hessians: the same sums as exact integer sums on the cards' integer tensor cores
(fitq_cuda_input_gram_integer, fitq_cuda_down_gram_integer: each value cut into int8 slices against a power of two,
their products summed in int32, joined and added in double in a fixed order), the same bits on every card, mirrored
and rotated on the host in float64: more accurate than the host path's float32 sums, not their bits.
--fused-factor: the Hessian and its factor on the card in one call an expert and kind (ozaki_gram.cu, built into
--library: ozaki_cuda_rotated_input_factor, ozaki_cuda_rotated_down_factor), H never on the host: the exact Gram of
the gathered rows (Ozaki moduli, OZAKI_OPERAND_BITS), rotated, blended with the layer's mean (ozaki_cuda_prior) in
double, the ridge, the reversed Cholesky (trailing products of OZAKI_FACTOR_BITS); M and U's diagonal blocks come
back. No rows: the layer's mean (gate/up) or I (down) factored on the card (ozaki_cuda_factor). The same bits on
every card, not factor_of's (a recipe of its own); rot_in 128 only. An expert whose two kinds are both in its call
takes one gather and one upload of its rows, kept on the card (ozaki_cuda_rows), and down's w13 decoded there from
the pack's w1 and w3 bytes (ozaki_cuda_w13), both factors from the kept copies (ozaki_cuda_resident_input_factor,
ozaki_cuda_resident_down_factor; down's held to its kind): the fused calls' bits. --rows-each-kind: each kind's fused
call gathers and uploads the rows itself and down's w13 comes from the host's decode (the fallback).

--rows-dir: each layer's dumps are the folder's L<layer> and L<layer>.r* (a capture's rounds); the files are memory
maps, an expert's rows gathered when its Hessian is formed (--most-rows: at most N of them, evenly spaced), the
layer's mean from at most MEAN_ROWS rows, a layer's route index and mean computed once (the first worker to reach the
layer, the others map them from <out>.layers). The workers (two a card in --devices, say) take the layers' experts
in order, a call's experts from one layer. A rerun resumes record by record: a call skips the kinds its experts
already have in the .done log. --deadline T (unix seconds): a worker starts no call, nor a call's next kind, that its
card's measured time a matrix (that kind's calls so far, the card's workers together) projects past T; a call that
would end past it shrinks to the experts that fit (each expert's words are its own, whatever its call's size); with
none, the worker stops, its time left printed, and the rest stays for a resume (a lease's drain: an idle tail costs
less than a cut call).
--refit: after the search, each output row's scale is refitted in closed form, s' = s (q^T H v) / (q^T H q) (q the
row's decoded values, v its values, H the damped Hessian), the H-weighted error of the codes the search found at its
least over the row's scale; the record's line in the .done log gives the proxy error before and after (and n, the
ridge). --norefit-out: a second FITQ file of the same search with the searched row scales (the refit's comparison
from one run). A kind's refit and writes run in a thread beside the worker's next kind (its host phase and search; a
call's down beside the next call's gate/up; settled before a layer's statistics are formed), one such thread at a
time: the same records, written later (numpy's products and the card calls leave the interpreter's lock);
--serial-refit: each kind's refit and writes before the next kind begins. CPU numpy and the cards; not part of the
engine.

The search's kernel, --search-kernel: auto (the default) runs a setting of keep at most TILE_KEEP_MOST without the
tail on fitq_trellis.cu's one-thread-a-tile search (the faster there) and every other setting on fitq_beam.cu's
cooperative beam (fitq_cuda_beam: fitq_beam_reference.c's words; keep 8 to 512, a tail at least keep wide; the faster
with the tail and the only one past keep 64), built into the library beside fitq_trellis.cu; tile or beam forces one.
The two kernels' words differ, so the recipe names the beam: one kernel a file. --beam-kernel: the beam's own kernel
(fitq_beam_kernel): fast (the default) or committed (32da22cd's); the same words by test, and the recipe names it too.

One recipe a file: its meta records everything its words depend on (the native pack's header digest and size, as
fitq_encode.py's, the search, the Hessians' source, the capture's files by name and size, the library's sha256, numpy's
version and the host BLAS's threads, BLAS_THREADS: float64 factorisations block by their thread count, so
OPENBLAS_NUM_THREADS must name it), and a rerun resumes a file only when its meta is the file's (the converter's commit
included): a rebuild from scratch writes every word again.
--same-bits-as COMMIT: a converter (and library) of another commit resumes a file COMMIT wrote, its header keeping
COMMIT's converter and library (a change that leaves every bit as it was, shown by a sha256 test of its records
against COMMIT's). A header written before the native pack's record (its model without pack_header_digest and
pack_bytes) keeps its model too when it names the same pack file: that pack is not checked (the line says so).
--finished-rows MANIFEST (resume only; more: joined): dumps deleted after their layers finished, one '<bytes> <path>'
line each and a closing 'files N rows R bytes B' line, the capture's: the recipe's rows keep them at their bytes, so
every other dump must still be as the file's recipe pinned it; each listed path must be gone, in a --rows-dir folder,
and its layer finished in the file (every planned record in its .done log, each re-read from the file at its sha256),
else the run refuses before any call.

Exploration options (off by default: the bits above): --lookahead: the search's closure lookahead (fitq_trellis.c's;
fitq_cuda_lookahead). --tail KEEP:STEPS: with the lookahead, pass 2's beam widened to KEEP windows over the STEPS
positions before it (fitq_cuda_tail; KEEP at most 256, STEPS at most 4). --out-sign-seed N: the output signs drawn
with seed N (sha256(N:<record>.out)); the input signs keep the file's seed. --rot-in-blocks M: rot_in = 128 M (at
most the largest power of two dividing a kind's K: gate/up 1,024, down 256): H_128M = H_M (x) H128 (FORMAT.md 7.1,
Sylvester), so the card's H128 rows are mixed across groups of M blocks by H_M on the host, and so are the Hessians;
the engine reads rot_in 128 only.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import pathlib
import re
import shutil
import sys
import threading
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "convert"))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))
import fitq_encode  # noqa: E402
import fitq_file  # noqa: E402
import fitq_verify  # noqa: E402
import kernel_layouts  # noqa: E402
import make_pack  # noqa: E402

HIDDEN, INTERMEDIATE, EXPERTS = fitq_encode.HIDDEN, fitq_encode.INTERMEDIATE, fitq_encode.EXPERTS
ROUTES = fitq_encode.ROUTES_PER_TOKEN
ROTATION = fitq_encode.ROTATION
BLOCK = 16  # LDLQ's block: a tile's columns
SWIGLU_LIMIT = 10.0  # the engine's SwiGLU clamp (ds41f_program_experts.c SWIGLU_LIMIT)
DEFAULT_GROUP = 64
ROW_TYPE = numpy.dtype([("hidden", "<u2", HIDDEN), ("picks", [("expert", "<u4"), ("weight", "<f4")], ROUTES)])
MEAN_ROWS = 16384  # a layer's mean Hessian's rows at most (evenly spaced)
SCALE_LIMITS = (0.5, 2.0)  # a refitted row scale's ratio to the searched one, clamped
A_MOST = 0.999  # the count-aware shrinkage's weight on the mean diagonal at most (a finite ridge)
LAYER_STATS = ("weights", "order", "bounds", "layer_mean")  # a layer's, computed once (LayerRows' cache)
LAYER_CACHE_SUFFIX = ".layers"  # beside --out: the layers' cached statistics, removed once the files are finished
BLAS_THREADS = 8  # the host BLAS's threads, pinned (a recipe's): float64 dpotrf and GEMM blocking can depend on them
OZAKI_OPERAND_BITS = 40  # --fused-factor: the Gram's operand bits (the rotated Gram takes the moduli of b + 7)
OZAKI_FACTOR_BITS = 53  # --fused-factor: the factor's trailing products' bits
OZAKI_NOT_POSITIVE_DEFINITE = -2  # --fused-factor: a pivot at or below 0
TOTAL_LEAST = 1e-30  # sum w^2 at least (the Hessian's normalisation)
TILE_KEEP_MOST = 16  # --search-kernel auto: the one-thread-a-tile search's keeps without the tail; the beam otherwise
BEAM_SEARCH = "; by the cooperative beam (fitq_beam.cu: fitq_beam_reference.c's words)"  # the recipe's search text
KEPT_ROWS_ENTRIES = ("ozaki_cuda_rows", "ozaki_cuda_w13", "ozaki_cuda_resident_input_factor",
                     "ozaki_cuda_resident_down_factor")  # --fused-factor's kept rows (ozaki_gram.h)
BEAM_KERNELS = {"fast": 0, "committed": 1}  # fitq_beam_kernel's kinds (fitq_beam.h FITQ_BEAM_FAST, FITQ_BEAM_COMMITTED)


def bfloat16_rows(raw):
    return (numpy.asarray(raw).astype(numpy.uint32) << 16).view(numpy.float32)


HADAMARD = fitq_verify.hadamard_blocks(numpy.eye(ROTATION), ROTATION).astype(numpy.float32)  # row i: H128(e_i)
MOST_ROTATION = 4096  # FORMAT.md 7.2: the largest rot_in an engine must read


def largest_block(size):
    """the largest power of two dividing size, at most MOST_ROTATION"""
    return min(size & -size, MOST_ROTATION)


def mixed(values, blocks):
    """values [..][K] already in H128 blocks, mixed across each group of `blocks` 128-blocks by H_blocks (butterflies,
    fitq_verify.hadamard_blocks's): the rows' H(128 blocks), H_128M = H_M (x) H128 in Sylvester order; float32"""
    grouped, span = values.reshape(-1, blocks, ROTATION), 1
    while span < blocks:
        grouped = grouped.reshape(-1, blocks // (2 * span), 2, span, ROTATION)
        grouped = numpy.stack((grouped[:, :, 0] + grouped[:, :, 1], grouped[:, :, 0] - grouped[:, :, 1]), 2)
        span *= 2
    return (grouped.reshape(values.shape) / numpy.float32(math.sqrt(blocks))).astype(numpy.float32)


def rotated(values, signs):
    """H128(values x signs) along the last axis (FORMAT.md 7.1), float32: one GEMM of the rows' 128-blocks by the
    rotation's matrix (a Hessian's statistic: float32's rounding is far below the corpus's sampling noise)"""
    signed = numpy.ascontiguousarray(values, dtype=numpy.float32) * signs.astype(numpy.float32)[None, :]
    return (signed.reshape(-1, ROTATION) @ HADAMARD).reshape(values.shape)


def rotated_both(hessian, signs):
    """H in a record's rotated input basis from H in the original one: P^T S H S P (P the H128 blocks, S the signs),
    rotated on its columns, then on its rows"""
    return rotated(rotated(hessian, signs).T, signs).T


HADAMARD64 = fitq_verify.hadamard_blocks(numpy.eye(ROTATION), ROTATION).astype(numpy.float64)


def card_rotated(sums, signs):
    """a card's sums in a record's rotated basis: the tensor cores' float32 ones as rotated_both; the integer sums'
    double upper blocks mirrored and rotated in float64"""
    if sums.dtype == numpy.float32:
        return rotated_both(sums, signs)
    full = numpy.triu(sums) + numpy.triu(sums, 1).T
    for _ in range(2):  # columns, then rows
        full = ((full * signs.astype(numpy.float64)[None, :]).reshape(-1, ROTATION) @ HADAMARD64).reshape(
            full.shape).T
    return full


def rows_named(arguments):
    """--rows and --rows-dir: {layer: its dumps' paths}"""
    rows = {}
    for layer, _, path in (text.partition(":") for text in arguments.rows):
        rows.setdefault(int(layer), []).append(path)
    for folder in map(pathlib.Path, arguments.rows_dir):
        for layer in range(fitq_encode.LAYERS):
            found = sorted(folder.glob(f"L{layer}")) + sorted(folder.glob(f"L{layer}.r*"))
            if found:
                rows.setdefault(layer, []).extend(map(str, found))
    return rows


def rows_identity(rows, most_rows, finished=None):
    """the capture a recipe reads: its dump files by layer, name and size, hashed (the rows are those bytes);
    finished: {layer: [(path, bytes)]}, dumps deleted after their layers finished (--finished-rows), at their bytes"""
    sized = [(layer, path, os.path.getsize(path)) for layer, paths in rows.items() for path in paths] + [
        (layer, path, size) for layer, listed in (finished or {}).items() for path, size in listed]
    lines = sorted(f"{layer} {pathlib.Path(path).name} {size}" for layer, path, size in sized)
    return {"files": len(lines), "folders": sorted({pathlib.Path(path).parent.name for _, path, _ in sized}),
            "manifest_sha256": hashlib.sha256("\n".join(lines).encode("ascii")).hexdigest(), "most_rows": most_rows}


def finished_rows(manifests, folders):
    """--finished-rows: {layer: [(path, bytes)]} of the manifests' deleted dumps, each gone and in a --rows-dir
    folder, each manifest's closing line its count and bytes; a ValueError names the first fault"""
    finished, seen = {}, set()
    for manifest in manifests:
        lines = pathlib.Path(manifest).read_text().split("\n")
        while lines and not lines[-1]:
            lines.pop()
        closing = re.fullmatch(r"files (\d+) rows \d+ bytes (\d+)", lines.pop() if lines else "")
        listed = [re.fullmatch(r"(\d+) (\S+)", line) for line in lines]
        if closing is None or None in listed or int(closing[1]) != len(listed) or int(closing[2]) != sum(
                int(entry[1]) for entry in listed):
            raise ValueError(f"{manifest}: not '<bytes> <path>' lines closed by 'files N rows R bytes B' of them")
        for entry in listed:
            path, name = entry[2], pathlib.Path(entry[2]).name
            dump = re.fullmatch(r"L(\d+)(?:\.r\d+)?", name)
            if dump is None or path in seen or os.path.lexists(path) or str(pathlib.Path(path).parent) not in folders:
                raise ValueError(f"{manifest}: {path}: a dump name, listed once, gone, in a --rows-dir folder")
            seen.add(path)
            finished.setdefault(int(dump[1]), []).append((path, int(entry[1])))
    return finished


def check_finished(writer, path, done, layers, plan, experts):
    """--finished-rows: every planned record of these layers in the .done log and re-read from the file at its
    sha256 (over its parts, as the header's tensor_sha256); exits naming the first fault"""
    with open(path, "rb", buffering=0) as handle:
        for layer in sorted(layers):
            if not any((layer, kind) in plan for kind in fitq_encode.KINDS):
                sys.exit(f"{path}: --finished-rows: layer {layer} is not in the plan")
            for kind in fitq_encode.KINDS:
                for expert in experts if (layer, kind) in plan else []:
                    name = fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind)
                    digest = hashlib.sha256()
                    for part in sorted(writer.tensors[name]["parts"]):
                        offset, size = writer.tensors[name]["parts"][part]
                        digest.update(os.pread(handle.fileno(), size, writer.payload_offset + offset))
                    if done.get(name) != digest.hexdigest():
                        sys.exit(f"{path}: --finished-rows: layer {layer}'s {name} "
                                 f"{'differs from its .done sha256' if name in done else 'is not done'}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def effective_rows(weights):
    """Kish's effective count of rows weighted w^2 (the Hessian's weights): (sum w^2)^2 / sum w^4"""
    squares = weights.astype(numpy.float64) ** 2
    return float(squares.sum() ** 2 / max(float((squares ** 2).sum()), 1e-300))


def ridge_of(arguments, columns, rows):
    """the ridge over the mean diagonal of an input Hessian of rows effective rows: max(damp, a / (1 - a))"""
    weight = min(arguments.shrink * columns / (columns + rows), A_MOST)
    return max(arguments.damp, weight / (1.0 - weight))


def factor_of(hessian, ridge, size):
    """(M float32 [K][K], U's diagonal blocks float32 [K/16][16][16]) with H + ridge mean(diag H) I = U U^T = M D M^T,
    M unit upper triangular in 16-column blocks and D's blocks U_bb U_bb^T; no H: (I, None)"""
    if hessian is None:
        return numpy.eye(size, dtype=numpy.float32), None
    work = hessian.astype(numpy.float64)
    work[numpy.diag_indices(size)] += ridge * max(float(numpy.mean(numpy.diag(work))), 1e-30)
    upper = numpy.linalg.cholesky(work[::-1, ::-1])[::-1, ::-1]  # H = U U^T, U upper triangular
    columns = upper.reshape(size, size // BLOCK, BLOCK).transpose(1, 0, 2)  # [block][K][16]
    blocks = numpy.stack([columns[block, BLOCK * block:BLOCK * (block + 1)] for block in range(size // BLOCK)])
    factor = (columns @ numpy.linalg.inv(blocks)).transpose(1, 0, 2).reshape(size, size)
    return numpy.ascontiguousarray(factor, dtype=numpy.float32), blocks.astype(numpy.float32)


def refit(values, codes, centre, factor, blocks):
    """(each row's scale ratio float64 [N], the proxy error before and after over the values' H-energy): the rows'
    closed-form least H-weighted error scales of codes q against values v (both [N][K] in units), H = M D M^T"""
    decoded = codes.astype(numpy.float32) - numpy.float32(centre)
    rows, size = values.shape
    weighted = []
    for matrix in (decoded, values):
        moved = (matrix @ factor).reshape(rows, size // BLOCK, BLOCK)
        weighted.append(numpy.einsum("nbi,bij->nbj", moved, blocks).reshape(rows, size).astype(numpy.float64))
    across = numpy.einsum("ij,ij->i", weighted[0], weighted[1])
    own = numpy.einsum("ij,ij->i", weighted[0], weighted[0])
    energy = numpy.einsum("ij,ij->i", weighted[1], weighted[1])
    ratio = numpy.clip(numpy.divide(across, own, out=numpy.ones(rows), where=own > 0), *SCALE_LIMITS)
    total = max(float(energy.sum()), 1e-300)
    return ratio, float((energy - 2 * across + own).sum()) / total, (energy - 2 * ratio * across +
                                                                    ratio ** 2 * own).sum() / total


class LayerRows:
    """A layer's captured rows (memory maps) and the Hessians of its experts' records. cache: a folder where the first
    worker of a layer leaves its route index and mean Hessian (LAYER_STATS, under a lock) for the others to map."""

    def __init__(self, layer, paths, arguments, cache=None):
        self.layer, self.arguments = layer, arguments
        self.files = [numpy.memmap(path, dtype=ROW_TYPE, mode="r") for path in paths]
        self.starts = numpy.cumsum([0] + [len(rows) for rows in self.files])
        self.gate_up_words = fitq_encode.sign_bits(fitq_encode.GATE_UP_SIGNS.format(layer=layer), HIDDEN)
        self.gate_up_signs = fitq_verify.signs_of(self.gate_up_words, HIDDEN)
        self.prior_on_card = False  # --fused-factor: the layer's mean set on this worker's card
        if cache is None:
            self.stats_made()
            return
        folder, key = pathlib.Path(cache), json.dumps([[path, os.path.getsize(path)] for path in paths])
        with open(folder / f"L{layer}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            made = folder / f"L{layer}.key"
            if made.exists() and made.read_text() == key:
                for name in LAYER_STATS:
                    setattr(self, name, numpy.load(folder / f"L{layer}.{name}.npy", mmap_mode="r"))
                return
            self.stats_made()
            for name in LAYER_STATS:
                partial = folder / f"L{layer}.{name}.partial.npy"
                numpy.save(partial, getattr(self, name))
                os.replace(partial, folder / f"L{layer}.{name}.npy")
            made.write_text(key)

    def stats_made(self):
        """the route index (each expert's flat (row, slot) places, in order) and the layer's mean gate/up Hessian"""
        picks = numpy.concatenate([numpy.asarray(rows["picks"]) for rows in self.files])
        experts = picks["expert"].astype(numpy.int64).ravel()
        self.weights = picks["weight"].astype(numpy.float32).ravel()
        self.order = numpy.argsort(experts, kind="stable")  # flat (row, slot) places, expert by expert
        self.bounds = numpy.searchsorted(experts[self.order], numpy.arange(EXPERTS + 1))
        sample = numpy.unique(numpy.linspace(0, self.starts[-1] - 1, min(MEAN_ROWS, self.starts[-1])).astype(
            numpy.int64))
        inputs = self.mean_inputs(sample)
        squares = (self.weights.reshape(-1, ROUTES)[sample] ** 2).sum(1)
        self.layer_mean = (inputs.T * squares) @ inputs / max(float(squares.sum()), 1e-30)

    def mean_inputs(self, sample):
        """the sampled rows in the basis of the layer's mean Hessian: gate/up's rotated one"""
        return rotated(self.gathered(sample), self.gate_up_signs)

    def gathered(self, rows, raw=False):
        """the FFN input rows float32 [len(rows)][HIDDEN] of the (sorted) row numbers (raw: their bfloat16 bits)"""
        out = numpy.empty((len(rows), HIDDEN), dtype=numpy.uint16 if raw else numpy.float32)
        for index, rows_of_file in enumerate(self.files):
            first, last = numpy.searchsorted(rows, (self.starts[index], self.starts[index + 1]))
            if last > first:
                block = rows_of_file["hidden"][rows[first:last] - self.starts[index]]
                out[first:last] = block if raw else bfloat16_rows(block)
        return out

    def keep(self, expert, card, w13_bytes, places):
        """--fused-factor, both kinds of e in its call: e's rows kept on the card (ozaki_cuda_rows: one gather and one
        upload) and w13 decoded there from the pack's w1 and w3 bytes (ozaki_cuda_w13, places: HIDDEN's code and
        scale places), for fused(kept=True); a rowless expert keeps nothing (its factors need no rows)"""
        lib, device = card
        rows, weights = self.routed(expert)
        if not len(rows):
            return
        raw, weights = self.gathered(rows, raw=True), numpy.ascontiguousarray(weights, dtype=numpy.float32)
        code_places, scale_places = places
        status = lib.ozaki_cuda_rows(device, len(rows), HIDDEN, raw.ctypes.data, weights.ctypes.data) or (
            lib.ozaki_cuda_w13(device, HIDDEN, INTERMEDIATE, *w13_bytes, code_places.ctypes.data,
                               scale_places.ctypes.data, None))
        if status:
            raise RuntimeError(f"card {device}: layer {self.layer} expert {expert}: the kept rows: error {status}")

    def routed(self, expert):
        """e's rows (sorted; at most --most-rows, evenly spaced) and their route weights"""
        places = numpy.sort(self.order[self.bounds[expert]:self.bounds[expert + 1]])
        most = self.arguments.most_rows
        if most and len(places) > most:
            places = places[numpy.linspace(0, len(places) - 1, most).astype(numpy.int64)]
        return places // ROUTES, self.weights[places]

    def hessian(self, expert, kind, native, card=None):
        """(H in the record's rotated input basis (None under the kind's floor), e's routed rows, their effective
        count, the ridge); card: (the library, the device) to form the sums on its tensor cores"""
        rows, weights = self.routed(expert)
        count = effective_rows(weights) if len(rows) else 0.0
        floor = self.arguments.floor_gate_up if kind == "gate_up" else self.arguments.floor_down
        if count < floor:
            return None, len(rows), count, 0.0
        if kind == "gate_up":
            ridge = ridge_of(self.arguments, HIDDEN, count + self.arguments.prior_rows)
            if len(rows) == 0:
                return self.layer_mean, 0, count, ridge
            if card:
                raw, weights = self.gathered(rows, raw=True), numpy.ascontiguousarray(weights)  # held for the call
                sums = numpy.zeros((HIDDEN, HIDDEN), dtype=numpy.float64 if card[2] else numpy.float32)
                gram = card[0].fitq_cuda_input_gram_integer if card[2] else card[0].fitq_cuda_input_gram
                status = gram(card[1], len(rows), HIDDEN, raw.ctypes.data, weights.ctypes.data, sums.ctypes.data)
                if status:
                    raise RuntimeError(f"card {card[1]}: layer {self.layer} expert {expert}: CUDA error {status}")
                own = (card_rotated(sums, self.gate_up_signs) / max(float((weights ** 2).sum()), 1e-30)).astype(
                    numpy.float32)
            else:
                scaled = rotated(self.gathered(rows), self.gate_up_signs) * weights[:, None]
                own = scaled.T @ scaled / max(float((weights ** 2).sum()), 1e-30)
            share = len(rows) / (len(rows) + self.arguments.prior_rows)
            return share * own + (1.0 - share) * self.layer_mean, len(rows), count, ridge
        ridge = ridge_of(self.arguments, INTERMEDIATE, count)
        if len(rows) == 0:
            return numpy.eye(INTERMEDIATE, dtype=numpy.float32), 0, count, ridge
        signs = fitq_verify.signs_of(
            fitq_encode.sign_bits(fitq_encode.DOWN_SIGNS.format(layer=self.layer, expert=expert), INTERMEDIATE),
            INTERMEDIATE)
        if card:  # the native FP4 values are exact in bfloat16: their float32 bits' high halves
            raw, weights = self.gathered(rows, raw=True), numpy.ascontiguousarray(weights)  # held for the call
            sums = numpy.zeros((INTERMEDIATE, INTERMEDIATE), dtype=numpy.float64 if card[2] else numpy.float32)
            w13 = (numpy.ascontiguousarray(native, dtype=numpy.float32).view(numpy.uint32) >> 16).astype(numpy.uint16)
            gram = card[0].fitq_cuda_down_gram_integer if card[2] else card[0].fitq_cuda_down_gram
            status = gram(card[1], len(rows), HIDDEN, INTERMEDIATE, raw.ctypes.data, weights.ctypes.data,
                          w13.ctypes.data, SWIGLU_LIMIT, sums.ctypes.data)
            if status:
                raise RuntimeError(f"card {card[1]}: layer {self.layer} expert {expert}: CUDA error {status}")
            return (card_rotated(sums, signs) / max(float((weights ** 2).sum()), 1e-30)).astype(numpy.float32), len(
                rows), count, ridge
        gate_up = self.gathered(rows) @ native.T  # [n][2 I]: w1's rows, then w3's
        gate = numpy.minimum(gate_up[:, :INTERMEDIATE], SWIGLU_LIMIT)
        up = numpy.clip(gate_up[:, INTERMEDIATE:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
        activations = gate / (1.0 + numpy.exp(-gate)) * up
        scaled = rotated(activations, signs) * weights[:, None]
        return scaled.T @ scaled / max(float((weights ** 2).sum()), 1e-30), len(rows), count, ridge

    def fused(self, expert, kind, native, card, kept=False):
        """--fused-factor: (M, U's diagonal blocks (None: M = I under the kind's floor), e's routed rows, their
        effective count, the ridge), the Hessian formed and factored on the card (lib, device) in one call (kept: on
        keep()'s rows and w13, the same bits)"""
        lib, device = card
        rows, weights = self.routed(expert)
        count = effective_rows(weights) if len(rows) else 0.0
        gate_up = kind == "gate_up"
        size = HIDDEN if gate_up else INTERMEDIATE
        if count < (self.arguments.floor_gate_up if gate_up else self.arguments.floor_down):
            return numpy.eye(size, dtype=numpy.float32), None, len(rows), count, 0.0
        ridge = ridge_of(self.arguments, size, count + self.arguments.prior_rows if gate_up else count)
        factor = numpy.empty((size, size), dtype=numpy.float32)
        blocks = numpy.empty((size // BLOCK, BLOCK, BLOCK), dtype=numpy.float32)
        outputs = (OZAKI_FACTOR_BITS, factor.ctypes.data, blocks.ctypes.data)
        if len(rows) == 0:  # the fused calls take rows: the layer's mean (gate/up) or I (down) factored alone
            hessian = numpy.array(self.layer_mean if gate_up else numpy.eye(size), dtype=numpy.float64)
            status = lib.ozaki_cuda_factor(device, size, hessian.ctypes.data, ridge, *outputs)
        else:
            weights = numpy.ascontiguousarray(weights, dtype=numpy.float32)
            raw = None if kept else self.gathered(rows, raw=True)
            total = max(float((weights.astype(numpy.float64) ** 2).sum()), TOTAL_LEAST)
            if gate_up:
                if not self.prior_on_card:  # this worker's card holds one layer's mean at a time
                    prior = numpy.ascontiguousarray(self.layer_mean, dtype=numpy.float32)
                    status = lib.ozaki_cuda_prior(device, HIDDEN, prior.ctypes.data)
                    if status:
                        raise RuntimeError(f"card {device}: layer {self.layer}: the prior: error {status}")
                    self.prior_on_card = True
                share = len(rows) / (len(rows) + self.arguments.prior_rows)
                words = self.gate_up_words.ctypes.data
                status = lib.ozaki_cuda_resident_input_factor(
                    device, words, OZAKI_OPERAND_BITS, total, share, ridge, *outputs) if kept else (
                    lib.ozaki_cuda_rotated_input_factor(device, len(rows), HIDDEN, raw.ctypes.data, weights.ctypes.data,
                                                        words, OZAKI_OPERAND_BITS, total, share, ridge, *outputs))
            else:
                signs = fitq_encode.sign_bits(fitq_encode.DOWN_SIGNS.format(layer=self.layer, expert=expert),
                                              INTERMEDIATE)
                if kept:  # w13 decoded on the card by keep()
                    status = lib.ozaki_cuda_resident_down_factor(device, INTERMEDIATE, None, SWIGLU_LIMIT,
                                                                 signs.ctypes.data, OZAKI_OPERAND_BITS, total, ridge,
                                                                 *outputs)
                else:  # the native FP4 values are exact in bfloat16: their float32 bits' high halves
                    w13 = (numpy.ascontiguousarray(native, dtype=numpy.float32).view(numpy.uint32) >> 16).astype(
                        numpy.uint16)
                    status = lib.ozaki_cuda_rotated_down_factor(device, len(rows), HIDDEN, INTERMEDIATE,
                                                                raw.ctypes.data, weights.ctypes.data, w13.ctypes.data,
                                                                SWIGLU_LIMIT, signs.ctypes.data, OZAKI_OPERAND_BITS,
                                                                total, ridge, *outputs)
        if status:
            raise RuntimeError(f"card {device}: layer {self.layer} expert {expert} {kind}: the fused factor: " + (
                "not positive definite" if status == OZAKI_NOT_POSITIVE_DEFINITE else f"error {status}"))
        return factor, blocks, len(rows), count, ridge


class Finisher(threading.Thread):
    """a kind's refit and writes in a thread beside the worker's next kind (the same records, written later); its
    error is raised by settled()"""

    def __init__(self, finish):
        super().__init__(name="refit")
        self.finish, self.error = finish, None
        self.start()

    def run(self):
        try:
            self.finish()
        except BaseException as error:  # noqa: BLE001 - raised again by settled()
            self.error = error

    def settled(self):
        self.join()
        if self.error:
            raise self.error


def pending(done, layer, experts, kind):
    """the experts some file lacks the (layer, kind) record of (done: path -> its .done records)"""
    return [expert for expert in experts if any(fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind)
                                                not in names for names in done.values())]


def timing_at(device, kind):
    """a card and kind's place in the timing table (its calls' seconds, then their matrices)"""
    return (device * len(fitq_encode.KINDS) + fitq_encode.KINDS.index(kind)) * 2


def projected(timing, device, kind, count):
    """seconds for count matrices of kind on the card from its calls so far (0 before its first)"""
    at = timing_at(device, kind)
    return timing[at] / timing[at + 1] * count if timing[at + 1] else 0.0


def work(device, arguments, items, counter, lock, writers, done, timing, drained, worker):
    lib = ctypes.CDLL(arguments.library)
    lib.fitq_cuda_rows.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_char_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.fitq_cuda_values.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float,
                                     ctypes.c_void_p, ctypes.c_void_p]
    lib.fitq_cuda_ldlq.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p]
    if arguments.lookahead:
        lib.fitq_cuda_lookahead.argtypes = [ctypes.c_int]
        lib.fitq_cuda_lookahead(1)
    if arguments.tail:
        lib.fitq_cuda_tail.argtypes = [ctypes.c_int, ctypes.c_int]
        if lib.fitq_cuda_tail(*arguments.tail):
            raise RuntimeError(f"card {device}: --tail {arguments.tail}: refused")
    if arguments.search_kernel == "beam":
        if not hasattr(lib, "fitq_cuda_beam"):
            raise RuntimeError(f"{arguments.library}: no fitq_cuda_beam (fitq_beam.cu built beside fitq_trellis.cu)")
        lib.fitq_cuda_beam.argtypes = [ctypes.c_int]
        lib.fitq_cuda_beam(1)
        if not hasattr(lib, "fitq_beam_kernel") or lib.fitq_beam_kernel(BEAM_KERNELS[arguments.beam_kernel]):
            raise RuntimeError(f"{arguments.library}: no fitq_beam_kernel {arguments.beam_kernel}")
    card = None
    if arguments.card_hessians or arguments.integer_hessians:
        suffix = "_integer" if arguments.integer_hessians else ""
        getattr(lib, "fitq_cuda_input_gram" + suffix).argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_int,
                                                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        getattr(lib, "fitq_cuda_down_gram" + suffix).argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_int,
                                                                 ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                                                 ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        card = (lib, device, arguments.integer_hessians)
    if arguments.fused_factor:
        factor_outputs = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]  # factor bits, M, the blocks
        lib.ozaki_cuda_prior.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ozaki_cuda_rotated_input_factor.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_void_p,
                                                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                                        ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                                        *factor_outputs]
        lib.ozaki_cuda_rotated_down_factor.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int,
                                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                       ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                                       ctypes.c_double, *factor_outputs]
        lib.ozaki_cuda_factor.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_int,
                                          ctypes.c_void_p, ctypes.c_void_p]
        card = (lib, device)
    keeping = arguments.fused_factor and not arguments.rows_each_kind  # an expert's rows once for both kinds
    if keeping:
        if not all(hasattr(lib, name) for name in KEPT_ROWS_ENTRIES):
            raise RuntimeError(f"{arguments.library}: no {', '.join(KEPT_ROWS_ENTRIES)} (--rows-each-kind without)")
        lib.ozaki_cuda_rows.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.ozaki_cuda_w13.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.ozaki_cuda_resident_input_factor.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                                         ctypes.c_double, ctypes.c_double, *factor_outputs]
        lib.ozaki_cuda_resident_down_factor.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float,
                                                        ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                                        ctypes.c_double, *factor_outputs]
    group = dict(arguments.group).get(device, DEFAULT_GROUP)
    _, extents, _, tensors = make_pack.read_pack_tables(arguments.pack)
    tensors = {tensor["name"].decode(): tensor for tensor in tensors}
    places = {}
    for size in (HIDDEN, INTERMEDIATE):
        code_places, scale_places = kernel_layouts.e2m1_places_of(size)
        places[size] = (numpy.ascontiguousarray(code_places, dtype=numpy.int32),
                        numpy.ascontiguousarray(scale_places, dtype=numpy.int32))
    pack = os.open(arguments.pack, os.O_RDONLY)
    writer = writers[0][0]
    outputs = [(target, os.open(path, os.O_WRONLY), open(path + fitq_encode.DONE_SUFFIX, "a"))
               for target, path in writers]
    rows, stopping = None, False

    def drain(what, seconds):  # --deadline: this worker starts nothing more
        drained[worker] = arguments.deadline - time.time()
        print(f"card {device}: drained before {what} (projected {seconds:.0f} s), {abs(drained[worker]):.0f} s "
              f"{'before' if drained[worker] >= 0 else 'past'} the deadline", flush=True)

    def kind_call(layer, kind, matrices, size, columns, batch, started, paired):
        """a kind's host phase and search of batch (experts of layer); returns its finish (the refit, the
        records and the line) on this call's own arrays, run beside the next kind's host phase and search. paired:
        down's fused factors of the call's experts, made beside gate/up's from its kept rows (expert -> fused())"""
        kind_started = time.time()
        both = set(pending(done, layer, batch, "down")) if keeping and kind == "gate_up" and (
            layer, "down") in arguments.plan else set()  # the experts whose rows are kept for both kinds
        values = numpy.zeros((len(batch), size, columns), dtype=numpy.float32)
        factors = numpy.zeros((len(batch), columns, columns), dtype=numpy.float32)
        scales, signs_out, routed, blocks, counts = [], [], [], [], []
        for index, expert in enumerate(batch):
            name = fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind)
            record = writer.tensors[name]
            sign_in = fitq_encode.sign_bits(record["sign_in"], columns)
            code_places, scale_places = places[columns]
            stored_parts = []
            for part, matrix in enumerate(matrices):
                stored = fitq_encode.matrix_bytes(pack, tensors, extents, fitq_encode.EXPERT_WEIGHT.format(
                    layer=layer, expert=expert, matrix=matrix))
                stored_parts.append(stored)
                status = lib.fitq_cuda_rows(device, size, columns, part * (size // len(matrices)),
                                            size // len(matrices), stored, len(stored), code_places.ctypes.data,
                                            scale_places.ctypes.data, sign_in.ctypes.data)
                if status:
                    raise RuntimeError(f"card {device}: {name}: CUDA error {status}")
            sign_out = fitq_encode.sign_bits(name + ".out", size, arguments.out_sign_seed)
            row_scales = numpy.zeros(size, dtype=numpy.uint16)
            status = lib.fitq_cuda_values(device, size, columns, sign_out.ctypes.data, record["unit"],
                                          values[index].ctypes.data, row_scales.ctypes.data)
            if status:
                raise RuntimeError(f"card {device}: {name}: CUDA error {status}")
            if arguments.rot_blocks[kind] > 1:
                values[index] = mixed(values[index], arguments.rot_blocks[kind])
            native = None if kind == "gate_up" or arguments.identity or expert in paired else (
                fitq_verify.native_weights(pack, tensors, extents, layer, expert, ("w1", "w3"), HIDDEN))
            if expert in both:  # one gather and upload of the rows, w13 from gate/up's bytes, both factors
                rows.keep(expert, card, stored_parts, places[HIDDEN])
                paired[expert] = rows.fused(expert, "down", None, card, kept=True)
                factors[index], diagonal, count, effective, ridge = rows.fused(expert, kind, None, card, kept=True)
            elif arguments.fused_factor:
                factors[index], diagonal, count, effective, ridge = paired.pop(expert, None) or rows.fused(
                    expert, kind, native, card)
            else:
                hessian, count, effective, ridge = (None, 0, 0.0, 0.0) if arguments.identity else rows.hessian(
                    expert, kind, native, card)
                if hessian is not None and arguments.rot_blocks[kind] > 1:
                    hessian = mixed(mixed(hessian, arguments.rot_blocks[kind]).T, arguments.rot_blocks[kind]).T
                factors[index], diagonal = factor_of(hessian, ridge, columns)
            blocks.append(diagonal)
            scales.append(row_scales)
            signs_out.append(sign_out)
            routed.append(count)
            counts.append({} if arguments.identity else {"n_eff": round(effective, 1), "ridge": ridge,
                                                         "identity": diagonal is None})
        if both and (lib.ozaki_cuda_rows(device, 0, HIDDEN, None, None) or lib.ozaki_cuda_w13(
                device, HIDDEN, INTERMEDIATE, None, None, None, None, None)):  # the card's memory back for the search
            raise RuntimeError(f"card {device}: layer {layer}: freeing the kept rows")
        record = writer.tensors[fitq_encode.RECORD.format(layer=layer, expert=batch[0], kind=kind)]
        word_count = fitq_file.stream_words(record["code"])
        tiles = size * columns // fitq_file.TILE_SIDE ** 2
        words = numpy.zeros((len(batch), tiles * word_count), dtype=numpy.uint32)
        sse = numpy.zeros(len(batch), dtype=numpy.float64)
        refitting = arguments.refit and not arguments.identity
        codes = numpy.zeros((len(batch), size, columns), dtype=numpy.uint8) if refitting else None
        search_started = time.time()
        status = lib.fitq_cuda_ldlq(device, record["kS"], arguments.keep, len(batch), size, columns,
                                    values.ctypes.data, factors.ctypes.data, record["centre"], words.ctypes.data,
                                    sse.ctypes.data, codes.ctypes.data if refitting else None)
        if status:
            raise RuntimeError(f"card {device}: layer {layer} {kind}: CUDA error {status}")
        search_ended = time.time()

        def finish():
            refit_started = time.time()
            proxies, searched = [None] * len(batch), [row_scales.copy() for row_scales in scales]
            for index in range(len(batch) if refitting else 0):
                if blocks[index] is None:  # M = I under the floor: the plain search's scales
                    continue
                ratio, before, after = refit(values[index], codes[index], record["centre"], factors[index],
                                             blocks[index])
                refitted = (scales[index].view(numpy.float16).astype(numpy.float64) * ratio).astype(numpy.float16)
                scales[index] = numpy.where(numpy.isfinite(refitted) & (refitted > 0), refitted.view(numpy.uint16),
                                            scales[index])
                proxies[index] = {"proxy_before": before, "proxy_after": float(after),
                                  "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max())}
            for (target, handle, log), final in zip(outputs, (scales, searched)):
                for index, expert in enumerate(batch):
                    name = fitq_encode.RECORD.format(layer=layer, expert=expert, kind=kind)
                    digest = target.write_parts(handle, name, {"streams": words[index].tobytes(),
                                                               "s_row": final[index].tobytes(),
                                                               "out_signs": signs_out[index].tobytes()})
                    line = {"name": name, "sha256": digest, "sse_units": float(sse[index]),
                            "routed_rows": routed[index], **counts[index]}
                    log.write(json.dumps(dict(line, **((final is scales and proxies[index]) or {}))) + "\n")
                log.flush()
            fitted = [proxy for proxy in proxies if proxy]
            refitted = ("" if not fitted else ", H proxy {:.5f} -> {:.5f}".format(
                numpy.mean([proxy["proxy_before"] for proxy in fitted]),
                numpy.mean([proxy["proxy_after"] for proxy in fitted])))
            print(f"card {device}: layer {layer} {kind} experts {batch[0]}-{batch[-1]}: mean squared error (units^2) "
                  f"{sse.sum() / (len(batch) * size * columns):.4f}{refitted}, {time.time() - started:.1f} s (host "
                  f"{search_started - kind_started:.1f} s, search {search_ended - search_started:.1f} s, refit and "
                  f"writes {time.time() - refit_started:.1f} s)", flush=True)
            with lock:  # the kind's own seconds (host, search, refit), however they overlapped
                at = timing_at(device, kind)
                timing[at] += search_ended - kind_started + time.time() - refit_started
                timing[at + 1] += len(batch)
        return finish

    finisher = None  # the previous kind's refit and writes (a thread unless --serial-refit)
    while not stopping:
        with lock:  # the next call: up to `group` experts, all of one layer (fewer if more would end past the deadline)
            first = counter.value
            last = min(first + group, len(items))
            while last > first and items[last - 1][0] != items[first][0]:
                last -= 1
            if first < len(items) and arguments.deadline:
                layer, experts = items[first][0], [expert for _, expert in items[first:last]]
                seconds = [sum(projected(timing, device, kind, len(pending(done, layer, experts[:count], kind)))
                               for kind in fitq_encode.KINDS if (layer, kind) in arguments.plan)
                           for count in range(len(experts) + 1)]  # each call size's projection
                left = arguments.deadline - time.time()
                fits = max((count for count, projection in enumerate(seconds) if projection <= left), default=0)
                if fits == 0:
                    drain(f"layer {layer} experts {experts[0]}-{experts[-1]}", seconds[-1])
                    break
                if fits < len(experts):
                    print(f"card {device}: the call shrunk to {fits} of {len(experts)} experts ({seconds[fits]:.0f} s "
                          f"projected, {left:.0f} s before the deadline)", flush=True)
                    last = first + fits
            counter.value = last
        if first >= len(items):
            break
        layer, experts = items[first][0], [expert for _, expert in items[first:last]]
        if not arguments.identity and (rows is None or rows.layer != layer):
            if finisher:  # a layer's statistics (host products) never beside the refit's
                finisher.settled()
                finisher = None
            rows = None
            rows = LayerRows(layer, arguments.rows[layer], arguments, arguments.out + LAYER_CACHE_SUFFIX)
        started, paired = time.time(), {}
        for kind, matrices, size, columns in (("gate_up", ("w1", "w3"), 2 * INTERMEDIATE, HIDDEN),
                                              ("down", ("w2",), HIDDEN, INTERMEDIATE)):
            batch = pending(done, layer, experts, kind) if (layer, kind) in arguments.plan else []
            if not batch:  # a resumed call's kinds already done stay as they are
                continue
            seconds = projected(timing, device, kind, len(batch))
            if arguments.deadline and time.time() + seconds > arguments.deadline:
                drain(f"layer {layer} {kind} experts {batch[0]}-{batch[-1]}", seconds)
                stopping = True
                break
            finish = kind_call(layer, kind, matrices, size, columns, batch, started, paired)
            if finisher:  # the previous kind's refit and writes end before this kind's begin
                finisher.settled()
            finisher = None if arguments.serial_refit else Finisher(finish)
            if arguments.serial_refit:
                finish()
    if finisher:
        finisher.settled()
    for _, handle, log in outputs:
        os.close(handle)
        log.close()
    os.close(pack)


def same_bits_resume(meta, plain_meta, file_meta, commit, out):
    """--same-bits-as COMMIT: when out's header (file_meta) is COMMIT's, meta and plain_meta take its converter and
    library, and, for a header written before the native pack's record (a model without fitq_encode.PACK_KEYS) that
    names the same pack file, its model; another commit's header is left to the resume, which refuses it."""
    if file_meta.get("converter", {}).get("commit") != commit:
        return
    library = file_meta["recipe"]["library"]
    print(f"{out}: converter {meta['converter']['commit']} and {meta['recipe']['library']['name']} resume the file of "
          f"{commit} and {library['name']} (--same-bits-as: the header keeps them)", flush=True)
    meta["converter"] = plain_meta["converter"] = file_meta["converter"]
    meta["recipe"]["library"] = plain_meta["recipe"]["library"] = library
    model = file_meta.get("model", {})
    if not any(key in model for key in fitq_encode.PACK_KEYS) and model.get("source") == meta["model"]["source"]:
        print(f"{out}: its header records no native pack (written before the record): {model['source']} is not "
              "checked", flush=True)
        meta["model"], plain_meta["model"] = dict(model), dict(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", action="append", default=[], help="<layer>:<DIAG_MOE_ROWS dump> (more: joined)")
    parser.add_argument("--rows-dir", action="append", default=[], help="a folder of L<layer>[.r*] dumps (more: joined)")
    parser.add_argument("--finished-rows", action="append", default=[], metavar="MANIFEST",
                        help="dumps deleted after their layers finished (resume only; the module's text)")
    parser.add_argument("--layers", help="the layers to encode (default: every layer with rows)")
    parser.add_argument("--narrow", default=fitq_encode.DEFAULT_NARROW)
    parser.add_argument("--middle", default="", help="layers at t2p5")
    parser.add_argument("--plan", default="", help="each (layer, kind)'s code, those records only (fitq_encode.py)")
    parser.add_argument("--experts", default=f"0-{EXPERTS - 1}", help="a test's subset (the file is partial)")
    parser.add_argument("--keep", type=int, default=16)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--group", action="append", default=[], help="<card>:<experts a call>")
    parser.add_argument("--damp", type=float, default=0.01, help="the least ridge over the mean diagonal")
    parser.add_argument("--shrink", type=float, default=0.0, help="C: a ridge a / (1 - a) at least, a = C K / (K + n)")
    parser.add_argument("--floor-gate-up", type=float, default=0.0, help="gate/up's least effective rows (else M = I)")
    parser.add_argument("--floor-down", type=float, default=0.0, help="down's least effective rows (else M = I)")
    parser.add_argument("--prior-rows", type=float, default=256.0)
    parser.add_argument("--most-rows", type=int, default=0, help="an expert's rows at most (0: all)")
    parser.add_argument("--refit", action="store_true", help="refit each output row's scale after the search")
    parser.add_argument("--norefit-out", help="also this FITQ file: the same search, its searched row scales")
    parser.add_argument("--identity", action="store_true", help="M = I: the plain search's bits (a test)")
    parser.add_argument("--card-hessians", action="store_true",
                        help="form the input Hessians' sums on the cards' tensor cores (float-accurate, not the bits)")
    parser.add_argument("--integer-hessians", action="store_true",
                        help="form them as exact integer sums on the cards (the same bits on every card)")
    parser.add_argument("--fused-factor", action="store_true",
                        help="the Hessians and their factors on the cards, one call each (ozaki_gram.cu)")
    parser.add_argument("--lookahead", action="store_true", help="the search's closure lookahead")
    parser.add_argument("--tail", help="KEEP:STEPS: with the lookahead, pass 2's beam widened before it")
    parser.add_argument("--search-kernel", choices=("auto", "tile", "beam"), default="auto",
                        help=f"auto: keep at most {TILE_KEEP_MOST} without the tail on the one-thread-a-tile search, "
                        "else the cooperative beam")
    parser.add_argument("--beam-kernel", choices=tuple(BEAM_KERNELS), default="fast",
                        help="the beam's kernel (the same words by test; the recipe names it)")
    parser.add_argument("--out-sign-seed", type=int, help="the output signs' seed (default: the file's)")
    parser.add_argument("--rot-in-blocks", type=int, default=1, help="rot_in = 128 x this (where K allows)")
    parser.add_argument("--library", required=True)
    parser.add_argument("--source-commit", help="the converter's commit, for a copy outside its git tree")
    parser.add_argument("--serial-refit", action="store_true",
                        help="each kind's refit and writes before the next kind (default: beside it, in a thread)")
    parser.add_argument("--rows-each-kind", action="store_true",
                        help="--fused-factor: each kind's call uploads the rows (default: once an expert, kept)")
    parser.add_argument("--same-bits-as", metavar="COMMIT",
                        help="resume a file COMMIT's converter wrote (the same bits; the header keeps its converter "
                        "and library)")
    parser.add_argument("--deadline", type=float, help="unix time the calls must end by: a worker starts no call or "
                        "kind its card's measured time a matrix projects past it (the rest stays for a resume)")
    arguments = parser.parse_args()
    rows = rows_named(arguments)
    if arguments.plan:
        try:
            arguments.layers = ",".join(str(layer) for layer, _ in fitq_encode.plan_of(arguments.plan, [], set(),
                                                                                         set()))
        except ValueError as error:
            parser.error(str(error))
    try:
        finished = finished_rows(arguments.finished_rows, {str(pathlib.Path(folder)) for folder in arguments.rows_dir})
    except ValueError as error:
        parser.error(f"--finished-rows {error}")
    if finished and not os.path.exists(arguments.out):
        parser.error("--finished-rows: a resume's only (no file to resume)")
    if arguments.layers is not None:
        chosen = set(fitq_encode.numbers(arguments.layers))
        if chosen - set(rows) - set(finished) or set(finished) - chosen:
            parser.error(f"--layers {sorted(chosen - set(rows) - set(finished))}: no rows; --finished-rows "
                         f"{sorted(set(finished) - chosen)}: not chosen")
        rows = {layer: paths for layer, paths in rows.items() if layer in chosen}
    arguments.rows = rows
    arguments.group = [(int(card), int(size)) for card, _, size in (text.partition(":") for text in arguments.group)]
    if any(size < 1 for _, size in arguments.group):
        parser.error("--group <card>:<experts a call>: at least 1 expert a call")
    arguments.stats = None
    layers, experts = sorted(set(arguments.rows) | set(finished)), fitq_encode.numbers(arguments.experts)
    narrow, middle = set(fitq_encode.numbers(arguments.narrow)), set(fitq_encode.numbers(arguments.middle))
    if not layers or narrow & middle:
        parser.error("--rows names the layers; --narrow and --middle share none")
    if arguments.card_hessians + arguments.integer_hessians + arguments.fused_factor > 1:
        parser.error("one of --card-hessians, --integer-hessians and --fused-factor")
    if arguments.fused_factor and (arguments.identity or arguments.rot_in_blocks != 1):
        parser.error("--fused-factor: not with --identity; rot_in 128 only (--rot-in-blocks 1)")
    if os.environ.get("OPENBLAS_NUM_THREADS") != str(BLAS_THREADS):
        parser.error(f"OPENBLAS_NUM_THREADS={BLAS_THREADS}: the recipe pins the host BLAS's threads")
    arguments.plan = {(layer, kind): code for (layer, kind), code in
                      fitq_encode.plan_of(arguments.plan, layers, narrow, middle).items() if layer in layers}
    if arguments.tail:
        keep, _, steps = arguments.tail.partition(":")
        arguments.tail = (int(keep), int(steps or 0))
    if arguments.search_kernel == "auto":
        arguments.search_kernel = "beam" if arguments.tail or arguments.keep > TILE_KEEP_MOST else "tile"
    blocks = arguments.rot_in_blocks
    if blocks < 1 or blocks & (blocks - 1):
        parser.error(f"--rot-in-blocks {blocks}: a power of two")
    arguments.rot_blocks = {kind: min(blocks, largest_block(columns) // ROTATION)
                            for kind, columns in (("gate_up", HIDDEN), ("down", INTERMEDIATE))}
    rot_in = {kind: ROTATION * count for kind, count in arguments.rot_blocks.items()}
    meta = fitq_encode.meta_of(arguments, arguments.plan)
    meta["recipe"]["tool"] = "anemone tools/models/deepseek_v41_flash/convert/fitq_ldlq.py"
    floors = [f"{kind} under {floor:g}" for kind, floor in (("gate/up", arguments.floor_gate_up),
                                                             ("down", arguments.floor_down)) if floor > 0]
    meta["recipe"]["search"] = ("tail-biting beam, block LDLQ (16 columns) with " +
                                ("M = I (no feedback)" if arguments.identity else
                                 f"per-expert input Hessians from the engine's DIAG_MOE_ROWS capture, damp "
                                 f"{arguments.damp}" +
                                 (f", the ridge max(damp, a / (1 - a)), a = {arguments.shrink:g} K / (K + n) (n the "
                                  "Kish effective rows, gate/up's plus the prior rows)" if arguments.shrink else "") +
                                 f", gate/up blended with its layer's over {arguments.prior_rows:g} rows" +
                                 (f"; M = I for experts of effective rows {' and '.join(floors)}" if floors else "") +
                                 (f", at most {arguments.most_rows} rows an expert" if arguments.most_rows else "")))
    if arguments.lookahead or arguments.tail:
        meta["recipe"]["search"] += "; the closure lookahead (the last free positions completed exhaustively)"
    if arguments.tail:
        meta["recipe"]["search"] += (f", the beam widened to {arguments.tail[0]} windows over the {arguments.tail[1]} "
                                     "positions before it")
    if arguments.search_kernel == "beam":
        meta["recipe"]["search"] += BEAM_SEARCH + f", its {arguments.beam_kernel} kernel"
    if arguments.out_sign_seed is not None:
        meta["seeds"]["out_signs"] = arguments.out_sign_seed
    if blocks > 1:
        meta["rotation"]["in"] = rot_in
    meta["recipe"]["hessians"] = (
        "none (M = I)" if arguments.identity else
        f"ozaki-fused: the Gram, blend, ridge and reversed Cholesky on the cards (ozaki_cuda_rotated_input_factor, "
        f"ozaki_cuda_rotated_down_factor; operand bits {OZAKI_OPERAND_BITS}, factor bits {OZAKI_FACTOR_BITS})"
        if arguments.fused_factor else
        "integer: exact sums of int8 slices on the cards' integer tensor cores (fitq_cuda_input_gram_integer, "
        "fitq_cuda_down_gram_integer), mirrored and rotated in float64 on the host" if arguments.integer_hessians else
        "card: float sums of bfloat16 halves on the cards' tensor cores (fitq_cuda_input_gram, fitq_cuda_down_gram)"
        if arguments.card_hessians else "host: float32 BLAS sums")
    meta["recipe"]["rows"] = None if arguments.identity else rows_identity(arguments.rows, arguments.most_rows,
                                                                           finished)
    meta["recipe"]["library"] = {"name": pathlib.Path(arguments.library).name, "sha256": file_sha256(arguments.library)}
    meta["recipe"]["host"] = {"numpy": numpy.__version__, "blas_threads": BLAS_THREADS}
    plain_meta = json.loads(json.dumps(meta))
    if arguments.refit and not arguments.identity:
        meta["recipe"]["row_scale"] += ", then refitted in closed form against the damped input Hessian"
        meta["recipe"]["search"] += "; row scales refitted in closed form (H-weighted)"
    if arguments.same_bits_as and os.path.exists(arguments.out):
        same_bits_resume(meta, plain_meta, fitq_encode.stored_meta(arguments.out), arguments.same_bits_as,
                         arguments.out)
    writers = [(fitq_file.FitqWriter(path, fitq_encode.records_of(arguments.plan, experts, arguments.keep, rot_in),
                                    file_meta),
                path) for path, file_meta in ((arguments.out, meta), (arguments.norefit_out, plain_meta)) if path]
    done = {}
    for writer, path in writers:
        fitq_encode.created_or_resumed(writer, path)
        file_done = fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX)
        out = os.open(path, os.O_WRONLY)
        with open(path + fitq_encode.DONE_SUFFIX, "a") as log:
            for name, record in writer.tensors.items():
                if record["kind"] == "signs" and name not in file_done:
                    digest = writer.write_parts(out, name, {"bits": fitq_encode.sign_bits(name, record["n"]).tobytes()})
                    log.write(json.dumps({"name": name, "sha256": digest}) + "\n")
        os.close(out)
        done[path] = fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX)
        check_finished(writer, path, done[path], finished, arguments.plan, experts)
    os.makedirs(arguments.out + LAYER_CACHE_SUFFIX, exist_ok=True)
    context = multiprocessing.get_context("fork")
    failed = []
    # the layers' experts in order (those some file lacks); each worker takes a call's experts from one layer, its
    # rows loaded on a change
    items = [(layer, expert) for layer in layers for expert in experts
             if any(pending(done, layer, [expert], kind) for kind in fitq_encode.KINDS
                    if (layer, kind) in arguments.plan)]
    print(f"{len(items)} experts to encode in layers {layers[0]}-{layers[-1]}", flush=True)
    devices = [int(device) for device in arguments.devices.split(",")]
    counter, lock = context.Value("l", 0, lock=False), context.Lock()
    # per card and kind: the calls' seconds and matrices so far (--deadline's projection); per worker: its drained time
    timing = context.Array("d", (max(devices) + 1) * len(fitq_encode.KINDS) * 2, lock=False)
    drained = context.Array("d", [math.nan] * len(devices), lock=False)  # NaN: the worker did not drain
    workers = [context.Process(target=work, args=(device, arguments, items, counter, lock, writers, done, timing,
                                                  drained, number)) for number, device in enumerate(devices)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    failed += [worker.exitcode for worker in workers if worker.exitcode]
    if arguments.deadline:
        unused = [max(seconds, 0.0) for seconds in drained if not math.isnan(seconds)]
        print(f"drain: {len(unused)} of {len(workers)} workers drained, {sum(unused):.0f} worker-seconds before the "
              f"deadline left unused (the longest {max(unused, default=0):.0f} s)", flush=True)
    missing = {path: sorted(set(writer.tensors) - set(fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX)))
               for writer, path in writers}
    if failed or any(missing.values()):
        print(f"not finished: {sum(map(len, missing.values()))} records left" +
              (f", worker exits {failed}" if failed else ""))
        return 1
    for writer, path in writers:
        writer.finish(fitq_encode.done_records(path + fitq_encode.DONE_SUFFIX))
        print(f"{path}: finished, {len(writer.tensors)} records, {writer.file_bytes} bytes")
    shutil.rmtree(arguments.out + LAYER_CACHE_SUFFIX)
    return 0


if __name__ == "__main__":
    sys.exit(main())
