# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every shift of one in the engine's sources (.c, .h, .cu and the .cuh kernel headers), classified by what its amount
indexes, and every bit read of a right shift by a session-slot amount.

A server takes up to SERVING_SLOTS_MOST session slots, far above a 32- or 64-bit word, so no mask may be indexed by
session slot except the BATCH round tables, whose engine takes at most STEP_BATCH_MOST_SLOTS slots. Each shift
amount is classified below; a shift whose amount is not classified, a session-slot shift outside the BATCH sites, or a
bit read `(mask >> slot) & 1` by a session-slot amount anywhere (none exists) fails. Run from
the repository root. This lexical check reads the amount's text, not its type.
"""
from collections import Counter
from pathlib import Path
import re
import sys

LITERALS = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
SHIFT = re.compile(r'(?<![\w.])(?:1|1u|1U|1ul|1UL|1ull|1ULL|UINT32_C\(1\)|UINT64_C\(1\)|'
                   r'\((?:uint32_t|uint64_t|size_t)\)\s*1u?)\s*<<\s*(?:\((?:uint32_t|uint64_t)\)\s*)?\(?\s*'
                   r'([\w.\->\[\]]+)(\s*%\s*\w+_BITS(?:_PER_WORD)?\b)?')  # the amount through its integer cast, if any
# a bit read through a right shift: (mask >> amount) & 1
BIT_READ = re.compile(r'>>\s*\(?\s*([\w.\->\[\]]+)\s*\)?\s*\)?\s*&\s*(?:1|1u|1U|1ul|1UL|1ull|1ULL)\b')
# The amounts that index something other than a session slot, by kind.
KINDS = {
    'card': ('card', 'card_count', 'segment->card', 'hand_off->to_card', 'start->card', 'pause->card', 'first->card',
             'first->card_count', 'first->segments[member].card', 'PREFIX_CARDS',
             # an overlapped pipeline side's cards, [first_card, card_end) (step_pipeline.c's host copy mask)
             'first_card', 'card_end'),
    'rank or collective member': ('rank', 'ranks', 'group_ranks', 'members', 'source', 'arguments->rank', 'arguments->rank_count',
                                  'row->rank_count', 'stage->rank_count',
                                  # the four ranks whose shares a sum card adds, a warp lane each (ds41f_sum_card.cu)
                                  'DS41F_SUM_RANKS'),
    'storage copy': ('copy', 'copies', 'copies[miss]', 'context->copies', 'read->copy'),
    # a replica layout of one mount (replicas.c's stale receipts, a bit each): below REPLICA_LAYOUTS (3)
    'replica layout': ('layout',),
    # a /proc/vmstat counter the load stage reads (storage_autotune_load.c's vmstat_read, a bit each): below
    # AUTOTUNE_LOAD_VMSTAT_COUNTERS (5)
    'load stage page counter': ('counter',),
    'model layer or unit': ('layer', 'units[unit].layer_index', 'DS41F_DECODER_FIRST_LAYER'),
    'Engram table': ('table', 'step->blocks[index].table'),
    # a weight format's bit in the formats a layer's routed matrices hold (format_bit: below WEIGHT_FORMAT_COUNT, 9;
    # exl3_descriptor.c), and by name in the formats an option's default is moved for (MAP_FORMAT, ds41f_options.c)
    'weight format': ('weight_format', 'WEIGHT_FORMAT_'),
    # a routed tile's INT8 or BF16 form in the forms a codebook's step decodes (FORM, exl3_codebooks.c: below
    # EXL3_TC_FORMS, 4)
    'EXL3 tile form': ('EXL3_TC_FORM_',),
    # a schema object's keywords, a bit each (json_schema.c's enum: KEYWORD_COUNT, 11)
    'JSON Schema keyword': ('keyword', 'KEYWORD_TYPE', 'KEYWORD_PROPERTIES', 'KEYWORD_REQUIRED', 'KEYWORD_ADDITIONAL',
                            'KEYWORD_ITEMS', 'KEYWORD_LEAST_ITEMS', 'KEYWORD_MOST_ITEMS', 'KEYWORD_ENUM', 'KEYWORD_CONST',
                            'KEYWORD_ANY_OF', 'KEYWORD_REFERENCE'),
    'row of one step or block': ('row',),
    # TC_COMBINE_GROUP: a lane group's mask, 8 lanes of one warp (the down combine's tasks, kernel_exl3_tc_moe.cuh)
    'GPU lane or key of one warp': ('lane', 'key', 'held', 'TC_COMBINE_GROUP'),
    'bit count, word bit or table size': ('count', 'bits', 'bin', 'depth', 'index', 'chunk', 'remaining', 'slot_bits',
                                          'bucket_bits', 'draft_lookup_bucket_bits', 'decoder->available',
                                          'experts[slot]', 'first_kernel_of', 'kernel_place_of', 'wide_form',
                                          'HEAD_MMA_WIDE_THIN_FORM', 'BITS_PER_WORD', 'JPEG_WORD_BITS',
                                          'SAMPLER_WORD_BITS',
                                          'RESIZE_COEFFICIENT_BITS', 'HALF_BYTE_BITS', 'E2M1_SIGN_SHIFT',
                                          'E2M1_BFLOAT16_BIT',
                                          # the .cuh kernel headers' number formats (kernel_class_80.cuh,
                                          # kernel_mma_common.cuh): a field's or a fraction's bits
                                          'fraction_bits', 'magnitude_bit', 'is_bfloat16',
                                          'CLASS_80_BFLOAT16_FIELD_SHIFT',
                                          # a lane's not-finite marks: a bit for each output half's row of A, then
                                          # the column's (CLASS_80_COLUMN_MARK, kernel_class_80.cuh)
                                          'OUTPUT_HALVES',
                                          # an A4NX lane window's low bits, below its 32 (exl3_a4nx_lane_window and
                                          # exl3_a4nx_state, exl3_records.h)
                                          'kept', 'EXL3_A4NX_WINDOW_BITS',
                                          # an EXL3 width's bit in the widths a build decodes, a bit per bits_x2
                                          # (EXL3_WIDTH_BIT of EXL3_WIDTHS' rows, exl3_records.h)
                                          'bits_x2',
                                          # a float32's exponent field (the attention pool's FP4 records,
                                          # ds41f_attention_fp4.cuh)
                                          'FLOAT32_EXPONENT_SHIFT',
                                          # a FITQ ring's pad: its coarse stream's bits past the stream in the last
                                          # word, 1 to 31 (fitq_ring_pad_bits_zero, fitq_codes.c)
                                          'pad',
                                          # a marker_read state's phase field above its bytes read (ds41f_tool_calls.c)
                                          'MARKER_PHASE_SHIFT'),
}
# The image decoders' field widths and table indices and the experts' packed scale codes have local meanings. Keep generic
# names such as width, type and form scoped to their files. The lexical matcher includes the closing ] of the cache array.
FILE_SHIFTS = {
    # The per-extent availability mask is indexed by storage copy (STORAGE_MAXIMUM_COPIES).
    'source/engine/storage/load/tp_load.c': {'storage->copy_count', 'preferred'},
    # One bit per available read method. The method count sets the upper bound of the mask.
    'source/engine/engram/engram_autotune.c': {'method', 'STORAGE_FLIGHT_AIO', 'STORAGE_FLIGHT_METHODS'},
    # the looks' field in the word of a due line, a fixed width
    'source/engine/backend/call_watch.c': {'DUE_LOOKS_BITS'},
    # A pipeline's downloaded round table uses the drafting turn, below SHARED_STEP_MOST_USERS (4),
    # even when the row belongs to a session above slot 31.
    'source/engine/runtime/step/step.c': {'turn'},
    'source/engine/input/image/image_bitmap.c': {'GIF_MAX_BITS', 'width', 'frame->initial_bits'},
    # Huffman code lengths, magnitude categories, end-of-band runs, successive-approximation bits, table bits
    'source/engine/input/image/image_jpeg.c': {'JPEG_FAST_BITS', 'size', 'run', 'shift', 'decoder->successive_low'},
    'source/engine/input/image/image_vp8.c': {'vp8_bits'},
    'source/engine/input/image/image_vp8l.c': {'CACHE_MAX_SHIFT', 'CACHE_MAX_SHIFT]', 'cache_bits', 'BYTE_BITS', 'type'},
    # a form of packed scale codes (EXPERT_SCALE_*, 0 or 1: 1 << form lane groups share a word) and a code's bits
    'source/engine/library/block_scaled_linear/expert_scales.c': {'form', 'code_bits'},
    'source/engine/library/block_scaled_linear/kernel_expert_scales.cu': {'record->form', 'matrix.code_bits'},
    'source/engine/library/kernel_mma_common.cuh': {'LINEAR_SCALE_FORM', 'LINEAR_SCALE_CODE_BITS'},
    # the keys of one JSON object of a manifest, a bit each (members_of; the longest list, record_keys, has 16)
    'source/engine/formats/fitq/fitq2_container.c': {'name', 'KEY_', 'META_', 'ROOT_KEYS'},
    # FITQ 2.0: a bit for each code (enum fitq2_code, 15, and plain8's above them, FITQ2_CODES: 16 in all)
    'source/engine/library/fitq2/fitq2_chunk.c': {'code', 'FITQ2_CODES'},
    'source/engine/library/fitq2/fitq2_chunk_records.h': {'FITQ2_CODES', 'FITQ2_FQ2', 'FITQ2_FQ5'},
    'source/engine/library/fitq2/fitq2_step.c': {'code'},
    'source/engine/library/fitq2/fitq2_step_records.h': {'FITQ2_CODES', 'FITQ2_FQ0P75', 'FITQ2_FQ1P25', 'FITQ2_FQ1P5',
                                                         'FITQ2_FQ1P75', 'FITQ2_FQ4', 'FITQ2_FQ5'},
    'source/engine/library/fitq2/kernel_fitq2_chunk.cuh': {'code'},
    'source/engine/library/fitq2/kernel_fitq2_pro.cuh': {'which'},
    'source/models/deepseek_v41_flash/builder/ds41f_program_experts.c': {'ds41f_exl3_matrix_bits'},
    # a block's step in binades above its row's unit (FITQ2_ROW_SHIFT, 7, or FITQ2_NORMED_SHIFT, 8, at most)
    'source/engine/library/fitq2/fitq2_math.h': {'shift', 'FITQ2_ROW_SHIFT', 'FITQ2_NORMED_SHIFT'},
    # the lane a warp's lane trades with (FITQ2_LANE_FLIPS: 5); the binades every quantum of a row shares (8 at most);
    # the quads of a trellis step (1, 2 or 4)
    'source/engine/library/fitq2/kernel_fitq2_dense.cu': {'flip', 'shift'},
    'source/engine/library/fitq2/kernel_fitq2_moe.cuh': {'flip', 'shape.quads_shift'},
    # a pair's row in the thin step (pair / pick_count, below LINEAR_MAXIMUM_ROWS: 8) and an expert's place in its word
    # of 32 (expert - start, under THREADS_PER_WARP)
    'source/models/deepseek_v41_flash/moe/ds41f_router.cuh': {'pair', 'expert'},
    # a score of a thread's run (load * KEYS_PER_LOAD + key, SPAN_MOST_LOADS loads: 31 at most), and the ties' count above
    # the greater ones' in one sum (16)
    'source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu': {'load', 'SPAN_TIE_SHIFT'},
    # an expert's matrix, a bit each (gate, up, down: below DS41F_EXPERT_MATRICES, 3), and a code's bits
    'source/models/deepseek_v41_flash/plan/ds41f_packing.c': {'DS41F_EXPERT_MATRICES', 'place', 'EXPERT_SCALE_CODE_BITS'},
}
SESSION_SLOT = ('slot', 'session_slot', 'row->session_slot', 'owner')
# Only BATCH indexes the mask by session slot. Its session_capacity is bounded by STEP_BATCH_MOST_SLOTS.
BATCH_SITES = Counter({('source/engine/runtime/step/step_rounds.c', 'slot'): 1})
classified = {amount: kind for kind, amounts in KINDS.items() for amount in amounts}
problems, sites, session_sites = [], 0, Counter()
for directory in ('source', ):
    for path in sorted(Path(directory).rglob('*')):
        if path.suffix not in ('.c', '.h', '.cu', '.cuh'):
            continue
        clean = LITERALS.sub(lambda match: ''.join('\n' if c == '\n' else ' ' for c in match[0]), path.read_text())
        for match in SHIFT.finditer(clean):
            sites += 1
            amount, line = match[1], clean.count('\n', 0, match.start()) + 1
            if amount.isdigit() or re.fullmatch(r'\d+[uU]', amount) or match[2]:
                continue  # a constant, or the bit of a bitset word (index % its word's bits): any width
            if amount in SESSION_SLOT:
                session_sites[(str(path), amount)] += 1
            elif amount not in classified and amount not in FILE_SHIFTS.get(str(path), ()):
                problems.append(f'{path}:{line}: shift by {amount} is not classified')
        for match in BIT_READ.finditer(clean):
            if match[1] in SESSION_SLOT:
                problems.append(f'{path}:{clean.count(chr(10), 0, match.start()) + 1}: a bit read by session slot '
                                f'{match[1]} (a mask indexed by session slot)')
for site, count in sorted(session_sites.items()):
    if count > BATCH_SITES[site]:
        problems.append(f'{site[0]}: {count - BATCH_SITES[site]} session-slot shift(s) by {site[1]} outside BATCH')
for site, count in sorted(BATCH_SITES.items()):
    if session_sites[site] != count:
        problems.append(f'{site[0]}: the BATCH shift by {site[1]} is gone: update BATCH_SITES')
for problem in problems:
    print(problem)
print(f'slot width: {sites} shift sites, {sum(session_sites.values())} by session slot (BATCH only)')
sys.exit(bool(problems))
