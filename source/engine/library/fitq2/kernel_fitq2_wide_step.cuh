/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_wide_step.cuh: the products of a wide step (fitq2_chunk_records.h) of a FITQ 2.0 layer's routed experts:
 * more rows than a step's own launches take and fewer than a chunk is made for, over a tensor split's slices. Record,
 * tiles, operands and combine are a chunk's (kernel_fitq2_chunk.cuh), and so is every bit.
 *
 * Contract:
 *   - Most tiles of so few rows have one pair, the others few. A block takes one tile and by its pairs one of two
 *     products: one pair the step's products of digits (kernel_fitq2_rows.cuh), a digit a lane, with no column idle;
 *     more pairs the chunk's of bytes, eight rows a run, a warp for 64 outputs, no code staged.
 *   - fitq2_wide_step_gate_up_<set>, grid [FITQ2_WIDE_STEP_PARTS x slice / 128][tile_count]: a block has 128 outputs of
 *     gate and of up over one part of the inputs, and leaves its sums in the step's scratch. The part that comes last
 *     adds them, makes the activation and leaves zeros. A tile of one pair takes both parts in its first blocks.
 *   - fitq2_wide_step_down_<set>, grid [hidden / 256][tile_count]: two rows of cells a block, of one pair eight.
 *   - The sums of these codes stay inside int32, the parts' together too.
 *   - For class 80 alone.
 */
#ifndef KERNEL_FITQ2_WIDE_STEP_CUH
#define KERNEL_FITQ2_WIDE_STEP_CUH

#include "engine/library/fitq2/kernel_fitq2_chunk.cuh"
#include "engine/library/fitq2/kernel_fitq2_rows.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_ROWS_ARCHITECTURE

#define FITQ2_WIDE_STEP_WARPS (FITQ2_WIDE_STEP_THREADS / FITQ2_WARP)
#define FITQ2_WIDE_STEP_INPUTS (FITQ2_MOE_HIDDEN / FITQ2_BLOCK)
#define FITQ2_WIDE_STEP_OUTPUTS \
	(FITQ2_MOE_SCRATCH_PLACES * FITQ2_WIDE_STEP_MOST_BLOCKS)
/* blocks a multiprocessor */
#define FITQ2_WIDE_STEP_GATE_RESIDENT 3
#define FITQ2_WIDE_STEP_DOWN_RESIDENT 2

/* By place and block of the slice: how many parts are there, and their sums */
struct fitq2_wide_step_scratch {
	uint32_t arrivals[FITQ2_WIDE_STEP_OUTPUTS];
	uint4 sums[FITQ2_WIDE_STEP_OUTPUTS][FITQ2_WIDE_STEP_PARTS]
		  [FITQ2_MOE_PROJECTIONS][FITQ2_WARP];
};
static_assert(sizeof(struct fitq2_wide_step_scratch) <=
		      FITQ2_MOE_SCRATCH_PLACES * FITQ2_MOE_HIDDEN *
			      sizeof(int64_t),
	      "the step's scratch has room for the parts");
/* A block's shared memory: of a tile of several pairs its run's, of a gate and up of one pair the warps' sums */
struct fitq2_wide_step_run {
	int32_t quanta[FITQ2_WIDE_STEP_INPUTS * FITQ2_GROUP_ROWS];
	int32_t sums[FITQ2_GROUP_ROWS];
	float units[FITQ2_GROUP_ROWS];
};
static_assert(
	sizeof(struct fitq2_wide_step_run) <= FITQ2_WIDE_STEP_SHARED_BYTES &&
		FITQ2_WIDE_STEP_THREADS *
				sizeof(struct fitq2_rows_sums<uint32_t>) <=
			FITQ2_WIDE_STEP_SHARED_BYTES,
	"the launch asks for either's");

/* Four outputs from their whole sums, before their transform */
__device__ __forceinline__ void
fitq2_wide_step_outputs(const uint32_t (&sums)[FITQ2_LANE_VALUES], float unit,
			const float *row_scales,
			float (&values)[FITQ2_LANE_VALUES])
{
	const float4 scale = *(const float4 *)row_scales;
	const float scales[] = { scale.x, scale.y, scale.z, scale.w };
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		values[at] = fitq2_output((int32_t)sums[at], unit, scales[at]);
}

/* A tile's matrices */
struct fitq2_wide_step_expert {
	struct fitq2_matrix gate, up, down;
};
__device__ __forceinline__ struct fitq2_wide_step_expert
fitq2_wide_step_expert_of(const struct wide_expert_tile &tile, uint32_t inner)
{
	return { fitq2_matrix_of(tile.gate_offset, FITQ2_MOE_HIDDEN, inner),
		 fitq2_matrix_of(tile.up_offset, FITQ2_MOE_HIDDEN, inner),
		 fitq2_matrix_of(tile.down_offset, inner, FITQ2_MOE_HIDDEN) };
}

/* The activation of block `block` of a place's 128 outputs of gate and of up, whose whole sums the calling warp has:
 * down's operand (fitq2_place_block) */
__device__ __forceinline__ void fitq2_wide_step_activate(
	const struct fitq2_moe_record &record, const struct fitq2_workspace &w,
	const unsigned char *arena, const struct fitq2_wide_step_expert &expert,
	uint32_t place, uint32_t block,
	const uint32_t (&gate_sums)[FITQ2_LANE_VALUES],
	const uint32_t (&up_sums)[FITQ2_LANE_VALUES])
{
	const uint32_t at = block * FITQ2_BLOCK +
			    threadIdx.x % FITQ2_WARP * FITQ2_LANE_VALUES;
	float gate[FITQ2_LANE_VALUES], up[FITQ2_LANE_VALUES];
	fitq2_wide_step_outputs(
		gate_sums, record.step_floor,
		(const float *)(arena + expert.gate.row_scales) + at, gate);
	fitq2_wide_step_outputs(
		up_sums, record.step_floor,
		(const float *)(arena + expert.up.row_scales) + at, up);
	const struct fitq2_place signs = { expert.gate.output_signs,
					   expert.up.output_signs,
					   expert.down.input_signs, 1u, 0u };
	fitq2_place_block(record, w, arena, signs, place, block, gate, up);
}

/* ---- a tile of one pair ---- */

/* An operand row: a row's of the call, or a place's */
struct fitq2_wide_step_operand {
	const int8_t *codes;
	const float *steps;
	const int32_t *sums;
	uint32_t blocks;
	float unit;
};

/* The calling warp's sums of the outputs of row of cells `cells`, over every stride-th input block from `first` on */
template <uint32_t code, uint32_t stride>
__device__ __forceinline__ struct fitq2_rows_sums<uint32_t>
fitq2_wide_step_alone(const unsigned char *words,
		      const struct fitq2_wide_step_operand &operand,
		      uint32_t cells, uint32_t first)
{
	using form = fitq2_rows_code<code>;
	uint32_t even_factor, odd_factor;
	fitq2_rows_factors<true>(even_factor, odd_factor);
	uint32_t whole[FITQ2_TILE] = {}, halved[FITQ2_ROWS_HALF_TILE] = {},
		 bias = 0;
#pragma unroll 1
	for (uint32_t block = first; block < operand.blocks; block += stride) {
		const uint32_t quantum = (uint32_t)fitq2_quantum(
			operand.steps[block], operand.unit);
		const unsigned char *const cell =
			words +
			(cells * operand.blocks + block) * form::cell_bytes;
		bias += quantum * (uint32_t)operand.sums[block];
#pragma unroll
		for (uint32_t half = 0; half < FITQ2_HALVES; half++) {
			uint32_t fields[form::words];
			fitq2_rows_hold<code>(cell, half * form::words, fields);
			fitq2_rows_pairs<code, FITQ2_ROW_PAIRS>(
				fields,
				fitq2_rows_feed<true>(
					operand.codes + block * FITQ2_BLOCK,
					half),
				0, quantum * even_factor, quantum * odd_factor,
				whole);
		}
	}
	fitq2_rows_fold(whole, halved);
	return fitq2_rows_close<code>(halved, bias);
}

/* Gate, up and the activation: a projection has two warps, which share out its input blocks */
template <uint32_t code>
__device__ __forceinline__ void
fitq2_wide_step_gate_up_alone(const struct fitq2_moe_record &record,
			      const struct fitq2_workspace &w,
			      const struct wide_expert_tile &tile,
			      const unsigned char *arena, char *shared)
{
	constexpr uint32_t sharers =
		FITQ2_WIDE_STEP_WARPS / FITQ2_MOE_PROJECTIONS;
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       row = w.pairs[tile.first_pair].pair_index /
			     FITQ2_MOE_ROUTES;
	const struct fitq2_wide_step_expert expert =
		fitq2_wide_step_expert_of(tile, record.intermediate);
	const struct fitq2_wide_step_operand operand = {
		w.row_codes + row * FITQ2_MOE_HIDDEN,
		w.row_steps + row * FITQ2_WIDE_STEP_INPUTS,
		w.row_sums + row * FITQ2_WIDE_STEP_INPUTS,
		FITQ2_WIDE_STEP_INPUTS, record.step_floor
	};
	struct fitq2_rows_sums<uint32_t> *const sums =
		(struct fitq2_rows_sums<uint32_t> *)shared;
	sums[threadIdx.x] = fitq2_wide_step_alone<code, sharers>(
		arena + (warp < sharers ? expert.gate : expert.up).words,
		operand, blockIdx.x, warp % sharers);
	__syncthreads();
	if (warp != 0)
		return;
	struct fitq2_rows_sums<uint32_t> total[FITQ2_MOE_PROJECTIONS] = {};
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_WIDE_STEP_WARPS; at++)
		fitq2_rows_add(total[at / sharers],
			       sums[at * FITQ2_WARP + lane]);
	fitq2_wide_step_activate(record, w, arena, expert, tile.first_pair,
				 blockIdx.x, total[0].of, total[1].of);
}

/* Down: a block has FITQ2_CHUNK_HELD_CELLS rows of cells, its warps every fourth */
template <uint32_t code>
__device__ __forceinline__ void fitq2_wide_step_down_alone(
	const struct fitq2_moe_record &record, const struct fitq2_workspace &w,
	const struct wide_expert_tile &tile, const unsigned char *arena)
{
	const uint32_t place = tile.first_pair, lane = threadIdx.x % FITQ2_WARP,
		       blocks = record.intermediate / FITQ2_BLOCK;
	const struct fitq2_matrix down = fitq2_matrix_of(
		tile.down_offset, record.intermediate, FITQ2_MOE_HIDDEN);
	const float *const steps = w.place_steps + place * blocks;
	const uint32_t peak = lane < blocks ? __float_as_uint(steps[lane]) : 0u;
	const struct fitq2_wide_step_operand operand = {
		w.place_codes + place * record.intermediate, steps,
		w.place_sums + place * blocks, blocks,
		fitq2_unit(__uint_as_float(
			__reduce_max_sync(FITQ2_WARP_LANES, peak)))
	};
#pragma unroll 1
	for (uint32_t own = threadIdx.x / FITQ2_WARP;
	     own < FITQ2_CHUNK_HELD_CELLS; own += FITQ2_WIDE_STEP_WARPS) {
		const uint32_t cells = blockIdx.x * FITQ2_CHUNK_HELD_CELLS +
				       own,
			       at = cells * FITQ2_BLOCK +
				    lane * FITQ2_LANE_VALUES;
		const struct fitq2_rows_sums<uint32_t> sums =
			fitq2_wide_step_alone<code, 1u>(arena + down.words,
							operand, cells, 0);
		float values[FITQ2_LANE_VALUES];
		fitq2_wide_step_outputs(
			sums.of, operand.unit,
			(const float *)(arena + down.row_scales) + at, values);
		*(float4 *)(w.down_outputs + place * FITQ2_MOE_HIDDEN +
			    at) = { values[FITQ2_X], values[FITQ2_Y],
				    values[FITQ2_Z], values[FITQ2_W] };
	}
}

/* ---- a tile of several pairs ---- */

/* The rows of a run from pair `first` on through the calling warp's 64 outputs: gate's and up's over the block's part
 * of the inputs into the scratch, down's to their places. Lane 4 g + t has the segment of output tile g and of the
 * input tiles t and t + 4, and of the operand rows it reads row g, for the multiply's columns */
template <uint32_t code, bool is_gate_up>
__device__ __forceinline__ void
fitq2_wide_step_products(const struct fitq2_chunk_call &call, uint32_t first,
			 uint32_t count)
{
	using of = fitq2_chunk_code<code, FITQ2_NARROW_PAIRS>;
	static_assert(!fitq2_chunk_sum_is_wide<code, is_gate_up> &&
			      of::segments * FITQ2_MOE_PROJECTIONS ==
				      FITQ2_WIDE_STEP_WARPS &&
			      FITQ2_WIDE_STEP_DOWN_CELLS ==
				      FITQ2_MOE_PROJECTIONS,
		      "int32 sums; two warps for 128 outputs");
	const struct fitq2_moe_record &record = call.record;
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       warp = threadIdx.x / FITQ2_WARP,
		       segment = warp % of::segments,
		       half = warp / of::segments,
		       inner = record.intermediate / FITQ2_BLOCK,
		       part = is_gate_up ? blockIdx.x / inner : 0u,
		       cells = is_gate_up ?
				       blockIdx.x % inner :
				       blockIdx.x * FITQ2_WIDE_STEP_DOWN_CELLS +
					       half,
		       part_blocks = is_gate_up ?
					     FITQ2_WIDE_STEP_INPUTS /
						     FITQ2_WIDE_STEP_PARTS :
					     call.blocks,
		       tile = lane / FITQ2_LANE_TILES,
		       column = lane % FITQ2_LANE_TILES * FITQ2_COLUMNS;
	const struct fitq2_matrix matrix = fitq2_matrix_of(
		!is_gate_up ? call.tile.down_offset :
		half == 0   ? call.tile.gate_offset :
			      call.tile.up_offset,
		call.blocks * FITQ2_BLOCK,
		is_gate_up ? record.intermediate : FITQ2_MOE_HIDDEN);
	const unsigned char *const words = call.arena + matrix.words;
	const int8_t *const codes =
		(is_gate_up ? call.w.row_codes : call.w.place_codes) +
		(uint64_t)fitq2_chunk_operand<is_gate_up>(call.w, first, count,
							  tile) *
			call.blocks * FITQ2_BLOCK;
	uint32_t sums[of::pairs][FITQ2_SUMS] = {};
#pragma unroll 1
	for (uint32_t block = part * part_blocks;
	     block < (part + 1u) * part_blocks; block++) {
		const uint32_t *const cell =
			(const uint32_t
				 *)(words +
				    (cells * call.blocks + block) *
					    fitq2_rows_code<code>::cell_bytes) +
			lane * FITQ2_LANE_WORDS;
		const int2 twice =
			*(const int2 *)(call.quanta + block * FITQ2_GROUP_ROWS +
					column);
		const uint4 *const fed =
			(const uint4 *)(codes + block * FITQ2_BLOCK) +
			lane % FITQ2_LANE_TILES;
		struct fitq2_segment<code, FITQ2_NARROW_PAIRS> read;
		read.ask(cell, segment);
		uint32_t whole[of::pairs][FITQ2_SUMS] = {};
#pragma unroll
		for (uint32_t which = 0; which < FITQ2_TILES_A_LANE; which++) {
			const uint4 inputs = fed[which * FITQ2_LANE_TILES];
			uint32_t factors[of::tile_factors];
			fitq2_segment_factors<code, 0, FITQ2_NARROW_PAIRS>(
				factors, read.words[which], read.before[which],
				std::make_index_sequence<of::tile_factors>{});
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs; pair++) {
				fitq2_multiply(
					whole[pair],
					factors + pair * FITQ2_FACTOR_WORDS,
					inputs.x, inputs.y);
				fitq2_multiply(
					whole[pair],
					factors + (of::pairs + pair) *
							  FITQ2_FACTOR_WORDS,
					inputs.z, inputs.w);
			}
		}
#pragma unroll
		for (uint32_t pair = 0; pair < of::pairs; pair++)
#pragma unroll
			for (uint32_t at = 0; at < FITQ2_SUMS; at++)
				sums[pair][at] +=
					whole[pair][at] *
					(uint32_t)(at % FITQ2_COLUMNS == 0 ?
							   twice.x :
							   twice.y);
	}
	const uint32_t output =
		tile * FITQ2_TILE + segment * of::pairs * FITQ2_PAIR;
#pragma unroll
	for (uint32_t which = 0; which < FITQ2_COLUMNS; which++) {
		const uint32_t row = column + which;
		if (row >= count)
			continue;
		/* once an output: with the first part */
		const uint32_t centre =
			part == 0 ? (uint32_t)call.sums[row] * of::centre_x2 :
				    0u;
#pragma unroll
		for (uint32_t pair = 0; pair < of::pairs; pair += FITQ2_PAIR) {
			const uint32_t
				at = output + pair * FITQ2_PAIR,
				made[FITQ2_LANE_VALUES] = {
					sums[pair][which] - centre,
					sums[pair][FITQ2_COLUMNS + which] -
						centre,
					sums[pair + 1u][which] - centre,
					sums[pair + 1u][FITQ2_COLUMNS + which] -
						centre
				};
			if constexpr (is_gate_up) {
				((struct fitq2_wide_step_scratch
					  *)(call.arena +
					     record.scratch_offset))
					->sums[(first + row) * inner + cells]
					      [part][half]
					      [at / FITQ2_LANE_VALUES] = {
					made[FITQ2_X], made[FITQ2_Y],
					made[FITQ2_Z], made[FITQ2_W]
				};
			} else {
				float values[FITQ2_LANE_VALUES];
				fitq2_wide_step_outputs(
					made, call.units[row],
					(const float *)(call.arena +
							matrix.row_scales) +
						cells * FITQ2_BLOCK + at,
					values);
				*(float4 *)(call.w.down_outputs +
					    (uint64_t)(first + row) *
						    FITQ2_MOE_HIDDEN +
					    cells * FITQ2_BLOCK + at) = {
					values[FITQ2_X], values[FITQ2_Y],
					values[FITQ2_Z], values[FITQ2_W]
				};
			}
		}
	}
}

/* The run's rows of which this block has the part that comes last: a warp each */
__device__ __forceinline__ void
fitq2_wide_step_join(const struct fitq2_chunk_call &call, uint32_t first,
		     uint32_t count)
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       inner = call.record.intermediate / FITQ2_BLOCK,
		       block = blockIdx.x % inner;
	struct fitq2_wide_step_scratch *const scratch =
		(struct fitq2_wide_step_scratch *)(call.arena +
						   call.record.scratch_offset);
	const struct fitq2_wide_step_expert expert =
		fitq2_wide_step_expert_of(call.tile, call.record.intermediate);
#pragma unroll 1
	for (uint32_t row = threadIdx.x / FITQ2_WARP; row < count;
	     row += FITQ2_WIDE_STEP_WARPS) {
		const uint32_t at = (first + row) * inner + block;
		if (!fitq2_rows_last(scratch->arrivals + at,
				     FITQ2_WIDE_STEP_PARTS))
			continue;
		uint32_t total[FITQ2_MOE_PROJECTIONS][FITQ2_LANE_VALUES] = {};
#pragma unroll
		for (uint32_t index = 0;
		     index < FITQ2_MOE_PROJECTIONS * FITQ2_WIDE_STEP_PARTS;
		     index++) {
			const uint32_t projection =
				index / FITQ2_WIDE_STEP_PARTS;
			uint4 *const held =
				&scratch->sums[at][index % FITQ2_WIDE_STEP_PARTS]
					      [projection][lane];
			const uint4 sums = *held;
			total[projection][FITQ2_X] += sums.x;
			total[projection][FITQ2_Y] += sums.y;
			total[projection][FITQ2_Z] += sums.z;
			total[projection][FITQ2_W] += sums.w;
			*held = {};
		}
		fitq2_wide_step_activate(call.record, call.w, call.arena,
					 expert, first + row, block, total[0],
					 total[1]);
	}
}

/* ---- a launch ---- */

template <uint32_t code, bool is_gate_up>
__device__ __forceinline__ void fitq2_wide_step_tile(
	const struct fitq2_moe_record &record, const struct fitq2_workspace &w,
	const struct wide_expert_tile &tile, unsigned char *arena, char *shared)
{
	const uint32_t inner = record.intermediate / FITQ2_BLOCK;
	if (tile.pair_count == 1u) {
		if constexpr (is_gate_up) {
			if (blockIdx.x < inner)
				fitq2_wide_step_gate_up_alone<code>(
					record, w, tile, arena, shared);
		} else if (blockIdx.x <
			   FITQ2_WIDE_STEP_INPUTS / FITQ2_CHUNK_HELD_CELLS) {
			fitq2_wide_step_down_alone<code>(record, w, tile,
							 arena);
		}
		return;
	}
	struct fitq2_wide_step_run *const run =
		(struct fitq2_wide_step_run *)shared;
	const struct fitq2_chunk_call call = {
		record,	     w,
		arena,	     tile,
		nullptr,     { nullptr, nullptr },
		run->quanta, run->sums,
		run->units,  is_gate_up ? FITQ2_WIDE_STEP_INPUTS : inner
	};
#pragma unroll 1
	for (uint32_t done = 0; done < tile.pair_count;
	     done += FITQ2_GROUP_ROWS) {
		const uint32_t first = tile.first_pair + done,
			       left = tile.pair_count - done,
			       count = left < FITQ2_GROUP_ROWS ?
					       left :
					       FITQ2_GROUP_ROWS;
		fitq2_chunk_quanta<is_gate_up, false>(call, first, count);
		__syncthreads();
		fitq2_wide_step_products<code, is_gate_up>(call, first, count);
		__syncthreads();
		if constexpr (is_gate_up) {
			fitq2_wide_step_join(call, first, count);
			__syncthreads();
		}
	}
}

template <uint32_t lowest, bool is_gate_up>
__device__ __forceinline__ void
fitq2_wide_step_block(const struct fitq2_moe_record &record,
		      unsigned char *arena, char *shared)
{
	constexpr uint32_t middle = lowest + 1u, highest = middle + 1u;
	if (blockIdx.y >= record.tile_count)
		return;
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const struct wide_expert_tile tile = w.tiles[blockIdx.y];
	const uint32_t code = EXPERT_SCALE_ENTRY_CODE(
		is_gate_up ? tile.gate_offset : tile.down_offset);
	if (!fitq2_chunk_takes(record.codes, code, tile.pair_count))
		return;
	LINEAR_DEVICE_CHECK(record.row_count <= FITQ2_WIDE_STEP_MOST_ROWS &&
			    tile.pair_count <= record.row_count &&
			    tile.first_pair + tile.pair_count <=
				    w.place_count &&
			    record.scratch_offset != FITQ2_MOE_NOWHERE &&
			    (!is_gate_up ||
			     EXPERT_SCALE_ENTRY_CODE(tile.up_offset) == code));
	if (is_gate_up && blockIdx.x == 0)
		fitq2_chunk_routes(record, w, tile);
	if (code == lowest)
		fitq2_wide_step_tile<lowest, is_gate_up>(record, w, tile, arena,
							 shared);
	else if (code == middle)
		fitq2_wide_step_tile<middle, is_gate_up>(record, w, tile, arena,
							 shared);
	else if (code == highest)
		fitq2_wide_step_tile<highest, is_gate_up>(record, w, tile,
							  arena, shared);
}

#define FITQ2_WIDE_STEP_KERNEL(name, lowest, resident, is_gate_up)             \
	extern "C" __global__ void __launch_bounds__(FITQ2_WIDE_STEP_THREADS,  \
						     resident)                 \
		name(struct fitq2_moe_record record, unsigned char *arena)     \
	{                                                                      \
		extern __shared__ __align__(FITQ2_VALUES_BYTES) char shared[]; \
		fitq2_wide_step_block<lowest, is_gate_up>(record, arena,       \
							  shared);             \
	}
#define FITQ2_WIDE_STEP_KERNELS(name, lowest)                          \
	FITQ2_WIDE_STEP_KERNEL(fitq2_wide_step_gate_up_##name, lowest, \
			       FITQ2_WIDE_STEP_GATE_RESIDENT, true)    \
	FITQ2_WIDE_STEP_KERNEL(fitq2_wide_step_down_##name, lowest,    \
			       FITQ2_WIDE_STEP_DOWN_RESIDENT, false)
FITQ2_WIDE_STEP_SETS(FITQ2_WIDE_STEP_KERNELS)
#undef FITQ2_WIDE_STEP_KERNELS
#undef FITQ2_WIDE_STEP_KERNEL
#endif
#endif
