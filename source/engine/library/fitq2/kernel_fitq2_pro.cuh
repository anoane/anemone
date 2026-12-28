/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * kernel_fitq2_pro.cuh: the PRO's short steps over whole matrices. The module includes kernel_fitq2_chunk.cuh
 * first. The ordinary launches are operands, gate and up, down. No block waits on another block in its grid. A step
 * by jobs reads an expert's matrices once for its rows: tables and rows, a chunk's gate and up, its down, the sums.
 *
 * The places here are the row's route slots. A warp takes one activation block and one cell of weights. A
 * block of warps leaves its part of 128 outputs in scratch. The last writer of a gate and up block makes the
 * operand of down there. The last writer of a row's down block combines its routes in slot order.
 */
#ifndef KERNEL_FITQ2_PRO_CUH
#define KERNEL_FITQ2_PRO_CUH
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == FITQ2_PRO_ARCHITECTURE

#define FITQ2_PRO_THREADS (FITQ2_PRO_WARPS * FITQ2_WARP)
#define FITQ2_PRO_INNER ((uint32_t)FITQ2_DOWN_INPUTS)
#define FITQ2_PRO_INPUT_BLOCKS (FITQ2_MOE_HIDDEN / FITQ2_BLOCK)
#define FITQ2_PRO_INNER_BLOCKS (FITQ2_PRO_INNER / FITQ2_BLOCK)
#define FITQ2_PRO_GATE_PARTS FITQ2_PRO_SPLITS(FITQ2_PRO_INPUT_BLOCKS)
#define FITQ2_PRO_DOWN_PARTS FITQ2_PRO_SPLITS(FITQ2_PRO_INNER_BLOCKS)
/* One uint32 or int64 per slot, part and output. Counts follow the last slot. Both grids return the scratch to zero. */
#define FITQ2_PRO_COUNTS                                            \
	(FITQ2_PRO_ROWS * FITQ2_MOE_ROUTES * FITQ2_PRO_GATE_PARTS * \
	 FITQ2_MOE_HIDDEN)
static_assert(FITQ2_PRO_COUNTS + FITQ2_PRO_ROWS * FITQ2_MOE_ROUTES *
					 FITQ2_PRO_INPUT_BLOCKS <=
		      FITQ2_MOE_SCRATCH_PLACES * FITQ2_MOE_HIDDEN,
	      "the scratch holds the parts and their counts");
static_assert(FITQ2_PRO_DOWN_PARTS <= FITQ2_PRO_GATE_PARTS &&
		      FITQ2_MOE_PROJECTIONS * FITQ2_PRO_INNER <=
			      FITQ2_MOE_HIDDEN,
	      "one stride holds either product");
static_assert(FITQ2_PRO_INNER_BLOCKS <= FITQ2_WARP &&
		      FITQ2_MOE_ROUTES <= FITQ2_PRO_WARPS,
	      "one warp for the unit, one per route for the sum");

/* A step's rows, an activation block a warp, in the blocks behind the one that makes the tables */
__device__ __forceinline__ void
fitq2_pro_row_values(const struct fitq2_moe_record &record,
		     const struct fitq2_workspace &w, unsigned char *arena)
{
	const uint32_t task =
		(blockIdx.x - 1u) * FITQ2_PRO_WARPS + threadIdx.x / FITQ2_WARP;
	if (task < record.row_count * FITQ2_PRO_INPUT_BLOCKS)
		fitq2_row_block(record, w, arena, task / FITQ2_PRO_INPUT_BLOCKS,
				task % FITQ2_PRO_INPUT_BLOCKS);
}

/* The tables of a step by jobs: a tile a job, whose pairs lie behind those of the jobs before it */
#define FITQ2_PRO_JOB_WARPS 2u
static_assert(FITQ2_PRO_ROWS *FITQ2_MOE_ROUTES <=
			      FITQ2_PRO_JOB_WARPS * FITQ2_WARP &&
		      FITQ2_PRO_JOB_WARPS <= FITQ2_PRO_WARPS,
	      "a thread a job, in two warps");
extern "C" __global__ void __launch_bounds__(FITQ2_PRO_THREADS)
	fitq2_pro_job_operands(struct fitq2_moe_record record,
			       unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	if (blockIdx.x != 0) {
		fitq2_pro_row_values(record, w, arena);
		return;
	}
	__shared__ uint32_t first_warp;
	const struct expert_job_record *const jobs =
		(const struct expert_job_record *)(arena + record.jobs_offset);
	const uint32_t index = threadIdx.x, lane = index % FITQ2_WARP,
		       count = index < record.tile_count ?
				       jobs[index].row_count :
				       0u;
	uint32_t end = count;
#pragma unroll
	for (uint32_t gap = 1u; gap < FITQ2_WARP; gap += gap) {
		const uint32_t before =
			__shfl_up_sync(FITQ2_WARP_LANES, end, gap);
		end += lane >= gap ? before : 0u;
	}
	if (index == FITQ2_WARP - 1u)
		first_warp = end;
	if (index < record.tile_count)
		w.routes[index].place = FITQ2_MOE_NO_PLACE;
	__syncthreads();
	if (index >= record.tile_count)
		return;
	w.tiles[index] = {};
	if (count == 0)
		return;
	const struct expert_job_record &job = jobs[index];
	const uint32_t first =
		end - count + (index >= FITQ2_WARP ? first_warp : 0u);
	w.tiles[index] = { job.gate_offset, job.up_offset, job.down_offset,
			   first, count };
	for (uint32_t at = 0; at < count; at++)
		w.pairs[first + at] = { job.pair_index[at],
					job.route_weight[at] };
}

/* The rows of a step by jobs, 128 values a block. A warp a slot turns its products back; the first one adds them in the
 * slots' order, as fitq2_pro_down does. */
extern "C" __global__ void __launch_bounds__(FITQ2_MOE_ROUTES *FITQ2_WARP)
	fitq2_pro_job_sum(struct fitq2_moe_record record, unsigned char *arena)
{
	__shared__ float products[FITQ2_MOE_ROUTES][FITQ2_BLOCK];
	__shared__ float weights[FITQ2_MOE_ROUTES];
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const uint32_t slot = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       own = lane * FITQ2_LANE_VALUES,
		       first = blockIdx.x * FITQ2_BLOCK + own;
	const struct fitq2_route route =
		w.routes[blockIdx.y * FITQ2_MOE_ROUTES + slot];
	const bool is_routed = route.place != FITQ2_MOE_NO_PLACE;
	const float4 stored =
		is_routed ? ((const float4 *)
				     w.down_outputs)[((uint64_t)route.place *
							      FITQ2_MOE_HIDDEN +
						      first) /
						     FITQ2_LANE_VALUES] :
			    float4{};
	float values[FITQ2_LANE_VALUES] = { stored.x, stored.y, stored.z,
					    stored.w };
	if (is_routed) {
		uint32_t signs[FITQ2_LANE_VALUES];
		fitq2_lane_signs(arena + route.signs_offset, first, signs);
		fitq2_warp_transform(values);
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			values[at] = fitq2_signed(values[at], signs[at]);
	}
	if (lane == 0)
		weights[slot] = is_routed ? route.route_weight : 0.0f;
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		products[slot][own + at] = values[at];
	__syncthreads();
	if (slot != 0)
		return;
	float sums[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (uint32_t which = 0; which < FITQ2_MOE_ROUTES; which++)
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			sums[at] = fitq2_row_sum(sums[at],
						 products[which][own + at],
						 weights[which]);
	fitq2_row_put(record, arena,
		      (uint64_t)blockIdx.y * FITQ2_MOE_HIDDEN + first, sums);
}

extern "C" __global__ void __launch_bounds__(FITQ2_PRO_THREADS)
	fitq2_pro_operands(struct fitq2_moe_record record, unsigned char *arena)
{
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	if (blockIdx.x != 0) {
		fitq2_pro_row_values(record, w, arena);
		return;
	}
	static_assert(FITQ2_PRO_ROWS * FITQ2_MOE_ROUTES <= FITQ2_PRO_THREADS,
		      "one thread per job");
	const uint32_t index = threadIdx.x;
	if (index < record.tile_count)
		w.routes[index].place = FITQ2_MOE_NO_PLACE;
	__syncthreads();
	if (index >= record.tile_count)
		return;
	const struct expert_job_record &job =
		((const struct expert_job_record *)(arena +
						    record.jobs_offset))[index];
	if (job.row_count == 0)
		return;
	const struct fitq2_matrix gate = fitq2_matrix_of(job.gate_offset,
							 FITQ2_MOE_HIDDEN,
							 FITQ2_PRO_INNER),
				  up = fitq2_matrix_of(job.up_offset,
						       FITQ2_MOE_HIDDEN,
						       FITQ2_PRO_INNER),
				  down = fitq2_matrix_of(job.down_offset,
							 FITQ2_PRO_INNER,
							 FITQ2_MOE_HIDDEN);
	for (uint32_t at = 0; at < job.row_count; at++) {
		const uint32_t slot = job.pair_index[at];
		LINEAR_DEVICE_CHECK(slot < record.tile_count);
		w.tiles[slot] = { job.gate_offset, job.up_offset,
				  job.down_offset, slot, 1u };
		w.places[slot] = { gate.output_signs, up.output_signs,
				   down.input_signs, 1u,
				   slot / FITQ2_MOE_ROUTES };
		w.routes[slot] = { down.output_signs, job.route_weight[at],
				   slot };
	}
}

/* The chunk's word reader and decoder. Here one warp takes all the segments. A single input row uses the first
 * column of each multiply, so lane group g writes the outputs of tile g from its first lane. */
template <uint32_t code, typename whole>
__device__ __forceinline__ void
fitq2_pro_cell(const uint32_t *matrix, uint32_t cell, const int8_t *input,
	       int32_t *out)
{
	using of = fitq2_chunk_code<code>;
	static_assert(sizeof(whole) == sizeof(int64_t) ||
			      (!fitq2_chunk_sum_is_wide<code, true> &&
			       !fitq2_chunk_sum_is_wide<code, false>),
		      "both sums fit");
	const uint32_t lane = threadIdx.x % FITQ2_WARP,
		       tile = lane / FITQ2_LANE_TILES,
		       column = lane % FITQ2_LANE_TILES;
	const uint32_t *const words =
		matrix +
		cell * FITQ2_CELL_TILES * FITQ2_CELL_TILES * of::tile_words +
		lane * FITQ2_LANE_WORDS;
#pragma unroll
	for (uint32_t part = 0; part < of::segments; part++) {
		struct fitq2_segment<code> segment;
		segment.ask(words, part);
		uint32_t sums[of::pairs][FITQ2_SUMS] = {};
#pragma unroll
		for (uint32_t half = 0; half < FITQ2_TILES_A_LANE; half++) {
			const uint4 x =
				((const uint4 *)input)[half * FITQ2_LANE_TILES +
						       column];
			uint32_t factors[of::tile_factors];
			fitq2_segment_factors<code>(
				factors, segment.words[half],
				segment.before[half],
				std::make_index_sequence<of::tile_factors>{});
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs; pair++) {
				fitq2_multiply(
					sums[pair],
					factors + pair * FITQ2_FACTOR_WORDS,
					x.x, x.y);
				fitq2_multiply(
					sums[pair],
					factors + (of::pairs + pair) *
							  FITQ2_FACTOR_WORDS,
					x.z, x.w);
			}
		}
		if (column == 0) {
#pragma unroll
			for (uint32_t pair = 0; pair < of::pairs; pair++) {
				const uint32_t at =
					tile * FITQ2_TILE +
					(part * of::pairs + pair) * FITQ2_PAIR;
				out[at] = (int32_t)sums[pair][FITQ2_X];
				out[at + 1u] = (int32_t)sums[pair][FITQ2_Z];
			}
		}
	}
}

__device__ __forceinline__ float fitq2_pro_unit(const float *steps)
{
	const uint32_t lane = threadIdx.x % FITQ2_WARP;
	const float step = lane < FITQ2_PRO_INNER_BLOCKS ? steps[lane] : 0.0f;
	return fitq2_unit(__uint_as_float(
		__reduce_max_sync(FITQ2_WARP_LANES, __float_as_uint(step))));
}

/* The last contributor reads each part once and clears it. Integer addition may wrap before the final sum. */
template <uint32_t parts, typename whole>
__device__ __forceinline__ void
fitq2_pro_finish(whole *from, const float *scales, float unit,
		 float (&values)[FITQ2_LANE_VALUES])
{
	whole sums[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (uint32_t part = 0; part < parts; part++) {
		if constexpr (sizeof(whole) == sizeof(int64_t)) {
			whole *const source = from + part * FITQ2_MOE_HIDDEN;
#pragma unroll
			for (uint32_t at = 0; at < FITQ2_LANE_VALUES;
			     at += FITQ2_PAIR) {
				longlong2 held;
				asm volatile(
					"ld.relaxed.gpu.global.v2.u64 {%0,%1},[%2];"
					: "=l"(held.x), "=l"(held.y)
					: "l"(source + at)
					: "memory");
				sums[at] += held.x;
				sums[at + 1u] += held.y;
				*(longlong2 *)(source + at) = {};
			}
		} else {
			uint4 *const source =
				(uint4 *)(from + part * FITQ2_MOE_HIDDEN);
			uint4 stored;
			asm volatile(
				"ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3},[%4];"
				: "=r"(stored.x), "=r"(stored.y),
				  "=r"(stored.z), "=r"(stored.w)
				: "l"(source)
				: "memory");
			sums[FITQ2_X] += stored.x;
			sums[FITQ2_Y] += stored.y;
			sums[FITQ2_Z] += stored.z;
			sums[FITQ2_W] += stored.w;
			*source = {};
		}
	}
#pragma unroll
	for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
		if constexpr (sizeof(whole) == sizeof(int64_t))
			values[at] =
				fitq2_wide_output(sums[at], unit, scales[at]);
		else
			values[at] = fitq2_output((int32_t)sums[at], unit,
						  scales[at]);
}

template <typename whole>
__device__ __forceinline__ void
fitq2_pro_activate(const struct fitq2_moe_record &record,
		   const struct fitq2_workspace &w, unsigned char *arena,
		   whole *scratch, uint32_t slot, uint32_t block)
{
	const struct fitq2_place place = w.places[slot];
	const uint32_t first =
		block * FITQ2_BLOCK + threadIdx.x * FITQ2_LANE_VALUES;
	whole *const from = scratch +
			    slot * FITQ2_PRO_GATE_PARTS * FITQ2_MOE_HIDDEN +
			    first;
	float gate[FITQ2_LANE_VALUES], up[FITQ2_LANE_VALUES];
	fitq2_pro_finish<FITQ2_PRO_GATE_PARTS>(
		from,
		(const float *)(arena + place.gate_signs_offset) -
			FITQ2_PRO_INNER + first,
		record.step_floor, gate);
	fitq2_pro_finish<FITQ2_PRO_GATE_PARTS>(
		from + FITQ2_PRO_INNER,
		(const float *)(arena + place.up_signs_offset) -
			FITQ2_PRO_INNER + first,
		record.step_floor, up);
	fitq2_place_block(record, w, arena, place, slot, block, gate, up);
}

/* Transform the routes in parallel. Only their sum has an order. */
template <typename whole>
__device__ __forceinline__ void
fitq2_pro_combine(const struct fitq2_moe_record &record,
		  const struct fitq2_workspace &w, unsigned char *arena,
		  whole *scratch, uint32_t row, uint32_t block)
{
	__shared__ float contributions[FITQ2_MOE_ROUTES][FITQ2_BLOCK];
	__shared__ float weights[FITQ2_MOE_ROUTES];
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP,
		       first = block * FITQ2_BLOCK + lane * FITQ2_LANE_VALUES;
	if (warp < FITQ2_MOE_ROUTES) {
		const uint32_t slot = row * FITQ2_MOE_ROUTES + warp;
		const struct fitq2_route route = w.routes[slot];
		const bool active = route.place != FITQ2_MOE_NO_PLACE;
		if (lane == 0)
			weights[warp] = active ? route.route_weight : 0.0f;
		float values[FITQ2_LANE_VALUES] = {};
		if (active) {
			const float unit = fitq2_pro_unit(
				w.place_steps + slot * FITQ2_PRO_INNER_BLOCKS);
			fitq2_pro_finish<FITQ2_PRO_DOWN_PARTS>(
				scratch +
					slot * FITQ2_PRO_DOWN_PARTS *
						FITQ2_MOE_HIDDEN +
					first,
				(const float *)(arena + route.signs_offset) -
					FITQ2_MOE_HIDDEN + first,
				unit, values);
			uint32_t signs[FITQ2_LANE_VALUES];
			fitq2_lane_signs(arena + route.signs_offset, first,
					 signs);
			fitq2_warp_transform(values);
#pragma unroll
			for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
				values[at] =
					fitq2_signed(values[at], signs[at]);
		}
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			contributions[warp][lane * FITQ2_LANE_VALUES + at] =
				values[at];
	}
	__syncthreads();
	if (warp != 0)
		return;
	float sums[FITQ2_LANE_VALUES] = {};
#pragma unroll
	for (uint32_t which = 0; which < FITQ2_MOE_ROUTES; which++)
#pragma unroll
		for (uint32_t at = 0; at < FITQ2_LANE_VALUES; at++)
			sums[at] = fitq2_row_sum(
				sums[at],
				contributions[which]
					     [lane * FITQ2_LANE_VALUES + at],
				weights[which]);
	fitq2_row_put(record, arena, (uint64_t)row * FITQ2_MOE_HIDDEN + first,
		      sums);
}

template <bool down, typename whole, uint32_t mask>
__device__ __forceinline__ void
fitq2_pro_product(const struct fitq2_moe_record &record, unsigned char *arena)
{
	constexpr uint32_t inputs = down ? FITQ2_PRO_INNER_BLOCKS :
					   FITQ2_PRO_INPUT_BLOCKS,
			   outputs = down ? FITQ2_PRO_INPUT_BLOCKS :
					    FITQ2_PRO_INNER_BLOCKS,
			   parts = FITQ2_PRO_SPLITS(inputs),
			   contributors =
				   parts * (down ? FITQ2_MOE_ROUTES :
						   FITQ2_MOE_PROJECTIONS);
	const uint32_t warp = threadIdx.x / FITQ2_WARP,
		       lane = threadIdx.x % FITQ2_WARP, slot = blockIdx.y,
		       row = slot / FITQ2_MOE_ROUTES, part = blockIdx.x % parts,
		       block = blockIdx.x / parts % outputs,
		       projection = blockIdx.x / (parts * outputs),
		       input = part * FITQ2_PRO_WARPS + warp;
	const struct fitq2_workspace w = fitq2_workspace_of(record, arena);
	const bool active = w.routes[slot].place != FITQ2_MOE_NO_PLACE;
	if (!down && !active)
		return;
	__shared__ int32_t sums[FITQ2_PRO_WARPS][FITQ2_BLOCK];
	__shared__ int32_t quanta[FITQ2_PRO_WARPS], biases[FITQ2_PRO_WARPS];
	__shared__ bool last;
	whole *const scratch = (whole *)(arena + record.scratch_offset);
	if (active) {
		if (input < inputs) {
			const struct wide_expert_tile tile = w.tiles[slot];
			const uint64_t entry = down ? tile.down_offset :
					       projection == 0 ?
						      tile.gate_offset :
						      tile.up_offset;
			const uint32_t *const matrix =
				(const uint32_t *)(arena +
						   EXPERT_SCALE_MATRIX_OFFSET(
							   entry));
			const uint32_t start = (down ? slot : row) * inputs;
			const int8_t *const codes =
				(down ? w.place_codes : w.row_codes) +
				(start + input) * FITQ2_BLOCK;
			const float *const steps =
				(down ? w.place_steps : w.row_steps) + start;
			const float unit = down ? fitq2_pro_unit(steps) :
						  record.step_floor;
			int32_t centre = 0;
#define FITQ2_PRO_CASE(which)                                                \
	case which:                                                          \
		if constexpr ((mask & (1u << which)) != 0) {                 \
			fitq2_pro_cell<which, whole>(matrix,                 \
						     block * inputs + input, \
						     codes, sums[warp]);     \
			centre = fitq2_chunk_code<which>::centre_x2;         \
		} else                                                       \
			__trap();                                            \
		break;
			switch (EXPERT_SCALE_ENTRY_CODE(entry)) {
				FITQ2_PRO_CASE(FITQ2_FQ0P5)
				FITQ2_PRO_CASE(FITQ2_FQ0P75)
				FITQ2_PRO_CASE(FITQ2_FQ1)
				FITQ2_PRO_CASE(FITQ2_FQ1P25)
				FITQ2_PRO_CASE(FITQ2_FQ1P5)
				FITQ2_PRO_CASE(FITQ2_FQ1P75)
				FITQ2_PRO_CASE(FITQ2_FQ2)
				FITQ2_PRO_CASE(FITQ2_FQ2P5)
				FITQ2_PRO_CASE(FITQ2_FQ3)
				FITQ2_PRO_CASE(FITQ2_FQ3P5)
				FITQ2_PRO_CASE(FITQ2_FQ4)
				FITQ2_PRO_CASE(FITQ2_FQ4P5)
				FITQ2_PRO_CASE(FITQ2_FQ5)
				FITQ2_PRO_CASE(FITQ2_FQ5P5)
				FITQ2_PRO_CASE(FITQ2_FQ6)
				FITQ2_PRO_CASE(FITQ2_PLAIN_CODE)
			default:
				__trap();
			}
#undef FITQ2_PRO_CASE
			if (lane == 0) {
				quanta[warp] =
					fitq2_quantum(steps[input], unit);
				biases[warp] =
					centre *
					(down ? w.place_sums :
						w.row_sums)[start + input];
			}
		}
		__syncthreads();
		if (threadIdx.x < FITQ2_BLOCK) {
			whole total = 0;
#pragma unroll
			for (uint32_t at = 0; at < FITQ2_PRO_WARPS; at++) {
				if (part * FITQ2_PRO_WARPS + at < inputs) {
					const int32_t twice_block =
						FITQ2_TWICE *
							sums[at][threadIdx.x] -
						biases[at];
					if constexpr (sizeof(whole) ==
						      sizeof(int64_t))
						total += (int64_t)quanta[at] *
							 twice_block;
					else
						total = fitq2_sum_add(
							total, quanta[at],
							twice_block);
				}
			}
			scratch[(slot * parts + part) * FITQ2_MOE_HIDDEN +
				(projection * outputs + block) * FITQ2_BLOCK +
				threadIdx.x] = total;
		}
	}
	/* Each increment publishes the block's writes and acquires the previous increment. Even an empty down slot
	 * counts, so the last writer also handles an empty row. The next grid starts only after all counters clear. */
	__syncthreads();
	if (threadIdx.x == 0) {
		uint32_t *const count =
			(uint32_t *)(scratch + FITQ2_PRO_COUNTS) +
			(down ? row : slot) * outputs + block;
		uint32_t before;
		asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;"
			     : "=r"(before)
			     : "l"(count)
			     : "memory");
		last = before + 1u == contributors;
		if (last)
			*count = 0;
	}
	__syncthreads();
	if (last) {
		if constexpr (down)
			fitq2_pro_combine(record, w, arena, scratch, row,
					  block);
		else if (warp == 0)
			fitq2_pro_activate(record, w, arena, scratch, slot,
					   block);
	}
}

#define FITQ2_PRO_PRODUCT(name, down, whole, mask, blocks)                 \
	extern "C" __global__ void __launch_bounds__(FITQ2_PRO_THREADS,    \
						     blocks)               \
		name(struct fitq2_moe_record record, unsigned char *arena) \
	{                                                                  \
		fitq2_pro_product<down, whole, mask>(record, arena);       \
	}
extern "C" __global__ void __launch_bounds__(FITQ2_PRO_THREADS)
	fitq2_pro_gate_up(struct fitq2_moe_record record, unsigned char *arena)
{
	fitq2_pro_product<false, uint32_t, FITQ2_PRO_MIDDLE>(record, arena);
}
extern "C" __global__ void __launch_bounds__(FITQ2_PRO_THREADS)
	fitq2_pro_down(struct fitq2_moe_record record, unsigned char *arena)
{
	fitq2_pro_product<true, uint32_t, FITQ2_PRO_MIDDLE>(record, arena);
}
FITQ2_PRO_PRODUCT(fitq2_pro_gate_up_low, false, uint32_t, FITQ2_PRO_LOW,
		  FITQ2_THREE_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_down_low, true, uint32_t, FITQ2_PRO_LOW,
		  FITQ2_THREE_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_gate_up_narrow, false, uint32_t, FITQ2_PRO_NARROW,
		  FITQ2_TWO_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_down_narrow, true, uint32_t, FITQ2_PRO_NARROW,
		  FITQ2_TWO_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_gate_up_wide, false, int64_t, FITQ2_PRO_WIDE,
		  FITQ2_TWO_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_down_wide, true, int64_t, FITQ2_PRO_WIDE,
		  FITQ2_TWO_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_gate_up_every, false, int64_t, FITQ2_PRO_EVERY,
		  FITQ2_TWO_BLOCKS)
FITQ2_PRO_PRODUCT(fitq2_pro_down_every, true, int64_t, FITQ2_PRO_EVERY,
		  FITQ2_TWO_BLOCKS)
#endif
#endif
