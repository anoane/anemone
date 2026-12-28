/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_step.c: the fast launches of a FITQ 2.0 step (fitq2_step.h). */
#include "fitq2_step.h"

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/fitq2/fitq2_chunk.h"
#include "engine/library/prepare_checks.h"

bool fitq2_step_takes(const struct fitq2_moe_description *description,
		      uint32_t routes_per_row)
{
	return description->jobs.byte_count != 0 &&
	       description->scratch.byte_count != 0 &&
	       (uint64_t)description->row_count * routes_per_row <=
		       FITQ2_MOE_SCRATCH_PLACES;
}

/* A half cell's chunks of the widest of some codes: one at least, as every code's */
static uint32_t widest_half_bytes(uint32_t codes)
{
	uint32_t widest = FITQ2_RING_CHUNK_BYTES;
	for (uint32_t code = 0; code <= FITQ2_CODES; code++) {
		const uint32_t bytes =
			FITQ2_HALF_CHUNKS(exl3_tile_words(EXL3_CODEBOOK_FITQ2,
							  code + 1u)) *
			FITQ2_RING_CHUNK_BYTES;
		if ((codes >> code & 1u) != 0 && bytes > widest)
			widest = bytes;
	}
	return widest;
}

/* ---- the passes of kernel_fitq2_rows.cuh ---- */

#define ROWS_PASSES 2u /* gate and up, down */
#define ROWS_GRID_JOBS 1u /* the grid's dimension of jobs */
#define ROWS_GROUPS 3u /* of codes, at most, each with a kernel a pass */
#define BELOW_FIVE_BITS (FITQ2_ROWS_NARROW_CODES | FITQ2_ROWS_QUARTER_CODES)

struct rows_group {
	const char *kernel, *digit_kernel; /* the second form: NULL for none */
	const char *twos_kernel; /* for has_own_steps: NULL for none */
	uint32_t codes;
};
static const struct rows_group rows_gates[ROWS_GROUPS] = {
	{ "fitq2_rows_gate", "fitq2_rows_digit_gate", NULL,
	  FITQ2_ROWS_NARROW_CODES },
	{ "fitq2_rows_quarter_gate", "fitq2_rows_digit_quarter_gate", NULL,
	  FITQ2_ROWS_QUARTER_CODES },
	{ "fitq2_rows_wide_gate", NULL, "fitq2_rows_twos_gate_wide",
	  FITQ2_ROWS_WIDE_CODES }
};
static const struct rows_group rows_downs[ROWS_GROUPS] = {
	{ "fitq2_rows_down", "fitq2_rows_digit_down", NULL,
	  FITQ2_ROWS_NARROW_CODES },
	{ "fitq2_rows_quarter_down", "fitq2_rows_digit_quarter_down", NULL,
	  FITQ2_ROWS_QUARTER_CODES },
	{ "fitq2_rows_wide_down", NULL, "fitq2_rows_twos_down_wide",
	  FITQ2_ROWS_WIDE_CODES }
};
/* a slice's, with a cell a warp */
static const struct rows_group rows_short_downs[ROWS_GROUPS] = {
	{ "fitq2_rows_short_down", "fitq2_rows_digit_short_down", NULL,
	  BELOW_FIVE_BITS },
	{ "fitq2_rows_wide_short_down", NULL, NULL, FITQ2_ROWS_WIDE_CODES }
};

/* A digit a lane or two digits a lane (kernel_fitq2_rows.cuh): the same bits. A digit a lane where every measured call
 * was as fast or faster on a CMP card, by the matrix, the call's codes and its rows */
#define DIGIT_SLICE_BLOCKS 4u /* 512 / 128 */
#define DIGIT_WIDE_SLICE_BLOCKS 5u /* 640 / 128 */
#define ONE_CODE 1u
#define THREE_CODES 7u /* neighbours, as a layer of the map has them */
#define CODE_BIT(code) (1u << (code))

struct digit_range {
	uint32_t inner_blocks;
	uint32_t run; /* the call's codes from its lowest on */
	uint32_t lowest; /* a set of lowest codes */
	uint32_t first_row_count, last_row_count;
};
static const struct digit_range digit_ranges[] = {
	{ FITQ2_STEP_MOST_INNER_BLOCKS, ONE_CODE, FITQ2_ROWS_DIGIT_CODES, 2u,
	  FITQ2_ROWS_MOST },
	{ FITQ2_STEP_MOST_INNER_BLOCKS, THREE_CODES,
	  CODE_BIT(FITQ2_FQ1P5) | CODE_BIT(FITQ2_FQ2) | CODE_BIT(FITQ2_FQ2P5),
	  2u, FITQ2_ROWS_MOST },
	{ DIGIT_SLICE_BLOCKS, ONE_CODE, FITQ2_ROWS_DIGIT_CODES, 1u, 2u },
	{ DIGIT_SLICE_BLOCKS, ONE_CODE,
	  CODE_BIT(FITQ2_FQ2) | CODE_BIT(FITQ2_FQ2P5), 1u, FITQ2_ROWS_MOST },
	{ DIGIT_SLICE_BLOCKS, ONE_CODE, CODE_BIT(FITQ2_FQ3P5), 1u, 5u },
	{ DIGIT_SLICE_BLOCKS, THREE_CODES,
	  CODE_BIT(FITQ2_FQ1P5) | CODE_BIT(FITQ2_FQ2) | CODE_BIT(FITQ2_FQ2P5),
	  1u, FITQ2_ROWS_MOST },
	{ DIGIT_WIDE_SLICE_BLOCKS, ONE_CODE,
	  CODE_BIT(FITQ2_FQ2) | CODE_BIT(FITQ2_FQ3P5), 2u, 5u },
	{ DIGIT_WIDE_SLICE_BLOCKS, THREE_CODES,
	  CODE_BIT(FITQ2_FQ2) | CODE_BIT(FITQ2_FQ2P5), 6u, FITQ2_ROWS_MOST }
};

static bool rows_by_digit(const struct fitq2_moe_description *description)
{
	const uint32_t codes = description->gate_up_codes,
		       lowest = codes & (0u - codes),
		       rows = description->row_count;
	if (codes != description->down_codes)
		return false;
	for (size_t index = 0;
	     index < sizeof(digit_ranges) / sizeof(digit_ranges[0]); index++) {
		const struct digit_range *const range = &digit_ranges[index];
		if (description->intermediate ==
			    range->inner_blocks * FITQ2_BLOCK &&
		    (range->lowest & lowest) != 0 &&
		    codes == lowest * range->run &&
		    rows >= range->first_row_count &&
		    rows <= range->last_row_count)
			return true;
	}
	return false;
}

/* The kernels for exactly these codes: on a CMP card, with one to eight live of eight rows and the maps' own picks, no
 * slice's and no whole matrix's call was slower than with its groups' kernels. The last set, which no layer of the maps
 * has, is slower only over whole matrices of which no two rows take the same expert */
struct own_set {
	const char *gate, *short_down, *down;
	uint32_t codes, down_warps;
};
#define OWN_SET(name, first, warps)                                           \
	{ "fitq2_rows_twos_gate_" #name, "fitq2_rows_twos_short_down_" #name, \
	  "fitq2_rows_twos_down_" #name, FITQ2_ROWS_OWN_CODES(first), warps },
static const struct own_set own_sets[] = { FITQ2_ROWS_OWN_SETS(OWN_SET) };
/* The set that layers of one of its codes alone take too: over a slice any of them, over a whole matrix fq4p5, the
 * others being as fast there without */
#define LONE_SET FITQ2_ROWS_OWN_CODES(FITQ2_FQ3P5)
#define LONE_WHOLE_CODES CODE_BIT(FITQ2_FQ4P5)

static bool rows_is_slice(uint32_t intermediate)
{
	return intermediate / FITQ2_BLOCK <= FITQ2_ROWS_SHORT_WARPS;
}

static bool rows_have_own_steps(const struct fitq2_moe_description *description)
{
	return description->has_own_steps &&
	       description->arithmetic_class == ARITHMETIC_CLASS_SM_80 &&
	       description->row_count == FITQ2_ROWS_MOST;
}

/* The set of a call, or NULL */
static const struct own_set *
own_set_of(const struct fitq2_moe_description *description)
{
	const uint32_t codes = description->down_codes,
		       lone = rows_is_slice(description->intermediate) ?
				      LONE_SET :
				      LONE_WHOLE_CODES;
	const bool is_lone = (codes & lone) == codes &&
			     (codes & (codes - 1u)) == 0;
	if (!rows_have_own_steps(description) ||
	    description->gate_up_codes != codes)
		return NULL;
	for (size_t index = 0; index < sizeof(own_sets) / sizeof(own_sets[0]);
	     index++)
		if (own_sets[index].codes == (is_lone ? LONE_SET : codes))
			return &own_sets[index];
	return NULL;
}

bool fitq2_moe_rows_by_last(const struct fitq2_moe_description *description)
{
	const struct rows_group *const groups =
		rows_is_slice(description->intermediate) ? rows_short_downs :
							   rows_downs;
	uint32_t count = 0;
	for (uint32_t index = 0; index < ROWS_GROUPS; index++)
		count += (description->down_codes & groups[index].codes) != 0;
	return count == 1u || description->jobs.byte_count == 0 ||
	       own_set_of(description) != NULL;
}

/* A pass's launches, one a group of its codes, or one for a set's. None for a call of another width or class of card */
MUST_CHECK static result_status
rows_prepare(const struct fitq2_moe_description *description,
	     const struct fitq2_moe_geometry *geometry,
	     const struct fitq2_moe_record *call,
	     const struct backend_operations *backend, struct device_card *card,
	     struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	     uint32_t *launch_count_out)
{
	static const char what[] = "a FITQ 2.0 step's experts by rows";
	const uint32_t inner = call->intermediate / FITQ2_BLOCK,
		       inputs = geometry->hidden / FITQ2_BLOCK;
	const bool is_slice = rows_is_slice(call->intermediate);
	const bool by_digit = rows_by_digit(description);
	const struct own_set *const own = own_set_of(description);
	const bool has_own_steps = rows_have_own_steps(description);
	if (description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    call->row_count > FITQ2_ROWS_MOST ||
	    inputs % FITQ2_ROWS_SPLITS != 0 ||
	    (!is_slice && inner != FITQ2_STEP_MOST_INNER_BLOCKS))
		return STATUS_OK;
	const struct {
		const struct rows_group *groups;
		const char *own; /* in place of the groups' */
		uint32_t codes, columns, warps, operand_bytes;
		bool is_over; /* a warp's sums lie over its words, else behind them */
	} passes[ROWS_PASSES] = {
		{ rows_gates, own != NULL ? own->gate : NULL,
		  description->gate_up_codes, inner * FITQ2_ROWS_SPLITS,
		  FITQ2_ROWS_GATE_WARPS,
		  inputs / FITQ2_ROWS_SPLITS * FITQ2_ROWS_OPERAND_BYTES,
		  false },
		{ is_slice ? rows_short_downs : rows_downs,
		  own == NULL ? NULL :
		  is_slice    ? own->short_down :
				own->down,
		  description->down_codes, inputs,
		  is_slice    ? inner :
		  own != NULL ? own->down_warps :
				FITQ2_ROWS_DOWN_WARPS,
		  0, is_slice }
	};
	struct fitq2_step_record record = { .call = *call };
	uint32_t count = 0;
	for (uint32_t pass = 0; pass < ROWS_PASSES; pass++) {
		for (uint32_t index = 0;
		     index < (own != NULL ? 1u : ROWS_GROUPS); index++) {
			const struct rows_group *const group =
				&passes[pass].groups[index];
			const uint32_t codes =
				passes[pass].codes &
				(own != NULL ? own->codes : group->codes);
			if (codes == 0)
				continue;
			const char *const by_twos =
				own != NULL   ? passes[pass].own :
				has_own_steps ? group->twos_kernel :
						NULL;
			const char *const name =
				by_twos != NULL ? by_twos :
				by_digit && group->digit_kernel != NULL ?
						  group->digit_kernel :
						  group->kernel;
			uint32_t kernel = BACKEND_NO_KERNEL;
			const result_status status = backend->kernel_prepare(
				card, geometry->module, name, sizeof(record),
				&kernel);
			if (status != STATUS_OK)
				return status;
			if (!prepare_kernel_is_prepared(what, kernel, name))
				return STATUS_INVALID_ARGUMENT;
			const bool is_wide = (codes & FITQ2_ROWS_WIDE_CODES) !=
					     0;
			record.stage_bytes = (is_wide ? FITQ2_ROWS_WIDE_DEPTH :
							FITQ2_ROWS_DEPTH) *
					     widest_half_bytes(codes);
			const uint32_t sum_bytes =
				passes[pass].is_over ? 0u :
				is_wide		     ? FITQ2_BLOCK *
							       (uint32_t)sizeof(int64_t) :
						       FITQ2_BLOCK *
							       (uint32_t)sizeof(uint32_t);
			prepare_launch_fill(
				&launches_out[count++], kernel,
				passes[pass].columns, call->tile_count,
				passes[pass].warps * FITQ2_RING_LANES,
				passes[pass].operand_bytes *
						(by_twos != NULL ?
							 FITQ2_ROWS_A_READ :
							 1u) +
					passes[pass].warps *
						(record.stage_bytes +
						 sum_bytes),
				&record, sizeof(record));
		}
	}
	/* the last of down's has the rows without a job behind its jobs */
	if (count != 0)
		launches_out[count - 1u].grid[ROWS_GRID_JOBS]++;
	*launch_count_out = count;
	return STATUS_OK;
}

result_status
fitq2_step_prepare(const struct fitq2_moe_description *description,
		   const struct fitq2_moe_geometry *geometry,
		   const struct fitq2_moe_record *call,
		   const struct backend_operations *backend,
		   struct device_card *card,
		   struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
		   uint32_t *launch_count_out)
{
	if (fitq2_moe_is_pro(description))
		return fitq2_pro_step_prepare(description, geometry, call,
					      backend, card, launches_out,
					      launch_count_out);
	*launch_count_out = 0;
	return rows_prepare(description, geometry, call, backend, card,
			    launches_out, launch_count_out);
}
