/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_chunk.c: the fast launches of a chunk of a FITQ 2.0 layer's routed experts (fitq2_chunk.h). */
#include "fitq2_chunk.h"

#include "common/record_layout.h"
#include "engine/library/fitq2/fitq2_chunk_records.h"
#include "engine/library/fitq2/fitq2_math.h"
#include "engine/library/prepare_checks.h"

/* the kernels' own numbers (kernel_fitq2_moe.cuh, kernel_fitq2_chunk.cuh) */
#define WARP 32u
#define ROW_WARP_BLOCKS 4u
#define COMBINE_WARPS 4u
#define SETS (sizeof(sets) / sizeof(sets[0]))
/* Measured: chunks from these rows on take the long runs, of codes whose warps share the rows in pairs (the others from
 * the geometry's on), and the PRO's own kernels */
#define NARROW_TALL_ROWS 1024u
#define PRO_ROWS 1024u
#define SHORT_SLICE_ROWS 192u /* the second part of a 448-row step */
#define MID_SLICE_ROWS 768u /* one half of a 1,536-row prompt step */
/* the rows from which long_runs hold */
#define QUARTER_CHUNK_ROWS 1024u
#define HALF_CHUNK_ROWS 2048u
#define FULL_CHUNK_ROWS 4096u
#define NARROWER_SLICE 512u
#define WIDER_SLICE 640u /* of a tensor split's two */

struct chunk_set {
	const char *gate_up, *tall_gate_up, *few_gate_up, *down, *held_down,
		*few_down;
	const char *pro_gate_up,
		*pro_down; /* the PRO's own, over whole slices */
	uint32_t codes, tall_groups, few_groups, few_gate_rows;
};
#define CHUNK_SET(name, codes, tall_groups, few_groups, resident, \
		  few_gate_rows)                                  \
	{ "fitq2_chunk_gate_up_" #name,                           \
	  "fitq2_chunk_gate_up_tall_" #name,                      \
	  "fitq2_chunk_gate_up_few_" #name,                       \
	  "fitq2_chunk_down_" #name,                              \
	  "fitq2_chunk_down_held_" #name,                         \
	  "fitq2_chunk_down_few_" #name,                          \
	  "fitq2_pro_gate_up_" #name,                             \
	  "fitq2_pro_down_" #name,                                \
	  codes,                                                  \
	  tall_groups,                                            \
	  few_groups,                                             \
	  few_gate_rows },
static const struct chunk_set sets[] = { FITQ2_CHUNK_SETS(CHUNK_SET) };

/* The set with the most of the codes, the first of those with as many; codes has one at least, and every code a set */
static const struct chunk_set *widest_set(uint32_t codes)
{
	const struct chunk_set *widest = &sets[0];
	int most = 0;
	for (uint32_t set = 0; set < SETS; set++) {
		const int count = __builtin_popcount(sets[set].codes & codes);
		if (count > most) {
			most = count;
			widest = &sets[set];
		}
	}
	return widest;
}

/* Measured on class 80: the calls that gain where a run takes up to 64 rows, all that a tile can have, and so reads and
 * decodes the matrix once. The kernels take `codes`, in a layer whose every code is one of `layer`'s (with others too
 * it would take too many launches), from so many rows on over a whole slice, one of 640 outputs and a smaller one (0:
 * at no rows). apart: the long tiles alone, the short ones in the set's own runs beside them, below the geometry's
 * rows, from which on every tile goes in long runs. held_down: a tensor split's slices take this one */
struct long_run {
	const char *gate_up, *down, *held_down;
	uint32_t codes, layer;
	uint32_t whole_rows, wider_rows, smaller_rows;
	bool is_apart;
};
#define LONG_SET(name, first, whole_rows, slice_rows) \
	{ "fitq2_chunk_gate_up_tall_" #name,          \
	  "fitq2_chunk_down_tall_" #name,             \
	  "fitq2_chunk_down_held_tall_" #name,        \
	  FITQ2_THREE_CODES(first),                   \
	  FITQ2_THREE_CODES(first),                   \
	  whole_rows,                                 \
	  slice_rows,                                 \
	  slice_rows,                                 \
	  true }
#define WIDE_CODES (FITQ2_THREE_CODES(FITQ2_FQ5) | 1u << FITQ2_CODES)
#define WIDE_CODE(name, code, wider_rows)    \
	{ "fitq2_chunk_gate_up_once_" #name, \
	  "fitq2_chunk_down_once_" #name,    \
	  NULL,                              \
	  1u << (code),                      \
	  WIDE_CODES,                        \
	  HALF_CHUNK_ROWS,                   \
	  wider_rows,                        \
	  FULL_CHUNK_ROWS,                   \
	  false }
static const struct long_run long_runs[] = {
	LONG_SET(fq2_fq3, FITQ2_FQ2, HALF_CHUNK_ROWS, HALF_CHUNK_ROWS),
	LONG_SET(fq2p5_fq3p5, FITQ2_FQ2P5, HALF_CHUNK_ROWS, HALF_CHUNK_ROWS),
	LONG_SET(fq3_fq4, FITQ2_FQ3, QUARTER_CHUNK_ROWS, QUARTER_CHUNK_ROWS),
	LONG_SET(fq3p5_fq4p5, FITQ2_FQ3P5, HALF_CHUNK_ROWS, HALF_CHUNK_ROWS),
	WIDE_CODE(fq5, FITQ2_FQ5, FULL_CHUNK_ROWS),
	WIDE_CODE(fq5p5, FITQ2_FQ5P5, FULL_CHUNK_ROWS),
	WIDE_CODE(fq6, FITQ2_FQ6, HALF_CHUNK_ROWS),
	WIDE_CODE(plain8, FITQ2_CODES, HALF_CHUNK_ROWS)
};

/* The long run of the set's codes among `codes`, or NULL */
static const struct long_run *
long_run_of(const struct fitq2_moe_description *description,
	    const struct chunk_set *set, uint32_t codes)
{
	const uint32_t layer = description->gate_up_codes |
			       description->down_codes,
		       rows = description->row_count;
	if (description->arithmetic_class != ARITHMETIC_CLASS_SM_80)
		return NULL;
	for (uint32_t at = 0; at < sizeof(long_runs) / sizeof(long_runs[0]);
	     at++) {
		const struct long_run *const run = &long_runs[at];
		const uint32_t least =
			description->intermediate == FITQ2_DOWN_INPUTS ?
				run->whole_rows :
			description->intermediate == WIDER_SLICE ?
				run->wider_rows :
				run->smaller_rows;
		if ((run->codes & ~set->codes) == 0 &&
		    (run->codes & codes) != 0 && (layer & ~run->layer) == 0 &&
		    least != 0 && rows >= least)
			return run;
	}
	return NULL;
}

/* has_job_tiles: a step of eight rows on the PRO, of whole matrices with the three codes from fq3 on both sides, that
 * reads an expert's matrices once for all the rows that picked it: a tile a job, by the chunk's products */
static bool is_step_by_jobs(const struct fitq2_moe_description *description)
{
	return description->has_job_tiles && fitq2_moe_is_pro(description) &&
	       description->jobs.byte_count != 0 &&
	       description->intermediate == FITQ2_DOWN_INPUTS &&
	       description->row_count == FITQ2_PRO_ROWS &&
	       description->gate_up_codes == FITQ2_THREE_CODES(FITQ2_FQ3) &&
	       description->down_codes == FITQ2_THREE_CODES(FITQ2_FQ3);
}

/* The kernels of a tensor split's slices in a chunk's half, with the runs of the chunk's own set of the same codes */
struct slice_set {
	const char *gate_up, *down;
	uint32_t codes, rows;
};
#define SLICE_SET(name, codes, gate_groups, down_groups, resident)        \
	{ "fitq2_slice_gate_up_" #name, "fitq2_slice_down_" #name, codes, \
	  FITQ2_SLICE_ROWS },
#define TALL_SLICE_SET(name, codes, resident) \
	{ NULL, "fitq2_slice_down_tall_" #name, codes, FITQ2_TALL_SLICE_ROWS },
static const struct slice_set slice_sets[] = { FITQ2_SLICE_SETS(
	SLICE_SET) FITQ2_TALL_SLICE_SETS(TALL_SLICE_SET) };

/* The set's kernel for a slice, or NULL */
static const char *
slice_kernel_of(const struct fitq2_moe_description *description,
		const struct chunk_set *set, bool is_down)
{
	if (!description->slice_kernels ||
	    description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    description->intermediate > WIDER_SLICE)
		return NULL;
	for (uint32_t at = 0; at < sizeof(slice_sets) / sizeof(slice_sets[0]);
	     at++)
		if (slice_sets[at].codes == set->codes &&
		    slice_sets[at].rows == description->row_count)
			return is_down ? slice_sets[at].down :
					 slice_sets[at].gate_up;
	return NULL;
}

/* A product's kernel for a chunk of rows: the runs, the form its block's shared memory has, the grid's columns */
struct chunk_product {
	const char *name;
	enum fitq2_chunk_form form;
	uint32_t groups, columns, threads;
};
/* The short tiles on class 80. Narrow gates give an idle side up's product. The other sets reuse the
 * 512-row slice's kernels at 1,024 rows, except for down over a whole matrix, which streams its cells. */
static const char *prompt_kernel_of(const struct chunk_set *set,
				    const struct chunk_product *product,
				    uint32_t rows)
{
	if (product->groups == FITQ2_TALL_RUN &&
	    product->form == FITQ2_CHUNK_GATE_UP &&
	    (rows == QUARTER_CHUNK_ROWS || rows == HALF_CHUNK_ROWS)) {
#define PROMPT_GATE_UP(name, mask, resident) \
	if (set->codes == (mask))            \
		return "fitq2_chunk_gate_up_beside_" #name;
		FITQ2_TALL_SLICE_SETS(PROMPT_GATE_UP)
#undef PROMPT_GATE_UP
	}
	if (product->groups != FITQ2_CHUNK_GROUPS || rows != QUARTER_CHUNK_ROWS)
		return NULL;
#define PROMPT_KERNEL(name, mask)                               \
	if (set->codes == (mask))                               \
		return product->form == FITQ2_CHUNK_GATE_UP ?   \
			       "fitq2_slice_gate_up_" #name :   \
		       product->form == FITQ2_CHUNK_DOWN_HELD ? \
			       "fitq2_slice_down_" #name :      \
			       "fitq2_chunk_down_short_" #name;
	FITQ2_PROMPT_SETS(PROMPT_KERNEL)
#undef PROMPT_KERNEL
	return NULL;
}

/* Only complete prompt code sets on the two tensor widths. Keep the same tile masks, grids and workspace. */
static struct chunk_product
down_stores_of(const struct fitq2_moe_description *description,
	       struct chunk_product product)
{
	const uint32_t rows = description->row_count;
	const bool short_slice = rows == SHORT_SLICE_ROWS ||
				 rows == FITQ2_CHUNK_FEW_ROWS;
	if (!description->vector_down || !description->slice_kernels ||
	    !description->short_tiles ||
	    description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    (!short_slice && rows != MID_SLICE_ROWS &&
	     rows != QUARTER_CHUNK_ROWS && rows != HALF_CHUNK_ROWS) ||
	    (description->intermediate != NARROWER_SLICE &&
	     description->intermediate != WIDER_SLICE) ||
	    product.form != FITQ2_CHUNK_DOWN_HELD ||
	    (!short_slice && product.groups != FITQ2_CHUNK_GROUPS &&
	     product.groups != FITQ2_TALL_RUN))
		return product;
#define VECTOR_DOWN(suffix, mask)                                              \
	if (description->down_codes == (mask)) {                               \
		if (short_slice)                                               \
			product.groups = FITQ2_CHUNK_GROUPS;                   \
		product.name =                                                 \
			product.groups == FITQ2_TALL_RUN ?                     \
				"fitq2_chunk_down_held_vector_tall_" #suffix : \
				"fitq2_chunk_down_held_vector_" #suffix;       \
	}
	FITQ2_PROMPT_SETS(VECTOR_DOWN)
#undef VECTOR_DOWN
	return product;
}

static struct chunk_product
product_of(const struct fitq2_moe_description *description,
	   const struct fitq2_moe_geometry *geometry,
	   const struct chunk_set *set, bool is_down)
{
	const uint32_t rows = description->row_count,
		       inner = description->intermediate / FITQ2_BLOCK,
		       outputs = is_down ? geometry->hidden / FITQ2_BLOCK :
					   inner,
		       held = (outputs + FITQ2_CHUNK_HELD_CELLS - 1u) /
			      FITQ2_CHUNK_HELD_CELLS;
	const bool is_pro = fitq2_moe_is_pro(description),
		   is_narrow = set->few_groups == FITQ2_SHORT_RUN_OF_PAIRS,
		   is_tall = rows >= geometry->tall_rows ||
			     (is_narrow && rows >= NARROW_TALL_ROWS),
		   is_short = !is_pro && rows <= set->few_gate_rows;
	struct chunk_product product = { is_tall  ? set->tall_gate_up :
					 is_short ? set->few_gate_up :
						    set->gate_up,
					 FITQ2_CHUNK_GATE_UP,
					 is_tall  ? set->tall_groups :
					 is_short ? set->few_groups :
						    FITQ2_CHUNK_GROUPS,
					 outputs, FITQ2_CHUNK_THREADS };
	if (is_down) {
		const bool is_held = is_narrow ||
				     inner <= FITQ2_CHUNK_HELD_BLOCKS,
			   is_few =
				   is_held &&
				   rows <= (is_narrow ?
						    FITQ2_CHUNK_NARROW_FEW_ROWS :
						    FITQ2_CHUNK_FEW_ROWS);
		product = (struct chunk_product){
			is_few	? set->few_down :
			is_held ? set->held_down :
				  set->down,
			is_held ? FITQ2_CHUNK_DOWN_HELD : FITQ2_CHUNK_DOWN,
			is_few ? set->few_groups : FITQ2_CHUNK_GROUPS,
			is_held ? held : outputs, FITQ2_CHUNK_THREADS
		};
	}
	if (is_step_by_jobs(description))
		return (struct chunk_product){
			is_down ? "fitq2_pro_down_fq3_fq4_step" :
				  "fitq2_pro_gate_up_fq3_fq4_step",
			is_down ? FITQ2_CHUNK_DOWN : FITQ2_CHUNK_GATE_BESIDE_UP,
			FITQ2_SHORT_RUN, outputs,
			is_down ? FITQ2_CHUNK_THREADS : FITQ2_PRO_GATE_THREADS
		};
	if (is_pro && description->intermediate == FITQ2_DOWN_INPUTS &&
	    (is_tall || rows >= PRO_ROWS))
		product = (struct chunk_product){
			is_down ? set->pro_down : set->pro_gate_up,
			is_down ? FITQ2_CHUNK_DOWN : FITQ2_CHUNK_GATE_BESIDE_UP,
			FITQ2_PRO_GROUPS, outputs,
			is_down ? FITQ2_CHUNK_THREADS : FITQ2_PRO_GATE_THREADS
		};
	const char *name = slice_kernel_of(description, set, is_down);
	if (name == NULL && description->short_tiles &&
	    description->arithmetic_class == ARITHMETIC_CLASS_SM_80)
		name = prompt_kernel_of(set, &product, rows);
	if (name != NULL)
		product.name = name;
	return down_stores_of(description, product);
}

static struct chunk_product
long_product_of(const struct fitq2_moe_description *description,
		const struct fitq2_moe_geometry *geometry,
		const struct long_run *run, bool is_down)
{
	const uint32_t inner = description->intermediate / FITQ2_BLOCK,
		       hidden = geometry->hidden / FITQ2_BLOCK;
	if (!is_down)
		return (struct chunk_product){ run->gate_up,
					       FITQ2_CHUNK_GATE_UP,
					       FITQ2_TALL_RUN, inner,
					       FITQ2_CHUNK_THREADS };
	if (run->held_down == NULL || inner > FITQ2_CHUNK_HELD_BLOCKS)
		return (struct chunk_product){ run->down, FITQ2_CHUNK_DOWN,
					       FITQ2_TALL_RUN, hidden,
					       FITQ2_CHUNK_THREADS };
	return down_stores_of(
		description,
		(struct chunk_product){ run->held_down, FITQ2_CHUNK_DOWN_HELD,
					FITQ2_TALL_RUN,
					(hidden + FITQ2_CHUNK_HELD_CELLS - 1u) /
						FITQ2_CHUNK_HELD_CELLS,
					FITQ2_CHUNK_THREADS });
}

/* The wide step's kernels (fitq2_chunk_records.h) by the codes they take */
struct wide_step {
	const char *gate_up, *down;
	uint32_t codes;
};
#define WIDE_STEP(name, first)                                             \
	{ "fitq2_wide_step_gate_up_" #name, "fitq2_wide_step_down_" #name, \
	  FITQ2_THREE_CODES(first) },
static const struct wide_step wide_steps[] = { FITQ2_WIDE_STEP_SETS(
	WIDE_STEP) };

/* The wide step that takes the most of codes, if those are no fewer than the chunk's set takes; or NULL, as for every
 * call that is none */
static const struct wide_step *
wide_step_of(const struct fitq2_moe_description *description,
	     const struct chunk_set *set, uint32_t codes)
{
	const struct wide_step *widest = NULL;
	int most = __builtin_popcount(set->codes & codes) - 1;
	if (!description->has_wide_step ||
	    description->arithmetic_class != ARITHMETIC_CLASS_SM_80 ||
	    description->scratch.byte_count == 0 ||
	    description->intermediate >
		    FITQ2_WIDE_STEP_MOST_BLOCKS * FITQ2_BLOCK ||
	    description->row_count <= FITQ2_MOE_FEW_ROWS ||
	    description->row_count > FITQ2_WIDE_STEP_MOST_ROWS)
		return NULL;
	for (uint32_t at = 0; at < sizeof(wide_steps) / sizeof(wide_steps[0]);
	     at++) {
		const int count =
			__builtin_popcount(wide_steps[at].codes & codes);
		if (count > most) {
			most = count;
			widest = &wide_steps[at];
		}
	}
	return widest;
}

/* A kernel and its launch behind those already made */
MUST_CHECK static result_status
launch_put(const struct backend_operations *backend, struct device_card *card,
	   const char *module, const char *name, uint32_t columns,
	   uint32_t rows, uint32_t threads, uint32_t shared_byte_count,
	   const struct fitq2_moe_record *record,
	   struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	   uint32_t *launch_count_out)
{
	uint32_t kernel = BACKEND_NO_KERNEL;
	const result_status status = backend->kernel_prepare(
		card, module, name, sizeof(*record), &kernel);
	if (status != STATUS_OK)
		return status;
	if (*launch_count_out == FITQ2_MOE_LAUNCHES ||
	    !prepare_kernel_is_prepared("a FITQ 2.0 chunk's experts", kernel,
					name))
		return STATUS_INVALID_ARGUMENT;
	prepare_launch_fill(&launches_out[(*launch_count_out)++], kernel,
			    columns, rows, threads, shared_byte_count, record,
			    sizeof(*record));
	return STATUS_OK;
}

/* A pass's launch over the tiles that codes says (fitq2_chunk_takes) */
MUST_CHECK static result_status
product_put(const struct backend_operations *backend, struct device_card *card,
	    const struct fitq2_moe_geometry *geometry,
	    const struct fitq2_moe_record *call,
	    const struct chunk_product *product, uint32_t pass, uint32_t codes,
	    struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	    uint32_t *launch_count_out)
{
	const bool is_down = pass == FITQ2_MOE_DOWN;
	const uint32_t inputs =
		(is_down ? call->intermediate : geometry->hidden) / FITQ2_BLOCK;
	const struct fitq2_chunk_shared shared =
		product->form == FITQ2_CHUNK_DOWN_HELD ?
			fitq2_chunk_held_shared_of(product->groups, inputs) :
			fitq2_chunk_shared_of(product->groups, inputs,
					      !is_down);
	struct fitq2_moe_record record = *call;
	record.pass = pass;
	record.codes = codes;
	return launch_put(backend, card,
			  is_down ? geometry->chunk_down_module :
				    geometry->chunk_gate_up_module,
			  product->name, product->columns, call->tile_count,
			  product->threads, shared.byte_count, &record,
			  launches_out, launch_count_out);
}

/* The same of a wide step, over every tile of its codes */
MUST_CHECK static result_status
wide_step_put(const struct backend_operations *backend,
	      struct device_card *card,
	      const struct fitq2_moe_geometry *geometry,
	      const struct fitq2_moe_record *call, const struct wide_step *step,
	      uint32_t pass, uint32_t codes,
	      struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
	      uint32_t *launch_count_out)
{
	const bool is_down = pass == FITQ2_MOE_DOWN;
	const uint32_t columns =
		is_down ? geometry->hidden /
				  (FITQ2_WIDE_STEP_DOWN_CELLS * FITQ2_BLOCK) :
			  FITQ2_WIDE_STEP_PARTS * call->intermediate /
				  FITQ2_BLOCK;
	struct fitq2_moe_record record = *call;
	record.pass = pass;
	record.codes = codes | FITQ2_ALL_TILES;
	return launch_put(backend, card, geometry->module,
			  is_down ? step->down : step->gate_up, columns,
			  call->tile_count, FITQ2_WIDE_STEP_THREADS,
			  FITQ2_WIDE_STEP_SHARED_BYTES, &record, launches_out,
			  launch_count_out);
}

/* The products of a step on the PRO by the codes their decoders take, the smallest decoder first. The sums of the
 * first three have 32 bits, the others' 64: the last one is for a pass with codes on both sides */
static const struct step_product {
	uint32_t codes;
	const char *gate_up, *down;
} pro_steps[] = {
	{ FITQ2_PRO_LOW, "fitq2_pro_gate_up_low", "fitq2_pro_down_low" },
	{ FITQ2_PRO_MIDDLE, "fitq2_pro_gate_up", "fitq2_pro_down" },
	{ FITQ2_PRO_NARROW, "fitq2_pro_gate_up_narrow",
	  "fitq2_pro_down_narrow" },
	{ FITQ2_PRO_WIDE, "fitq2_pro_gate_up_wide", "fitq2_pro_down_wide" },
	{ FITQ2_PRO_EVERY, "fitq2_pro_gate_up_every", "fitq2_pro_down_every" }
};

static const struct step_product *pro_step_of(uint32_t codes)
{
	const struct step_product *step = pro_steps;
	while ((codes & ~step->codes) != 0)
		step++;
	return step;
}

/* A step of any rows that fitq2_moe_prepare does not give a chunk's launches has the PRO's own */
RECORD_HOLDS(FITQ2_PRO_ROWS >= FITQ2_MOE_FEW_ROWS);

/* A step on the PRO uses the same decoder as a chunk. A grid row per route, even for an empty slot, or per job
 * (is_step_by_jobs) */
result_status
fitq2_pro_step_prepare(const struct fitq2_moe_description *description,
		       const struct fitq2_moe_geometry *geometry,
		       const struct fitq2_moe_record *call,
		       const struct backend_operations *backend,
		       struct device_card *card,
		       struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
		       uint32_t *launch_count_out)
{
	*launch_count_out = 0;
	if (description->intermediate != FITQ2_DOWN_INPUTS ||
	    description->row_count > FITQ2_PRO_ROWS)
		return STATUS_OK;
	if (is_step_by_jobs(description))
		return fitq2_chunk_prepare(description, geometry, call, backend,
					   card, launches_out,
					   launch_count_out);
	const struct step_product *const gate_up = pro_step_of(
						 description->gate_up_codes),
					 *const down = pro_step_of(
						 description->down_codes);
	const uint32_t hidden = geometry->hidden / FITQ2_BLOCK,
		       inner = call->intermediate / FITQ2_BLOCK;
	const struct {
		const char *name;
		uint32_t columns, rows;
	} launches[] = {
		{ "fitq2_pro_operands",
		  1u + FITQ2_PRO_SPLITS(call->row_count * hidden), 1u },
		{ gate_up->gate_up,
		  FITQ2_MOE_PROJECTIONS * inner * FITQ2_PRO_SPLITS(hidden),
		  call->tile_count },
		{ down->down, hidden * FITQ2_PRO_SPLITS(inner),
		  call->tile_count }
	};
	for (uint32_t at = 0; at < sizeof(launches) / sizeof(launches[0]);
	     at++) {
		const result_status status =
			launch_put(backend, card, geometry->chunk_down_module,
				   launches[at].name, launches[at].columns,
				   launches[at].rows, FITQ2_PRO_WARPS * WARP, 0,
				   call, launches_out, launch_count_out);
		if (status != STATUS_OK)
			return status;
	}
	return STATUS_OK;
}

result_status
fitq2_chunk_prepare(const struct fitq2_moe_description *description,
		    const struct fitq2_moe_geometry *geometry,
		    const struct fitq2_moe_record *call,
		    const struct backend_operations *backend,
		    struct device_card *card,
		    struct kernel_launch launches_out[FITQ2_MOE_LAUNCHES],
		    uint32_t *launch_count_out)
{
	const uint32_t hidden_blocks = geometry->hidden / FITQ2_BLOCK;
	const uint32_t threads = hidden_blocks / ROW_WARP_BLOCKS * WARP;
	*launch_count_out = 0;
	const bool by_jobs = is_step_by_jobs(description),
		   has_jobs = description->jobs.byte_count != 0;
	/* a step's first launch makes its tiles and pairs from the jobs too */
	result_status status = launch_put(
		backend, card,
		has_jobs && !by_jobs ? geometry->module :
				       geometry->chunk_down_module,
		by_jobs	 ? "fitq2_pro_job_operands" :
		has_jobs ? "fitq2_moe_operands" :
			   "fitq2_chunk_operands",
		by_jobs ?
			1u + FITQ2_PRO_SPLITS(call->row_count * hidden_blocks) :
			call->row_count + (has_jobs ? 1u : 0u),
		1u, by_jobs ? FITQ2_PRO_WARPS * WARP : threads, 0, call,
		launches_out, launch_count_out);
	for (uint32_t pass = FITQ2_MOE_GATE_UP; pass <= FITQ2_MOE_DOWN;
	     pass++) {
		const bool is_down = pass == FITQ2_MOE_DOWN;
		uint32_t codes = is_down ? description->down_codes :
					   description->gate_up_codes;
		while (codes != 0 && status == STATUS_OK) {
			const struct chunk_set *const set = widest_set(codes);
			const struct wide_step *const step =
				wide_step_of(description, set, codes);
			if (step != NULL) {
				status = wide_step_put(backend, card, geometry,
						       call, step, pass,
						       codes & step->codes,
						       launches_out,
						       launch_count_out);
				codes &= ~step->codes;
				continue;
			}
			const struct chunk_product product =
				product_of(description, geometry, set, is_down);
			const struct long_run *const run =
				long_run_of(description, set, codes);
			const bool is_apart = run != NULL && run->is_apart &&
					      description->row_count <
						      geometry->tall_rows;
			const uint32_t own =
				codes & (run != NULL ? run->codes : set->codes);
			codes &= ~own;
			if (run != NULL) {
				const struct chunk_product longer =
					long_product_of(description, geometry,
							run, is_down);
				status = product_put(
					backend, card, geometry, call, &longer,
					pass,
					own | (is_apart ? FITQ2_LONG_TILES :
							  FITQ2_ALL_TILES),
					launches_out, launch_count_out);
			}
			if (status == STATUS_OK && (run == NULL || is_apart))
				status = product_put(
					backend, card, geometry, call, &product,
					pass,
					own | (is_apart ? FITQ2_SHORT_TILES :
							  FITQ2_ALL_TILES),
					launches_out, launch_count_out);
		}
	}
	if (status == STATUS_OK && by_jobs)
		return launch_put(backend, card, geometry->chunk_down_module,
				  "fitq2_pro_job_sum", hidden_blocks,
				  call->row_count,
				  geometry->routes_per_row * WARP, 0, call,
				  launches_out, launch_count_out);
	return status != STATUS_OK ?
		       status :
		       launch_put(backend, card, geometry->chunk_down_module,
				  "fitq2_chunk_combine",
				  (call->row_count * hidden_blocks +
				   COMBINE_WARPS - 1u) /
					  COMBINE_WARPS,
				  1u, COMBINE_WARPS * WARP, 0, call,
				  launches_out, launch_count_out);
}
