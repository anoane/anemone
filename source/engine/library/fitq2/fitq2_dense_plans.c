/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_dense_plans.c: the measured cuts of the dense FITQ 2.0 products (fitq2_dense_plans.h). */
#include "fitq2_dense_plans.h"

#include <stddef.h>
#include <stdint.h>

#include "engine/formats/fitq/fitq2_codes.h"
#include "engine/library/fitq2/fitq2_dense_fast_records.h"

#define ROW_STEPS 9u
#define UINT_BITS 32u

/* A run's rows by eight and a part's blocks (0: the whole row) for up to 8, 16, 32, 64, 128, 256, 512 and 1,024 rows,
 * and for more */
struct measured_shape {
	uint32_t outputs, inputs;
	uint8_t groups[ROW_STEPS], part_blocks[ROW_STEPS];
};

static const struct measured_shape cmp_shapes[] = {
	{ 128,
	  512,
	  { 1, 2, 4, 4, 4, 4, 4, 4, 4 },
	  { 2, 2, 2, 2, 2, 2, 0, 0, 0 } },
	{ 512,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 4, 8, 8 },
	  { 4, 5, 4, 6, 6, 10, 20, 0, 0 } },
	{ 640,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 4, 5, 4, 6, 6, 16, 0, 0, 0 } },
	{ 1280,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 6, 6, 8, 6, 16, 0, 0, 0, 0 } },
	{ 2048,
	  4096,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 6, 8, 8, 8, 16, 0, 0, 0, 0 } },
	{ 2304,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 5, 5, 6, 10, 20, 0, 0, 0, 0 } },
	{ 4096,
	  1280,
	  { 1, 2, 4, 4, 4, 8, 8, 8, 8 },
	  { 4, 4, 4, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  512,
	  { 1, 2, 4, 4, 8, 4, 8, 8, 8 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  640,
	  { 1, 2, 4, 4, 8, 4, 8, 8, 8 },
	  { 3, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  2048,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 6, 5, 5, 10, 0, 0, 0, 0, 0 } },
	{ 5120,
	  2304,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 6, 6, 6, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  8192,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 10, 6, 20, 20, 20, 0, 0, 0, 0 } },
	{ 8192,
	  1280,
	  { 1, 2, 4, 4, 8, 8, 8, 8, 8 },
	  { 5, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 8192,
	  4096,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 25600,
	  6144,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 32768,
	  1280,
	  { 1, 2, 4, 8, 4, 8, 8, 8, 8 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
};

static const struct measured_shape pro_shapes[] = {
	{ 128,
	  512,
	  { 1, 2, 4, 4, 4, 4, 4, 4, 4 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 512,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 4, 4, 8 },
	  { 2, 4, 4, 8, 8, 16, 8, 0, 0 } },
	{ 640,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 4, 4, 8 },
	  { 5, 4, 4, 8, 8, 16, 0, 0, 0 } },
	{ 1280,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 4, 4, 8 },
	  { 5, 8, 8, 8, 16, 0, 0, 0, 0 } },
	{ 2048,
	  4096,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 5, 8, 8, 8, 16, 0, 0, 0, 0 } },
	{ 2304,
	  5120,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 5, 4, 8, 8, 16, 0, 0, 0, 0 } },
	{ 4096,
	  1280,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 4 },
	  { 5, 4, 8, 4, 0, 0, 0, 0, 0 } },
	{ 5120,
	  512,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  640,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 0, 4, 0, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  2048,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 4, 4, 8, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  2304,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 4 },
	  { 5, 4, 8, 0, 0, 0, 0, 0, 0 } },
	{ 5120,
	  8192,
	  { 1, 2, 4, 4, 4, 4, 8, 4, 8 },
	  { 10, 16, 16, 16, 0, 0, 0, 0, 0 } },
	{ 8192,
	  1280,
	  { 1, 2, 4, 4, 8, 8, 8, 8, 8 },
	  { 5, 4, 8, 0, 0, 0, 0, 0, 0 } },
	{ 8192,
	  4096,
	  { 1, 2, 4, 4, 4, 4, 8, 4, 4 },
	  { 8, 16, 16, 0, 0, 0, 0, 0, 0 } },
	{ 25600,
	  6144,
	  { 1, 2, 4, 4, 4, 4, 8, 8, 8 },
	  { 5, 0, 0, 0, 0, 0, 0, 0, 0 } },
	{ 32768,
	  1280,
	  { 1, 2, 4, 8, 8, 8, 8, 4, 4 },
	  { 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
};

/* For a shape that nobody measured */
#define SHORT_ROW_BLOCKS 40u
#define SHORT_ROW_PART 4u
#define LONG_ROW_PART 8u
#define TALL_LEAST_STEP 6u /* from 257 rows on */
static struct fitq2_dense_plan ruled_plan(uint32_t blocks, uint32_t step)
{
	if (step == 0)
		return (struct fitq2_dense_plan){ FITQ2_DENSE_ROWS_8,
						  blocks > SHORT_ROW_BLOCKS ?
							  LONG_ROW_PART :
							  SHORT_ROW_PART };
	return (struct fitq2_dense_plan){ step == 1u ? FITQ2_DENSE_ROWS_16 :
					  step >= TALL_LEAST_STEP ?
						       FITQ2_DENSE_ROWS_64 :
						       FITQ2_DENSE_ROWS_32,
					  0 };
}

struct fitq2_dense_plan
fitq2_dense_measured_plan(const struct fitq2_dense_description *description)
{
	const uint32_t blocks = description->inputs / FITQ2_DENSE_BLOCK,
		       runs = (description->row_count - 1u) /
			      FITQ2_DENSE_GROUP_ROWS,
		       doubled = runs == 0 ?
					 0u :
					 UINT_BITS -
						 (uint32_t)__builtin_clz(runs),
		       step = doubled < ROW_STEPS ? doubled : ROW_STEPS - 1u;
	const bool is_pro = fitq2_dense_is_pro(description);
	const struct measured_shape *const shapes = is_pro ? pro_shapes :
							     cmp_shapes;
	const size_t count = is_pro ? sizeof(pro_shapes) / sizeof(*pro_shapes) :
				      sizeof(cmp_shapes) / sizeof(*cmp_shapes);
	struct fitq2_dense_plan plan = ruled_plan(blocks, step);
	for (size_t at = 0; at < count; at++)
		if (shapes[at].outputs == description->outputs &&
		    shapes[at].inputs == description->inputs)
			plan = (struct fitq2_dense_plan){
				shapes[at].groups[step],
				shapes[at].part_blocks[step]
			};
	if (description->code < FITQ2_DENSE_LEAST_HIGH) /* no other runs */
		plan.groups = plan.groups < FITQ2_DENSE_ROWS_16 ?
				      FITQ2_DENSE_ROWS_16 :
			      plan.groups > FITQ2_DENSE_ROWS_32 ?
				      FITQ2_DENSE_ROWS_32 :
				      plan.groups;
	if (plan.part_blocks == 0 || plan.part_blocks > blocks)
		plan.part_blocks = blocks;
	return plan;
}

/* A step's gate and up, by the outputs of each: on a CMP and on the PRO */
struct pair_shape {
	uint32_t outputs, cmp_part_blocks, pro_part_blocks;
};
static const struct pair_shape pair_shapes[] = { { 512, 3, 2 },
						 { 640, 3, 5 },
						 { 2304, 5, 4 } };

uint32_t fitq2_dense_pair_part(const struct fitq2_dense_description *gate)
{
	for (size_t at = 0; at < sizeof(pair_shapes) / sizeof(*pair_shapes);
	     at++)
		if (pair_shapes[at].outputs == gate->outputs)
			return fitq2_dense_is_pro(gate) ?
				       pair_shapes[at].pro_part_blocks :
				       pair_shapes[at].cmp_part_blocks;
	return fitq2_dense_measured_plan(gate).part_blocks;
}
