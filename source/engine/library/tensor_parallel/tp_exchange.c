/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* TP-only active-row and shared-channel phase preparation. */
#include "tp_exchange.h"

#include <stddef.h>
#include <string.h>

#include "engine/backend/copy_records.h"
#include "engine/library/prepare_checks.h"
#include "engine/library/collectives/ordered_push_validation.h"

_Static_assert(TP_EXCHANGE_ARGUMENT_BYTES <= LAUNCH_ARGUMENT_BYTES,
	       "a TP phase fits the existing launch record");

result_status
tp_exchange_kernel_prepare(const struct backend_operations *backend,
			   struct device_card *card, const char *module,
			   uint32_t *kernel_out)
{
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || module == NULL || kernel_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	return backend->kernel_prepare(card, module, KERNEL_TP_EXCHANGE,
				       TP_EXCHANGE_ARGUMENT_BYTES, kernel_out);
}

result_status
tp_exchange_prepare(const struct ordered_push_description *description,
		    uint32_t layer, uint32_t layer_count, uint32_t row_elements,
		    uint32_t kernel, struct kernel_launch *launch_out)
{
	if (description == NULL || launch_out == NULL || layer_count == 0 ||
	    layer_count > TP_EXCHANGE_MOST_PHASES || layer >= layer_count ||
	    row_elements == 0 ||
	    description->arguments.element_count % row_elements != 0)
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch checked;
	const result_status status = ordered_push_prepare_capacity(
		description, kernel, TP_EXCHANGE_MAXIMUM_ELEMENTS(row_elements),
		&checked);
	if (status != STATUS_OK)
		return status;
	const struct tp_exchange_arguments arguments = { description->arguments,
							 layer, layer_count,
							 0 };
	prepare_launch_fill(&checked, kernel, 1, 1, ORDERED_COLLECTIVE_THREADS,
			    0, &arguments, sizeof(arguments));
	*launch_out = checked;
	return STATUS_OK;
}

result_status tp_exchange_wide_kernels_prepare(
	const struct backend_operations *backend, struct device_card *card,
	const char *module, uint32_t form,
	uint32_t kernels_out[TP_EXCHANGE_WIDE_LAUNCHES])
{
	/* the copy-engine form runs no PUBLISH: READY stands in its place */
	static const char *const publishes[] = {
		KERNEL_TP_EXCHANGE_PUBLISH, KERNEL_TP_EXCHANGE_OWNER_PUBLISH,
		KERNEL_TP_EXCHANGE_OWNER_RING_PUBLISH, KERNEL_TP_EXCHANGE_READY,
		KERNEL_TP_EXCHANGE_READY
	};
	static const char *const sums[] = {
		KERNEL_TP_EXCHANGE_SUM, KERNEL_TP_EXCHANGE_OWNER_SUM,
		KERNEL_TP_EXCHANGE_OWNER_RING_SUM,
		KERNEL_TP_EXCHANGE_CE_OWNER_SUM,
		KERNEL_TP_EXCHANGE_CE_OWNER_RING_SUM
	};
	if (backend == NULL || backend->kernel_prepare == NULL ||
	    card == NULL || module == NULL || kernels_out == NULL ||
	    form > TP_EXCHANGE_FORM_CE_OWNER_RING_SUMS)
		return STATUS_INVALID_ARGUMENT;
	const char *const names[TP_EXCHANGE_WIDE_LAUNCHES] = {
		publishes[form], KERNEL_TP_EXCHANGE_READY, sums[form],
		KERNEL_TP_EXCHANGE_DONE
	};
	uint32_t kernels[TP_EXCHANGE_WIDE_LAUNCHES];
	result_status status = STATUS_OK;
	for (uint32_t index = 0;
	     index < TP_EXCHANGE_WIDE_LAUNCHES && status == STATUS_OK; index++)
		status = backend->kernel_prepare(card, module, names[index],
						 TP_EXCHANGE_ARGUMENT_BYTES,
						 &kernels[index]);
	if (status == STATUS_OK)
		for (uint32_t index = 0; index < TP_EXCHANGE_WIDE_LAUNCHES;
		     index++)
			kernels_out[index] = kernels[index];
	return status;
}

result_status tp_exchange_wide_prepare(
	const struct ordered_push_description *description, uint32_t layer,
	uint32_t layer_count, uint32_t row_elements,
	const uint32_t kernels[TP_EXCHANGE_WIDE_LAUNCHES], uint32_t form,
	struct kernel_launch launches_out[TP_EXCHANGE_WIDE_LAUNCHES])
{
	static const uint32_t blocks[TP_EXCHANGE_WIDE_LAUNCHES] = {
		TP_EXCHANGE_WIDE_BLOCKS, 1u, TP_EXCHANGE_WIDE_BLOCKS, 1u
	};
	if (kernels == NULL || launches_out == NULL || description == NULL)
		return STATUS_INVALID_ARGUMENT;
	const struct ordered_push_arguments *const arguments =
		&description->arguments;
	/* the owner forms: direct routes, the 16-byte vectors of every array they touch; the ring's four ranks and
	 * wire */
	if (form > TP_EXCHANGE_FORM_CE_OWNER_RING_SUMS ||
	    (form == TP_EXCHANGE_FORM_CE_OWNER_SUMS &&
	     (arguments->payload_format != ORDERED_PUSH_BF16 ||
	      arguments->rank_count == 0 || row_elements == 0 ||
	      arguments->element_count %
			      (arguments->rank_count * row_elements) !=
		      0)) ||
	    ((form == TP_EXCHANGE_FORM_OWNER_RING_SUMS ||
	      form == TP_EXCHANGE_FORM_CE_OWNER_RING_SUMS) &&
	     (arguments->rank_count != TP_EXCHANGE_OWNER_RING_RANKS ||
	      arguments->payload_format != ORDERED_PUSH_BF16)) ||
	    (form != TP_EXCHANGE_FORM_PUSH &&
	     (arguments->incoming_host_mask != 0 ||
	      (arguments->region_offset | arguments->input_offset |
	       arguments->output_offset | arguments->inbox_offset |
	       arguments->inbox_rank_stride | arguments->parity_stride) %
			      TP_EXCHANGE_OWNER_ALIGNMENT !=
		      0)))
		return STATUS_INVALID_ARGUMENT;
	struct kernel_launch launches[TP_EXCHANGE_WIDE_LAUNCHES];
	result_status status = STATUS_OK;
	for (uint32_t index = 0;
	     index < TP_EXCHANGE_WIDE_LAUNCHES && status == STATUS_OK;
	     index++) {
		status = tp_exchange_prepare(description, layer, layer_count,
					     row_elements, kernels[index],
					     &launches[index]);
		if (status == STATUS_OK)
			launches[index].grid[0] = blocks[index];
	}
	if (status == STATUS_OK)
		for (uint32_t index = 0; index < TP_EXCHANGE_WIDE_LAUNCHES;
		     index++)
			launches_out[index] = launches[index];
	return status;
}

/* The branch of copy `index` of count that run beside one another: the first ones on side runs, the last on the main
 * run, which the launch behind them joins. */
static uint32_t copy_branch(uint32_t index, uint32_t count)
{
	return count == 1u	   ? LAUNCH_CHAIN :
	       index + 1u == count ? LAUNCH_RESUME :
	       index == 0	   ? LAUNCH_SIDE :
				     LAUNCH_SIDE_MORE;
}

result_status tp_exchange_copies_prepare(
	const struct ordered_push_arguments *arguments,
	const struct tp_exchange_range *ranges, uint32_t range_count,
	bool is_forked, uint32_t capacity, struct kernel_launch *launches_out,
	uint32_t *count_out)
{
	if (arguments == NULL || ranges == NULL || launches_out == NULL ||
	    count_out == NULL || arguments->rank_count == 0 ||
	    arguments->rank_count > ORDERED_COLLECTIVE_MAXIMUM_RANKS ||
	    arguments->rank >= arguments->rank_count)
		return STATUS_INVALID_ARGUMENT;
	const uint32_t rank_count = arguments->rank_count;
	uint64_t copies = 0;
	for (uint32_t range = 0; range < range_count; range++)
		for (uint32_t rank = 0; rank < rank_count; rank++)
			copies += ranges[range].byte_count[rank] != 0 ? 1u : 0u;
	if (copies > capacity ||
	    (is_forked && copies > LAUNCH_MOST_SIDE_RUNS + 1u))
		return STATUS_INVALID_ARGUMENT;
	uint32_t count = 0;
	for (uint32_t step = 1; step <= rank_count; step++) {
		const uint32_t rank = (arguments->rank + step) % rank_count;
		const uint64_t word =
			rank == arguments->rank ?
				EXCHANGE_OWN_ARENA :
				arguments->peer_table_offset +
					offsetof(struct ordered_collective_peer,
						 arena_address) +
					rank * sizeof(struct ordered_collective_peer);
		for (uint32_t range = 0; range < range_count; range++) {
			if (ranges[range].byte_count[rank] == 0)
				continue;
			const struct exchange_copy_arguments copy = {
				{ EXCHANGE_OWN_ARENA,
				  ranges[range].source[rank] },
				{ word, ranges[range].destination[rank] },
				ranges[range].byte_count[rank]
			};
			struct kernel_launch launch = {
				.kernel = BACKEND_COPY,
				.argument_byte_count = sizeof(copy),
				.branch =
					is_forked ?
						copy_branch(count,
							    (uint32_t)copies) :
						LAUNCH_CHAIN
			};
			memcpy(launch.argument, &copy, sizeof(copy));
			launches_out[count++] = launch;
		}
	}
	*count_out = count;
	return STATUS_OK;
}
