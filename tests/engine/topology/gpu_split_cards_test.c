/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* gpu_split_cards_select on stand-in machines: the workstation (four CMP 170HX at ordinals 0, 1, 3 and 4, the PRO 6000
 * at 2), a machine of three CMPs, one of five and one whose description fails: TP4_EXL3 takes the four CMPs or is
 * refused, every other split takes every card; the outputs are untouched on a refusal. No card is opened. */
#include <stdio.h>
#include <string.h>

#include "engine/topology/gpu_splits.h"
#include "engine/topology/machine_topology.h"

#define MACHINE_SLOTS 5u
#define UNTOUCHED 0xA5u /* each byte of an output not written */
#define UNTOUCHED_WORD 0xA5A5A5A5u
#define FAILING_ORDINAL 3u

static int failures;
static const char *machine_names[MACHINE_SLOTS];
static uint32_t machine_classes[MACHINE_SLOTS];
static uint32_t machine_size, failing_ordinal = UINT32_MAX;

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s\n", what);
		failures++;
	}
}

MUST_CHECK static result_status
describe(uint32_t ordinal, struct card_description_record *description_out)
{
	if (ordinal >= machine_size || ordinal == failing_ordinal)
		return STATUS_DEVICE_ERROR;
	(void)snprintf(description_out->name, sizeof(description_out->name),
		       "%s", machine_names[ordinal]);
	description_out->arithmetic_class = machine_classes[ordinal];
	return STATUS_OK;
}

static void machine(const char *const *names, const uint32_t *classes,
		    uint32_t size)
{
	for (uint32_t ordinal = 0; ordinal < size; ordinal++) {
		machine_names[ordinal] = names[ordinal];
		machine_classes[ordinal] = classes[ordinal];
	}
	machine_size = size;
}

int main(void)
{
	static const char *const workstation[MACHINE_SLOTS] = {
		"NVIDIA CMP 170HX", "NVIDIA CMP 170HX",
		"NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
		"NVIDIA CMP 170HX", "NVIDIA CMP 170HX"
	};
	static const uint32_t workstation_classes[MACHINE_SLOTS] = {
		ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_120_NATIVE, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_80
	};
	static const char *const five_cmps[MACHINE_SLOTS] = {
		"NVIDIA CMP 170HX", "NVIDIA CMP 170HX", "NVIDIA CMP 170HX",
		"NVIDIA CMP 170HX", "NVIDIA CMP 170HX"
	};
	static const uint32_t five_classes[MACHINE_SLOTS] = {
		ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_80
	};
	struct backend_operations backend = { 0 };
	backend.card_describe = describe;
	const struct gpu_split *const exl3 = &gpu_splits[GPU_SPLIT_TP4_EXL3];
	uint32_t order[BACKEND_MAXIMUM_CARDS], count = UNTOUCHED;
	(void)memset(order, UNTOUCHED, sizeof(order));
	machine(workstation, workstation_classes, MACHINE_SLOTS);
	static const uint32_t workstation_cmps[MACHINE_CMP_CARDS] = {
		0, 1, 3, 4
	}; /* the PRO at 2 skipped */
	expect(gpu_split_cards_select(exl3, &backend, MACHINE_SLOTS, order,
				      &count) == STATUS_OK &&
		       count == MACHINE_CMP_CARDS &&
		       memcmp(order, workstation_cmps,
			      sizeof(workstation_cmps)) == 0,
	       "TP4_EXL3 takes the workstation's four CMPs in the backend's order, not its PRO");
	/* TP4_A4NX, TP4_EXL3's engine on an A4NX map, takes the same four CMPs */
	expect(gpu_split_cards_select(&gpu_splits[GPU_SPLIT_TP4_A4NX], &backend,
				      MACHINE_SLOTS, order,
				      &count) == STATUS_OK &&
		       count == MACHINE_CMP_CARDS &&
		       memcmp(order, workstation_cmps,
			      sizeof(workstation_cmps)) == 0,
	       "TP4_A4NX takes the workstation's four CMPs as TP4_EXL3 does");
	for (uint32_t split = 0; split < GPU_SPLITS; split++) {
		if (gpu_splits[split].card_count == MACHINE_CMP_CARDS)
			continue;
		count = UNTOUCHED;
		const bool every =
			gpu_split_cards_select(&gpu_splits[split], &backend,
					       MACHINE_SLOTS, order,
					       &count) == STATUS_OK &&
			count == MACHINE_SLOTS;
		for (uint32_t card = 0; every && card < MACHINE_SLOTS; card++)
			expect(order[card] == card,
			       "every card in the backend's order");
		expect(every, "every other split takes every card");
	}
	machine(workstation, workstation_classes, MACHINE_CMP_CARDS - 1u);
	count = UNTOUCHED;
	(void)memset(order, UNTOUCHED, sizeof(order));
	expect(gpu_split_cards_select(exl3, &backend, MACHINE_CMP_CARDS - 1u,
				      order, &count) == STATUS_UNSUPPORTED &&
		       count == UNTOUCHED && order[0] == UNTOUCHED_WORD,
	       "fewer than four CMPs: TP4_EXL3 refused, the outputs untouched");
	machine(five_cmps, five_classes, MACHINE_SLOTS);
	expect(gpu_split_cards_select(exl3, &backend, MACHINE_SLOTS, order,
				      &count) == STATUS_UNSUPPORTED &&
		       count == UNTOUCHED,
	       "more than four CMPs: refused");
	machine(workstation, workstation_classes, MACHINE_SLOTS);
	failing_ordinal = FAILING_ORDINAL;
	expect(gpu_split_cards_select(exl3, &backend, MACHINE_SLOTS, order,
				      &count) == STATUS_DEVICE_ERROR &&
		       count == UNTOUCHED,
	       "a description that fails is the refusal");
	failing_ordinal = UINT32_MAX;
	expect(gpu_split_cards_select(NULL, &backend, MACHINE_SLOTS, order,
				      &count) == STATUS_INVALID_ARGUMENT &&
		       gpu_split_cards_select(exl3, NULL, MACHINE_SLOTS, order,
					      &count) ==
			       STATUS_INVALID_ARGUMENT &&
		       gpu_split_cards_select(exl3, &backend, MACHINE_SLOTS,
					      NULL, &count) ==
			       STATUS_INVALID_ARGUMENT &&
		       gpu_split_cards_select(exl3, &backend, MACHINE_SLOTS,
					      order, NULL) ==
			       STATUS_INVALID_ARGUMENT &&
		       gpu_split_cards_select(
			       exl3, &backend, BACKEND_MAXIMUM_CARDS + 1u,
			       order, &count) == STATUS_INVALID_ARGUMENT &&
		       count == UNTOUCHED,
	       "a missing argument or too many cards: refused");
	(void)printf("%s\n", failures == 0 ? "gpu_split_cards_test: PASS" :
					     "gpu_split_cards_test: FAIL");
	return failures == 0 ? 0 : 1;
}
