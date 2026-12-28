/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* kernel_limits.c: the launches of the host memory backend's cards against their modules (kernel_limits.h). */
#include "support/kernel_limits.h"

#include <elf.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "engine/backend/cuda/backend_cuda_kernel_images.h"
#include "support/host_memory_backend.h"

#define NAME_BYTES (2u * TEST_HOST_MEMORY_BACKEND_FUNCTION_NAME_CAPACITY)
#define ADDRESS_BYTES 8u /* the arena's, behind the record, on a multiple */
/* .nv.info: attributes of a format, a number and 16 bits: a value, or the bytes of what follows */
#define FORMAT_SIZED 4u
#define ATTRIBUTE_PARAMETER_BYTES 0x19u
#define ATTRIBUTE_MOST_THREADS 0x05u

enum { COLUMNS, LINES, DEPTH }; /* the dimensions of a grid and a block */

struct attribute {
	uint8_t format, number;
	uint16_t value;
};
struct kernel_limits {
	uint64_t shared_bytes;
	uint32_t parameter_bytes;
	uint32_t threads[LAUNCH_DIMENSIONS];
	bool is_known;
};

static const struct card_class {
	uint32_t arithmetic_class, shared_bytes;
	const char *architecture;
} card_classes[] = {
	{ ARITHMETIC_CLASS_SM_80,
	  TEST_HOST_MEMORY_BACKEND_MOST_DYNAMIC_SHARED_BYTES_SM_80, "sm_80" },
	{ ARITHMETIC_CLASS_SM_120,
	  TEST_HOST_MEMORY_BACKEND_MOST_DYNAMIC_SHARED_BYTES_SM_120, "sm_120a" }
};

static const struct card_class *class_of(uint32_t card)
{
	struct card_description_record description;
	if (test_host_memory_backend.card_describe(card, &description) !=
	    STATUS_OK)
		return NULL;
	for (uint32_t at = 0;
	     at < sizeof(card_classes) / sizeof(card_classes[0]); at++)
		if (card_classes[at].arithmetic_class ==
		    description.arithmetic_class)
			return &card_classes[at];
	return NULL;
}

/* A module's section of that name; false where it has none */
static bool section_find(const struct cuda_kernel_image *image,
			 const char *prefix, const char *function,
			 Elf64_Shdr *section_out)
{
	char name[NAME_BYTES];
	Elf64_Ehdr head;
	Elf64_Shdr names;
	(void)snprintf(name, sizeof(name), "%s%s", prefix, function);
	memcpy(&head, image->bytes, sizeof(head));
	const unsigned char *const sections = image->bytes + head.e_shoff;
	memcpy(&names, sections + (size_t)head.e_shstrndx * sizeof(names),
	       sizeof(names));
	for (uint32_t at = 0; at < head.e_shnum; at++) {
		memcpy(section_out, sections + (size_t)at * sizeof(names),
		       sizeof(*section_out));
		if (strcmp((const char *)image->bytes + names.sh_offset +
				   section_out->sh_name,
			   name) == 0)
			return true;
	}
	return false;
}

static struct kernel_limits
limits_of(const char *architecture,
	  const struct test_host_memory_backend_kernel *kernel)
{
	/* a function built without bounds takes what a card does */
	struct kernel_limits limits = {
		.threads = { TEST_HOST_MEMORY_BACKEND_MOST_THREADS_PER_BLOCK,
			     1u, 1u }
	};
	const struct cuda_kernel_image *image = NULL;
	for (uint32_t at = 0; at < cuda_kernel_image_count && image == NULL;
	     at++)
		if (strcmp(cuda_kernel_images[at].architecture, architecture) ==
			    0 &&
		    strcmp(cuda_kernel_images[at].kernel_name,
			   kernel->kernel_file_name) == 0)
			image = &cuda_kernel_images[at];
	Elf64_Shdr section;
	if (image == NULL ||
	    !section_find(image, ".nv.info.", kernel->function_name, &section))
		return limits;
	const unsigned char *next = image->bytes + section.sh_offset,
			    *const end = next + section.sh_size;
	while (next < end) {
		struct attribute attribute;
		memcpy(&attribute, next, sizeof(attribute));
		next += sizeof(attribute);
		if (attribute.number == ATTRIBUTE_PARAMETER_BYTES)
			limits.parameter_bytes = attribute.value;
		if (attribute.number == ATTRIBUTE_MOST_THREADS)
			memcpy(limits.threads, next, sizeof(limits.threads));
		next += attribute.format == FORMAT_SIZED ? attribute.value : 0u;
	}
	if (section_find(image, ".nv.shared.", kernel->function_name, &section))
		limits.shared_bytes = section.sh_size;
	limits.is_known = limits.parameter_bytes != 0;
	return limits;
}

static bool launch_fits(const struct kernel_launch *launch,
			const struct kernel_limits *limits,
			uint32_t most_shared_bytes)
{
	static const uint32_t most_grid[LAUNCH_DIMENSIONS] = {
		TEST_HOST_MEMORY_BACKEND_MOST_GRID_X,
		TEST_HOST_MEMORY_BACKEND_MOST_GRID_Y_Z,
		TEST_HOST_MEMORY_BACKEND_MOST_GRID_Y_Z
	};
	uint64_t threads = 1, most_threads = 1;
	bool fits = limits->is_known &&
		    (launch->argument_byte_count + ADDRESS_BYTES - 1u) /
					    ADDRESS_BYTES * ADDRESS_BYTES +
				    ADDRESS_BYTES ==
			    limits->parameter_bytes &&
		    limits->shared_bytes + launch->dynamic_shared_byte_count <=
			    most_shared_bytes;
	for (uint32_t dimension = 0; dimension < LAUNCH_DIMENSIONS;
	     dimension++) {
		threads *= launch->block[dimension];
		most_threads *= limits->threads[dimension];
		fits = fits && launch->grid[dimension] != 0 &&
		       launch->grid[dimension] <= most_grid[dimension];
	}
	return fits && threads != 0 && threads <= most_threads &&
	       threads <= TEST_HOST_MEMORY_BACKEND_MOST_THREADS_PER_BLOCK;
}

bool test_launches_fit(const char *what, uint32_t card,
		       const struct kernel_launch *launches, uint32_t count)
{
	static struct kernel_limits kernels[BACKEND_MAXIMUM_KERNELS];
	const struct card_class *const card_class = class_of(card);
	memset(kernels, 0, sizeof(kernels));
	for (uint32_t at = 0; at < count; at++) {
		const struct kernel_launch *const launch = &launches[at];
		struct test_host_memory_backend_kernel kernel = { 0 };
		if (launch->kernel == BACKEND_COPY)
			continue;
		if (card_class == NULL ||
		    !test_host_memory_backend_kernel_of(card, launch->kernel,
							&kernel)) {
			(void)printf("%s: card %" PRIu32 ", launch %" PRIu32
				     ": no kernel of the card\n",
				     what, card, at);
			return false;
		}
		struct kernel_limits *const limits = &kernels[launch->kernel];
		if (!limits->is_known)
			*limits = limits_of(card_class->architecture, &kernel);
		if (launch_fits(launch, limits, card_class->shared_bytes))
			continue;
		(void)printf(
			"%s: card %" PRIu32 ", launch %" PRIu32
			", %s for %s: a grid of %" PRIu32 " by %" PRIu32
			" by %" PRIu32 ", blocks of %" PRIu32 " by %" PRIu32
			" by %" PRIu32 " threads, a record of %" PRIu32
			" bytes, %" PRIu32
			" bytes of dynamic shared memory; the function takes %" PRIu32
			" bytes with the address, %" PRIu32 " by %" PRIu32
			" by %" PRIu32 " threads and has %" PRIu64
			" bytes of static shared memory of %" PRIu32 "\n",
			what, card, at, kernel.function_name,
			card_class->architecture, launch->grid[COLUMNS],
			launch->grid[LINES], launch->grid[DEPTH],
			launch->block[COLUMNS], launch->block[LINES],
			launch->block[DEPTH], launch->argument_byte_count,
			launch->dynamic_shared_byte_count,
			limits->parameter_bytes, limits->threads[COLUMNS],
			limits->threads[LINES], limits->threads[DEPTH],
			limits->shared_bytes, card_class->shared_bytes);
		return false;
	}
	return true;
}
