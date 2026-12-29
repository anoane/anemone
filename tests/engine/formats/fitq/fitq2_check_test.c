/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* fitq2_check.h over shards this test writes: each is read once and known afterwards by its receipt; a file written
 * to, one cut short and one with a flipped bit are found; without receipts every start reads; the receipts' folder is
 * made with its parent; and each fault. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/sha256.h"
#include "engine/formats/fitq/fitq2_check.h"

#define PATH_BYTES 256u
#define SHARDS 5u
#define MOST_BYTES 9000000u /* more than one read */
#define BLOCK_BYTES 4096u
#define SHORT_BYTES 100u
#define UNEVEN_BYTES 70000u
#define THREADS 3u
#define LONGEST 2u /* the shard of MOST_BYTES */
#define LAST (SHARDS - 1u)
#define ABSENT 3u /* the shard that is not in the folder */
#define PRESENT (SHARDS - 1u)
#define FLIPPED 8999000u
#define STEP 2654435761u
#define TOP_BYTE 24u
#define MOST_FAULT_CALLS 64u

static int failures;
static char folder[] = "/tmp/anemone_fitq2_check_XXXXXX";
static char receipts[PATH_BYTES], paths[SHARDS][PATH_BYTES];
static char problem[FITQ2_PROBLEM_BYTES];
static unsigned char bytes[MOST_BYTES];
static struct fitq2_shard shards[SHARDS] = {
	{ .file_name = "a", .byte_count = 1u },
	{ .file_name = "b", .byte_count = BLOCK_BYTES },
	{ .file_name = "c", .byte_count = MOST_BYTES },
	{ .file_name = "d", .byte_count = SHORT_BYTES },
	{ .file_name = "e", .byte_count = UNEVEN_BYTES }
};
static const struct fitq2_container container = { .shards = shards,
						  .shard_count = SHARDS };
static struct fitq2_check_request request = { .container = &container,
					      .folder = folder,
					      .receipts_path = receipts,
					      .thread_count = THREADS };

static void expect(bool condition, const char *what)
{
	if (!condition) {
		(void)fprintf(stderr, "FAILED: %s (%s)\n", what, problem);
		failures++;
	}
}

static void file_written(uint32_t shard)
{
	FILE *const file = fopen(paths[shard], "wb");
	bool is_written = file != NULL;
	if (file != NULL) {
		is_written = fwrite(bytes, (size_t)shards[shard].byte_count, 1,
				    file) == 1u;
		is_written = fclose(file) == 0 && is_written;
	}
	expect(is_written, paths[shard]);
}

/* A check that ends well, having read and known so many. */
static void checked(uint32_t read_count, uint32_t known_count, bool is_kept,
		    const char *what)
{
	struct fitq2_check_summary summary = { 0 };
	problem[0] = '\0';
	expect(fitq2_shards_check(&request, &summary, problem) == STATUS_OK &&
		       summary.read_count == read_count &&
		       summary.known_count == known_count &&
		       summary.receipts_kept == is_kept,
	       what);
}

static void refused(result_status expected, const char *what)
{
	struct fitq2_check_summary summary = { .read_count = SHARDS };
	problem[0] = '\0';
	expect(fitq2_shards_check(&request, &summary, problem) == expected &&
		       summary.read_count == SHARDS && problem[0] != '\0',
	       what);
}

#if CHECKING_HOOKS_ENABLED
static void faults_checked(const char *point, result_status expected)
{
	uint64_t call = 0;
	bool is_right = true, has_fired = true;
	request.receipts_path = NULL;
	while (is_right && has_fired && call < MOST_FAULT_CALLS) {
		struct fitq2_check_summary summary = { 0 };
		is_right = fault_arm(point, ++call);
		const result_status status =
			fitq2_shards_check(&request, &summary, problem);
		has_fired = fault_disarm() >= call;
		/* a thread without its memory may find no shard left to read */
		is_right = is_right && (status == STATUS_OK ||
					(has_fired && status == expected));
	}
	expect(is_right && !has_fired && call > 1u, point);
	request.receipts_path = receipts;
}
#endif

int main(void)
{
	for (uint32_t at = 0; at < MOST_BYTES; at++)
		bytes[at] = (unsigned char)(at * STEP >> TOP_BYTE);
	expect(mkdtemp(folder) != NULL, "a folder");
	(void)snprintf(receipts, sizeof(receipts), "%s/new/kept/receipts",
		       folder);
	for (uint32_t shard = 0; shard < SHARDS; shard++) {
		(void)snprintf(paths[shard], sizeof(paths[shard]), "%s/%s",
			       folder, shards[shard].file_name);
		expect(sha256_of(bytes, (size_t)shards[shard].byte_count,
				 shards[shard].sha256) == STATUS_OK,
		       "a digest");
		shards[shard].is_present = shard != ABSENT;
		if (shard != ABSENT)
			file_written(shard);
	}
	checked(PRESENT, 0, true, "every shard that is there is read once");
	checked(0, PRESENT, true, "and is known from then on");
	file_written(0);
	checked(1u, PRESENT - 1u, true, "a file written anew is read again");
	static const bool one[SHARDS] = { [1] = true };
	request.needed = one;
	checked(0, 1u, true, "the shards asked for alone");
	static const bool absent[SHARDS] = { [ABSENT] = true };
	request.needed = absent;
	refused(STATUS_INPUT_OUTPUT_ERROR, "a shard asked for and not there");
	request.needed = NULL;
	request.receipts_path = NULL;
	checked(PRESENT, 0, false, "without receipts every start reads");
	request.receipts_path = receipts;
	bytes[FLIPPED] ^= 1u;
	file_written(LONGEST);
	refused(STATUS_CORRUPT_PACK, "a flipped bit is found");
	refused(STATUS_CORRUPT_PACK, "and has no receipt");
	bytes[FLIPPED] ^= 1u;
	file_written(LONGEST);
	expect(truncate(paths[LAST], 1) == 0, "a file cut short");
	refused(STATUS_INPUT_OUTPUT_ERROR, "a file that ends before its size");
	file_written(LAST);
#if CHECKING_HOOKS_ENABLED
	faults_checked("fitq2_check_memory", STATUS_OUT_OF_MEMORY);
	faults_checked("fitq2_check_read", STATUS_INPUT_OUTPUT_ERROR);
#endif
	for (uint32_t shard = 0; shard < SHARDS; shard++)
		expect(shard == ABSENT || unlink(paths[shard]) == 0,
		       "a shard removed");
	expect(unlink(receipts) == 0, "the receipts removed");
	*strrchr(receipts, '/') = '\0';
	expect(rmdir(receipts) == 0, "the receipts' folder removed");
	*strrchr(receipts, '/') = '\0';
	expect(rmdir(receipts) == 0 && rmdir(folder) == 0,
	       "its parent, made with it, and the shards' folder removed");
	(void)printf("%s\n", failures == 0 ? "fitq2_check_test: PASS" :
					     "fitq2_check_test: FAIL");
	return failures == 0 ? 0 : 1;
}
