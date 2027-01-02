/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_fitq2.c: a FITQ 2.0 folder beside the original weights (GPU splits TP4_FITQ2, PP5_FITQ2 and PP4_FITQ2):
 * --fitq2_dir, and the pack the two are read as (fitq2_pack.h), which storage_snapshot then serves in the original
 * pack's place.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hooks.h"
#include "common/sha256.h"
#include "engine/formats/fitq/fitq2_check.h"
#include "engine/formats/fitq/fitq2_container.h"
#include "engine/formats/fitq/fitq2_pack.h"
#include "engine/formats/snapshot/overlay_pack.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/storage/io/storage_snapshot.h"
#include "engine/storage/load/tp_load.h"
#include "engine/storage/replicas/storage_prepare.h"
#include "engine/topology/gpu_splits.h"
#include "models/model_options.h"
#include "models/model_registry.h"
#include "models/model_snapshot.h"
#include "cli.h"

#include "cli_state.h"

#define FITQ2_OPTION "--fitq2_dir="
#define FITQ2_FOLDER "fitq2" /* of --model_dir */
#define FITQ2_A8_BLOCK 128u /* the activation blocks the kernels quantize */
#define CHECK_THREADS 16u /* a shard each: near one NVMe drive's rate */
#define BYTES_PER_GB 1e9
#define DIGEST_HEAD_BYTES 8u /* of weights_sha256, in the start line */
#define HEX_DIGITS_PER_BYTE 2u
#define LAYERS_TEXT_BYTES 256u
#define BYTES_PER_GIB 1073741824.0
#define MILLIBITS_A_BIT 1000.0

/* The folder, then further ones that hold copies of some of its shards; NULL: --model_dir's */
static char *folders[STORAGE_MAXIMUM_COPIES];
static char *folders_text;
static uint32_t folder_count;
static struct snapshot_pack *fitq2_source;
/* The original pack and its copies: what disk Engram tables are read from */
static const char *original_paths[STORAGE_MAXIMUM_COPIES];
static char original_found[STORAGE_MAXIMUM_COPIES][REPLICA_PATH_CAPACITY];
static uint32_t original_count;

bool take_fitq2_dir(const char *argument)
{
	const size_t name_bytes = strlen(FITQ2_OPTION);
	if (strncmp(argument, FITQ2_OPTION, name_bytes) != 0 ||
	    folder_count != 0 || argument[name_bytes] == '\0')
		return false;
	folders_text = strdup(argument + name_bytes);
	for (char *next = folders_text; next != NULL;) {
		char *const comma = strchr(next, ',');
		if (comma != NULL)
			*comma = '\0';
		if (*next == '\0' || folder_count == STORAGE_MAXIMUM_COPIES)
			return false;
		folders[folder_count++] = next;
		next = comma != NULL ? comma + 1 : NULL;
	}
	return folder_count != 0;
}

bool fitq2_dir_is_given(void)
{
	return folder_count != 0;
}

bool fitq2_split_selected(void)
{
	return gpu_splits[execution_placement].weights_family == WEIGHTS_FITQ2;
}

bool fitq2_source_is_open(void)
{
	return fitq2_source != NULL;
}

uint32_t fitq2_original_paths(const char *const **paths_out)
{
	*paths_out = original_paths;
	return original_count;
}

/* The stages tune the pack that supplies the host tables. The combined pack has its own size and digest. */
const struct pack_header *table_source_header(void)
{
	return fitq2_source != NULL &&
			       fitq2_source->table_source.file_byte_count != 0 ?
		       &fitq2_source->table_source :
		       pack_header_of(pack);
}

/* The layers whose on-demand units the choice names, as ranges. */
static void layers_write(const struct pack_record *base,
			 const bool *unit_is_original, bool original,
			 char text[LAYERS_TEXT_BYTES])
{
	const struct pack_unit_record_2 *const units = pack_units_of(base);
	uint32_t first = PACK_NO_LAYER, last = PACK_NO_LAYER;
	size_t used = 0;
	text[0] = '\0';
	for (uint32_t unit = 0; unit <= pack_header_of(base)->unit_count;
	     unit++) {
		const bool is_end = unit == pack_header_of(base)->unit_count;
		const uint32_t layer = is_end ? PACK_NO_LAYER :
						units[unit].layer_index;
		if (!is_end &&
		    (units[unit].unit_kind != PLACEMENT_UNIT_ON_DEMAND ||
		     layer == PACK_NO_LAYER || layer == last ||
		     unit_is_original[unit] != original))
			continue;
		if (first != PACK_NO_LAYER && layer != last + 1u) {
			used += (size_t)snprintf(
				text + used, LAYERS_TEXT_BYTES - used,
				first == last ? "%s%" PRIu32 :
						"%s%" PRIu32 "..%" PRIu32,
				used == 0 ? "" : ", ", first, last);
			used = used < LAYERS_TEXT_BYTES ?
				       used :
				       LAYERS_TEXT_BYTES - 1u;
			first = PACK_NO_LAYER;
		}
		first = first == PACK_NO_LAYER ? layer : first;
		last = layer;
	}
}

static enum fitq2_dense_source dense_source(void)
{
	return model_options()->fitq2_dense == NULL ?
		       FITQ2_DENSE_ORIGINAL :
		       model_options()->fitq2_dense();
}

/* Which unit keeps the original weights: the routed experts of a layer from the split's on, and what is no routed
 * expert unless the folder is to give that too, the n-gram tables apart from the rest (model_options.h). */
MUST_CHECK static result_status
units_choose(const struct pack_record *base,
	     const struct fitq2_container *container, bool for_fit_only,
	     bool **unit_is_original_out)
{
	const uint32_t unit_count = pack_header_of(base)->unit_count;
	const uint32_t millibits = fitq2_container_millibits(container);
	bool is_by_folder = false;
	const uint32_t original_from =
		model_options()->fitq2_original_from != NULL ?
			model_options()->fitq2_original_from(millibits,
							     &is_by_folder) :
			PACK_NO_LAYER;
	if (is_by_folder && !for_fit_only)
		(void)fprintf(
			stderr,
			"fitq2: --fitq2_original_from=%" PRIu32
			" by the folder: its matrices hold %.2f bits a weight\n",
			original_from, (double)millibits / MILLIBITS_A_BIT);
	const bool is_dense_original = dense_source() == FITQ2_DENSE_ORIGINAL;
	const bool is_table_original = model_options()->fitq2_tables == NULL ||
				       !model_options()->fitq2_tables();
	bool *const choice = calloc(unit_count, sizeof(**unit_is_original_out));
	if (choice == NULL)
		return STATUS_OUT_OF_MEMORY;
	for (uint32_t unit = 0; unit < unit_count; unit++) {
		const struct pack_unit_record_2 *const record =
			&pack_units_of(base)[unit];
		choice[unit] = record->unit_kind == PLACEMENT_UNIT_ON_DEMAND ?
				       record->layer_index >= original_from :
			       record->unit_kind == PLACEMENT_UNIT_HOST_ONLY ?
				       is_table_original :
				       is_dense_original;
	}
	*unit_is_original_out = choice;
	return STATUS_OK;
}

/* The folder is one of the model served, with the activation blocks the kernels have. */
MUST_CHECK static result_status
container_fits(const struct fitq2_container *container, char *problem)
{
	const struct model_snapshot *const model = model_chosen->snapshot;
	const bool is_model =
		container->model_type != NULL && model != NULL &&
		model->fitq2.place != NULL &&
		strcmp(container->model_type, model->fitq2.model_type) == 0;
	if (is_model && container->a8_block_size == FITQ2_A8_BLOCK)
		return STATUS_OK;
	(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES,
		       is_model ? "%s holds activation blocks of %" PRIu32
				  " inputs: this build has kernels for 128" :
				  "%s holds another model (%" PRIu32
				  " a8 inputs)",
		       folders[0], container->a8_block_size);
	return STATUS_UNSUPPORTED;
}

/* Where a folder's file of that name is; false: it has none there. */
static bool file_in(const char *folder, const char *file_name,
		    char path[REPLICA_PATH_CAPACITY])
{
	const int length = snprintf(path, REPLICA_PATH_CAPACITY, "%s/%s",
				    folder, file_name);
	return length > 0 && length < REPLICA_PATH_CAPACITY &&
	       access(path, F_OK) == 0;
}

/* Every shard of every folder against the manifest's digests, unless an earlier start did so (fitq2_check.h); the
 * receipts stand beside the storage profile. */
MUST_CHECK static result_status
folders_check(const struct fitq2_container *container, char *problem)
{
	const char *const config = getenv("XDG_CONFIG_HOME"),
			  *const home = getenv("HOME");
	char receipts[REPLICA_PATH_CAPACITY], path[REPLICA_PATH_CAPACITY];
	char reason[FITQ2_PROBLEM_BYTES] = "";
	const bool has_config = config != NULL && config[0] != '\0';
	const int length =
		snprintf(receipts, sizeof(receipts), "%s%s/anemone/%s",
			 has_config   ? config :
			 home != NULL ? home :
					"",
			 has_config ? "" : "/.config", "fitq2-checked.txt");
	const bool has_receipts = (has_config || home != NULL) && length > 0 &&
				  (size_t)length < sizeof(receipts);
	bool *const needed =
		calloc((size_t)container->shard_count + 1u, sizeof(*needed));
	result_status status = needed == NULL ? STATUS_OUT_OF_MEMORY :
						STATUS_OK;
	for (uint32_t folder = 0; status == STATUS_OK && folder < folder_count;
	     folder++) {
		const double began = monotonic_seconds();
		struct fitq2_check_summary summary = { .read_count = 0 };
		for (uint32_t shard = 0; shard < container->shard_count;
		     shard++)
			needed[shard] = file_in(
				folders[folder],
				container->shards[shard].file_name, path);
		const struct fitq2_check_request request = {
			.container = container,
			.folder = folders[folder],
			.needed = needed,
			.receipts_path = has_receipts ? receipts : NULL,
			.thread_count = CHECK_THREADS
		};
		status = fitq2_shards_check(&request, &summary, reason);
		if (status != STATUS_OK)
			(void)snprintf(problem, SNAPSHOT_PROBLEM_BYTES, "%.*s",
				       (int)SNAPSHOT_PROBLEM_BYTES - 1, reason);
		else if (summary.read_count != 0)
			(void)fprintf(
				stderr,
				"fitq2: %" PRIu32
				" shards of %s have the manifest's sha256: %.1f GB in %.1f s%s\n",
				summary.read_count, folders[folder],
				(double)summary.read_bytes / BYTES_PER_GB,
				monotonic_seconds() - began,
				summary.receipts_kept ?
					"; the next start knows them by size, time and inode" :
					"; no receipt could be kept: the next start checks them again");
		else
			(void)fprintf(
				stderr,
				"fitq2: %" PRIu32
				" shards of %s checked by an earlier start\n",
				summary.known_count, folders[folder]);
	}
	free(needed);
	return status;
}

/* The files' further places: the original pack's copies, given or found, and what the other folders hold of the
 * container's shards. */
MUST_CHECK static result_status copies_locate(uint32_t base_file_count,
					      char *problem)
{
	result_status status = STATUS_OK;
	const bool is_flat = base_file_count == 1u;
	for (uint32_t copy = 1;
	     is_flat && status == STATUS_OK && copy < original_count; copy++)
		status = snapshot_pack_locate(fitq2_source, copy, 0,
					      original_paths[copy], problem);
	for (uint32_t copy = 1; status == STATUS_OK && copy < folder_count;
	     copy++)
		for (uint32_t file = base_file_count;
		     status == STATUS_OK &&
		     file < fitq2_source->folder.file_count;
		     file++) {
			const char *const path =
				fitq2_source->folder.files[file].path;
			char other[REPLICA_PATH_CAPACITY];
			if (file_in(folders[copy], strrchr(path, '/') + 1,
				    other))
				status = snapshot_pack_locate(fitq2_source,
							      copy, file, other,
							      problem);
		}
	return status;
}

static void source_print(const struct fitq2_container *container,
			 const struct fitq2_pack_summary *summary,
			 const struct pack_record *base,
			 const bool *unit_is_original, double seconds)
{
	char from_folder[LAYERS_TEXT_BYTES], original[LAYERS_TEXT_BYTES];
	char digest[DIGEST_HEAD_BYTES * HEX_DIGITS_PER_BYTE + 1u] = "";
	for (uint32_t byte = 0; byte < DIGEST_HEAD_BYTES; byte++)
		(void)snprintf(digest + (size_t)byte * HEX_DIGITS_PER_BYTE,
			       sizeof(digest) -
				       (size_t)byte * HEX_DIGITS_PER_BYTE,
			       "%02x", container->weights_sha256[byte]);
	layers_write(base, unit_is_original, false, from_folder);
	layers_write(base, unit_is_original, true, original);
	(void)fprintf(
		stderr,
		"fitq2: the routed experts of layers %s come from %s: %" PRIu32
		" matrices, %.2f GiB, weights %s, described in %.2f s\n",
		from_folder, folders[0], summary->on_demand.matrix_count,
		(double)summary->on_demand.byte_count / BYTES_PER_GIB, digest,
		seconds);
	/* what comes from the folder beside them, and what does not */
	static const struct {
		const char *taken, *left;
	} dense[] = {
		[FITQ2_DENSE_ORIGINAL] = { "",
					   "attention, shared experts, embedding, head" },
		[FITQ2_DENSE_WHOLE] = { "attention, shared experts, n-gram projections, index keys, embedding and head",
					"norms, stream mixes, routers, compressors" },
		[FITQ2_DENSE_NARROWER] = { "shared experts and what else it has in fewer bits than the original",
					   "every other matrix, norms, stream mixes, routers, compressors" },
		[FITQ2_DENSE_NARROWER_UNSHARED] = { "matrices it has in fewer bits than the original",
						    "shared experts, every other matrix, norms, mixes, routers" }
	};
	const enum fitq2_dense_source from = summary->rest.matrix_count != 0 ?
						     dense_source() :
						     FITQ2_DENSE_ORIGINAL;
	if (from != FITQ2_DENSE_ORIGINAL)
		(void)fprintf(stderr,
			      "fitq2: %s come from it too: %" PRIu32
			      " matrices, %.2f GiB (--fitq2_dense=%d)\n",
			      dense[from].taken, summary->rest.matrix_count,
			      (double)summary->rest.byte_count / BYTES_PER_GIB,
			      (int)from);
	if (summary->tables.matrix_count != 0)
		(void)fprintf(
			stderr,
			"fitq2: the Engram tables come from it too: %" PRIu32
			" of code %s, %.2f GiB in blocks (--fitq2_tables=1)\n",
			summary->tables.matrix_count,
			fitq2_code_shape(summary->table_code)->name,
			(double)summary->tables.byte_count / BYTES_PER_GIB);
	(void)fprintf(
		stderr,
		"fitq2: everything else comes from the original weights %s: %s, draft%s%s%s\n",
		original_paths[0], dense[from].left,
		summary->tables.matrix_count != 0 ? "" : " and Engram tables",
		original[0] != '\0' ? ", and the routed experts of layers " :
				      "",
		original);
	for (uint32_t copy = 1; copy < fitq2_source->copy_count; copy++) {
		uint32_t files = 0;
		for (uint32_t file = 0; file < fitq2_source->folder.file_count;
		     file++)
			files +=
				fitq2_source
					->locations[(size_t)(copy - 1u) *
							    fitq2_source->folder
								    .file_count +
						    file]
					.path != NULL;
		(void)fprintf(stderr,
			      "fitq2: copy %" PRIu32 " holds %" PRIu32
			      " of %" PRIu32 " files\n",
			      copy, files, fitq2_source->folder.file_count);
	}
}

/* The original pack as opened, and where its bytes come from. */
struct original_pack {
	const struct storage_operations_record *storage;
	struct storage_reader *reader;
	struct pack_record *pack;
	struct snapshot_pack *flat; /* of a pack's file; else NULL */
	const struct snapshot_pack *bytes;
};

MUST_CHECK static result_status original_open(struct original_pack *original,
					      char *problem)
{
	original->storage = pack_storage();
	if (original->storage == &storage_exl3) {
		(void)snprintf(
			problem, SNAPSHOT_PROBLEM_BYTES,
			"%s is an EXL3 map: a FITQ 2.0 folder stands beside the original pack",
			copy_paths[0]);
		return STATUS_UNSUPPORTED;
	}
	result_status status = original->storage->reader_open(
		copy_paths, copy_count, &original->reader);
	if (status == STATUS_OK)
		status = pack_open_entry(original->storage, original->reader,
					 &original->pack);
	if (status == STATUS_OK && original->storage != &storage_snapshot) {
		status = snapshot_pack_of_file(copy_paths[0], &original->flat,
					       problem);
		original->bytes = original->flat;
	} else {
		original->bytes = storage_snapshot_in_use();
	}
	/* --model_dir's pack is this one, not the one the run serves */
	if (status == STATUS_OK && model_pack != NULL)
		status = model_pack_opened(original->storage, original->reader,
					   pack_header_of(original->pack));
	original_count = 0;
	for (uint32_t copy = 0; status == STATUS_OK && copy < copy_count;
	     copy++)
		original_paths[original_count++] = copy_paths[copy];
	if (status == STATUS_OK && original->flat != NULL &&
	    turbo_load_searches()) {
		const uint32_t found = turbo_load_search(
			copy_paths, copy_count, pack_header_of(original->pack),
			original_found, STORAGE_MAXIMUM_COPIES - copy_count,
			replica_external != 0);
		for (uint32_t copy = 0; copy < found; copy++)
			original_paths[original_count++] = original_found[copy];
	}
	return status;
}

static void original_close(struct original_pack *original)
{
	pack_close(original->pack);
	if (original->reader != NULL)
		original->storage->reader_close(original->reader);
	snapshot_pack_free(original->flat);
}

MUST_CHECK result_status fitq2_source_open(bool for_fit_only)
{
	static const char *served[1];
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	char reason[FITQ2_PROBLEM_BYTES] = "";
	struct original_pack original = { .pack = NULL };
	struct fitq2_container container = { .shard_count = 0 };
	struct fitq2_pack_summary summary = { .base_file_count = 0 };
	bool *unit_is_original = NULL;
	if (!fitq2_split_selected())
		return STATUS_OK;
	if (folder_count == 0) {
		static char beside[REPLICA_PATH_CAPACITY];
		(void)snprintf(beside, sizeof(beside), "%s/" FITQ2_FOLDER,
			       model_dir);
		folders[folder_count++] = beside;
	}
	const double began = monotonic_seconds();
	result_status status = original_open(&original, problem);
	if (status == STATUS_OK) {
		const struct model_snapshot *const model =
			model_chosen->snapshot;
		status = fitq2_container_open(
			folders[0],
			model != NULL ? &model->fitq2.experts : NULL,
			&container, reason);
		if (status != STATUS_OK)
			(void)snprintf(problem, sizeof(problem), "%.*s",
				       (int)sizeof(problem) - 1, reason);
	}
	if (status == STATUS_OK)
		status = container_fits(&container, problem);
	if (status == STATUS_OK && !for_fit_only && folder_count == 1 &&
	    turbo_load != 0) {
		static char found_folders[REPLICAS_MOST][REPLICA_PATH_CAPACITY];
		char digest[SHA256_HEX_BYTES];
		prepare_digest_text(container.weights_sha256, digest);
		FILE *mounts = fopen("/proc/self/mounts", "re");
		uint32_t found = replicas_find_folders(
			mounts, folders[0], digest, replica_external != 0,
			found_folders, REPLICAS_MOST);
		if (mounts != NULL)
			(void)fclose(mounts);
		for (uint32_t index = 0; index < found; index++)
			folders[folder_count++] = found_folders[index];
	}
	if (status == STATUS_OK && !for_fit_only)
		status = folders_check(&container, problem);
	if (status == STATUS_OK)
		status = units_choose(original.pack, &container, for_fit_only,
				      &unit_is_original);
	if (status == STATUS_OK) {
		static const enum fitq2_pack_rest rest_of[] = {
			[FITQ2_DENSE_ORIGINAL] =
				FITQ2_PACK_REST_WHOLE, /* its units are the original's */
			[FITQ2_DENSE_WHOLE] = FITQ2_PACK_REST_WHOLE,
			[FITQ2_DENSE_NARROWER] = FITQ2_PACK_REST_NARROWER,
			[FITQ2_DENSE_NARROWER_UNSHARED] =
				FITQ2_PACK_REST_NARROWER_UNBOUND
		};
		const struct fitq2_pack_request request = {
			.base = original.pack,
			.base_bytes = original.bytes,
			.container = &container,
			.folder = folders[0],
			.model = &model_chosen->snapshot->fitq2,
			.unit_is_original = unit_is_original,
			.rest = rest_of[dense_source()]
		};
		status = fitq2_pack_build(&request, &fitq2_source, &summary,
					  problem);
	}
	if (status == STATUS_OK)
		status = copies_locate(summary.base_file_count, problem);
	if (status == STATUS_OK && !for_fit_only &&
	    tp_load_copy_split != TP_LOAD_SPLIT_SOONEST &&
	    summary.tables.matrix_count == 0) {
		storage_snapshot_balance(fitq2_source, original.pack);
		const struct storage_roles preferred = fitq2_source->preferred;
		if (preferred.host != 0)
			(void)fprintf(
				stderr,
				"turbo load: host tables prefer copy %u, card weights copy %u\n",
				preferred.host, preferred.cards);
	}
	if (status == STATUS_OK) {
		if (!for_fit_only)
			source_print(&container, &summary, original.pack,
				     unit_is_original,
				     monotonic_seconds() - began);
		storage_snapshot_use(fitq2_source, folders[0]);
		served[0] = folders[0];
		copy_paths = served;
		copy_count = 1;
	} else {
		(void)fprintf(stderr, "--fitq2_dir: %s\n",
			      problem[0] != '\0' ? problem :
						   status_text(status));
	}
	free(unit_is_original);
	fitq2_container_close(&container);
	original_close(&original);
	return status;
}

void fitq2_source_close(void)
{
	snapshot_pack_free(fitq2_source);
	fitq2_source = NULL;
	free(folders_text);
	folders_text = NULL;
	folder_count = 0;
}
