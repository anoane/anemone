/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_model_source.c: the model source: its folder, its pack, the pack's storage and family, the descriptor check.
 *
 */
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "models/model_prompt.h"
#include "common/hooks.h"
#include "engine/storage/load/loader.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/runtime/placement/placement.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_fit.h"
#include "engine/storage/io/local_device.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/autotune/storage_autotune.h"
#include "engine/server/server.h"
#include "engine/runtime/placement/session_fit.h"
#include "cli_stats_client.h"
#include "cli_policy.h"
#include "engine/topology/gpu_splits.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/storage/io/storage_snapshot.h"
#include "engine/formats/weights/exl3_storage.h"
#include "engine/library/exl3/exl3_tc_records.h"
#include "cli_model_folder.h"
#include "models/model_registry.h"
#include "models/model_snapshot.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "cli_axes.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "engine/runtime/speculation/draft_lookup.h"
#include "engine/formats/pack/tokenizer_tables_pack.h"
#include "common/json.h"
#include "engine/engram/engram_step.h"
#include "engine/engram/engram_hot.h"
#include "cli.h"
#include "cli_golden_capture.h"

#include "cli_state.h"

static char exl3_map_file[CLI_MODEL_FOLDER_NAME_BYTES] =
	CLI_MODEL_FOLDER_DEFAULT_MAP
		CLI_MODEL_FOLDER_MAP_SUFFIX; /* its file name in the folder */

#define BYTES_PER_GIB 1073741824.0

/* --safetensors_dir: the pack its folder would convert to, kept until every reader is closed */
static struct snapshot_pack *snapshot_source;

/* --weights=original|exl3, --model_dir=FOLDER, --safetensors_dir=FOLDER and --exl3_map=NAME, as every startup option:
 * exact case, no empty value, no repeat. */
bool take_model_source(const char *argument)
{
	static const char weights_option[] = "--weights=",
			  folder_option[] = "--model_dir=",
			  safetensors_option[] = "--safetensors_dir=",
			  map_option[] = "--exl3_map=";
	if (strncmp(argument, weights_option, strlen(weights_option)) == 0 &&
	    weights_family == WEIGHTS_UNSET) {
		const char *const weights = argument + strlen(weights_option);
		weights_family = strcmp(weights, "original") == 0 ?
					 WEIGHTS_ORIGINAL :
				 strcmp(weights, "exl3") == 0 ? WEIGHTS_EXL3 :
								WEIGHTS_UNSET;
		return weights_family != WEIGHTS_UNSET;
	}
	if (strncmp(argument, folder_option, strlen(folder_option)) == 0 &&
	    model_dir == NULL && argument[strlen(folder_option)] != '\0') {
		model_dir = argument + strlen(folder_option);
		return true;
	}
	if (strncmp(argument, safetensors_option, strlen(safetensors_option)) ==
		    0 &&
	    safetensors_dir == NULL &&
	    argument[strlen(safetensors_option)] != '\0') {
		safetensors_dir = argument + strlen(safetensors_option);
		return true;
	}
	/* an empty name is model_folder_map_file's refusal */
	if (strncmp(argument, map_option, strlen(map_option)) == 0 &&
	    exl3_map_name == NULL) {
		exl3_map_name = argument + strlen(map_option);
		return model_folder_map_file(exl3_map_name, exl3_map_file) ==
		       STATUS_OK;
	}
	return false;
}

/* The folder's pack: the EXL3 map for --weights=exl3 or a GPU split of the EXL3 family (TP4_EXL3), otherwise the
 * original pack. */
enum model_file folder_pack_file(void)
{
	return weights_family == WEIGHTS_EXL3 ||
			       (weights_family == WEIGHTS_UNSET &&
				gpu_splits[execution_placement].weights_family ==
					WEIGHTS_EXL3) ?
		       CLI_MODEL_FILE_EXL3 :
		       CLI_MODEL_FILE_ORIGINAL;
}

/* A model file's name in the folder: the EXL3 map's is --exl3_map's, by default model.exl3map, a4nx.exl3map on
 * tp4_a4nx, pp5_a4nx.exl3map (its hybrid map) on pp5_a4nx, fitq.exl3map on tp4_fitq */
static const char *folder_file_name(enum model_file file)
{
	static const char a4nx_map_file[] =
		CLI_MODEL_FOLDER_A4NX_MAP CLI_MODEL_FOLDER_MAP_SUFFIX;
	static const char hybrid_map_file[] =
		CLI_MODEL_FOLDER_PP5_A4NX_MAP CLI_MODEL_FOLDER_MAP_SUFFIX;
	static const char fitq_map_file[] =
		CLI_MODEL_FOLDER_FITQ_MAP CLI_MODEL_FOLDER_MAP_SUFFIX;
	const struct gpu_split *const split = &gpu_splits[execution_placement];
	return file != CLI_MODEL_FILE_EXL3 ? model_file_names[file] :
	       exl3_map_name != NULL	   ? exl3_map_file :
	       execution_placement == GPU_SPLIT_PP5_A4NX ? hybrid_map_file :
	       split->a4nx_map				 ? a4nx_map_file :
	       split->fitq_map				 ? fitq_map_file :
							   exl3_map_file;
}

/* --model_dir, once the arguments are parsed (the parser opens no file): the tables, when the command reads them, and
 * the pack from the folder (folder_pack_file, by its name there). */
MUST_CHECK result_status model_folder_files(bool reads_tables)
{
	static const char *pack_paths[1];
	const enum model_file pack_file = folder_pack_file();
	result_status status =
		reads_tables ? model_folder_resolve(
				       model_dir,
				       model_file_names[CLI_MODEL_FILE_TABLES],
				       &model_files[CLI_MODEL_FILE_TABLES]) :
			       STATUS_OK;
	/* the original weights from a published folder: no original.anemone is needed */
	const bool is_snapshot = safetensors_dir != NULL &&
				 pack_file == CLI_MODEL_FILE_ORIGINAL;
	status = status == STATUS_OK && !is_snapshot ?
			 model_folder_resolve(model_dir,
					      folder_file_name(pack_file),
					      &model_files[pack_file]) :
			 status;
	if (status != STATUS_OK)
		return status;
	if (reads_tables)
		front_end_paths[TABLES_FILE] =
			model_files[CLI_MODEL_FILE_TABLES].path;
	if (is_snapshot) {
		copy_paths = &safetensors_dir;
		copy_count = 1;
		return STATUS_OK;
	}
	model_pack = &model_files[pack_file];
	pack_paths[0] = model_pack->path;
	copy_paths = pack_paths;
	copy_count = 1;
	return STATUS_OK;
}

/* --safetensors_dir: reads the folder's headers and describes its pack, which storage_snapshot then serves, alone or
 * behind an EXL3 map's native extents. Nothing without the option. */
MUST_CHECK result_status snapshot_source_open(const void *tables,
					      uint64_t table_byte_count)
{
	char problem[SNAPSHOT_PROBLEM_BYTES] = "";
	if (safetensors_dir == NULL)
		return STATUS_OK;
	const double began = monotonic_seconds();
	const result_status status = model_snapshot_open(
		model_chosen, safetensors_dir, tables, table_byte_count,
		&snapshot_source, problem);
	if (status != STATUS_OK) {
		(void)fprintf(stderr, "--safetensors_dir: %s\n", problem);
		return status;
	}
	storage_snapshot_use(snapshot_source, safetensors_dir);
	(void)fprintf(
		stderr,
		"safetensors: %s: %u files, %u tensors, as a pack of %.2f "
		"GiB, described in %.2f s\n",
		safetensors_dir, snapshot_source->folder.file_count,
		snapshot_source->folder.tensor_count,
		(double)snapshot_source->byte_count / BYTES_PER_GIB,
		monotonic_seconds() - began);
	return STATUS_OK;
}

/* A folder states no digests: its reader learns them as it delivers the load's bytes. */
MUST_CHECK result_status snapshot_source_learn(
	const struct storage_operations_record *storage,
	struct storage_reader *opened_reader, struct pack_record *opened_pack)
{
	return storage == &storage_snapshot ?
		       storage_snapshot_learn(opened_reader, opened_pack) :
		       STATUS_OK;
}

/* Once loaded: the digests the folder's converted pack would state, which name the checkpoint. */
void snapshot_source_loaded(struct pack_record *opened_pack)
{
	if (snapshot_source == NULL ||
	    pack_extents_to_learn(opened_pack) == NULL)
		return;
	const bool is_whole = pack_digests_seal(opened_pack);
	const struct pack_header *const header = pack_header_of(opened_pack);
	const struct model_checkpoint *const checkpoint =
		model_registry_checkpoint(model_chosen, header->header_digest,
					  header->file_byte_count);
	if (is_whole)
		(void)fprintf(stderr,
			      "safetensors: every extent read; as a pack %s, "
			      "header digest %016" PRIx64
			      ", tables digest %016" PRIx64 "\n",
			      checkpoint != NULL ? checkpoint->display_name :
						   header->model_name,
			      header->header_digest, header->tables_digest);
	else
		(void)fprintf(stderr,
			      "safetensors: not every extent was read: the "
			      "pack's digests stay unknown\n");
}

bool snapshot_source_is_open(void)
{
	return snapshot_source != NULL;
}

/* The PP loader's readers a copy: the knob's or the storage profile's, else the source's own default. */
uint32_t load_readers_per_copy(uint32_t given, bool from_folder)
{
	return given != 0  ? given :
	       from_folder ? LOADER_FOLDER_READER_THREADS_PER_COPY :
			     LOADER_DEFAULT_READER_THREADS_PER_COPY;
}

void snapshot_source_close(void)
{
	storage_snapshot_use(NULL, NULL);
	snapshot_pack_free(snapshot_source);
	snapshot_source = NULL;
}

/* The folder's pack as the reader opened it must be the file resolved: its device and inode, then its identity. */
MUST_CHECK result_status
model_pack_opened(const struct storage_operations_record *storage,
		  const struct storage_reader *opened_reader,
		  const struct pack_header *header)
{
	struct storage_description opened = { 0 };
	const char *const name =
		folder_file_name((enum model_file)(model_pack - model_files));
	if (storage->reader_describe(opened_reader, &opened) != STATUS_OK ||
	    !model_file_is(model_pack, opened.first_device,
			   opened.first_inode)) {
		(void)fprintf(
			stderr,
			"model_dir: %s changed between its check and its open\n",
			model_pack->path);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	(void)fprintf(
		stderr,
		"model_dir: %s -> %s (device %u:%u); pack %s, header digest %016" PRIx64
		", tables digest %016" PRIx64 "\n",
		name, model_pack->path, major(model_pack->device),
		minor(model_pack->device), header->model_name,
		header->header_digest, header->tables_digest);
	return STATUS_OK;
}

/* The pack's reader: in the folder form its fixed name sets it, never a link target's suffix. */
const struct storage_operations_record *pack_storage(void)
{
	return model_pack == NULL ? storage_for_path(copy_paths[0]) :
	       model_pack == &model_files[CLI_MODEL_FILE_EXL3] ?
				    &storage_exl3 :
				    &storage_direct;
}

bool pack_holds_exl3(const struct pack_record *opened_pack)
{
	const struct pack_header *const header = pack_header_of(opened_pack);
	const struct pack_tensor *const tensors = pack_tensors_of(opened_pack);
	bool holds_exl3 = false;
	for (uint32_t tensor = 0; tensor < header->tensor_count && !holds_exl3;
	     tensor++)
		holds_exl3 = exl3_format_is_trellis(
			(enum weight_format_code)tensors[tensor].weight_format);
	return holds_exl3;
}

/* --weights against the pack: an EXL3 map's pack holds EXL3 matrices, an original pack none. */
MUST_CHECK result_status
pack_family_status(const struct pack_record *opened_pack)
{
	const struct pack_header *const header = pack_header_of(opened_pack);
	const bool holds_exl3 = pack_holds_exl3(opened_pack);
	if (holds_exl3 == (weights_family == WEIGHTS_EXL3))
		return STATUS_OK;
	(void)fprintf(stderr, "--weights=%s, but the pack %s holds %s\n",
		      weights_family == WEIGHTS_EXL3 ? "exl3" : "original",
		      header->model_name,
		      holds_exl3 ? "EXL3 matrices" : "no EXL3 matrix");
	return STATUS_UNSUPPORTED;
}

/* The model's tensor-core MoE takes effect, in the plan and in the descriptor's check alike (models/model_options.h) */
bool tc_moe_selected(void)
{
	const struct engine_option_values values = engine_values();
	return model_options()->tensor_core_moe_selected(&values);
}

/* A pack of EXL3 matrices against its map's descriptor and its model (model_registry.h), beside the folder's map or
 * the first pack argument, or without one against the model's established packs: the tables when the command read
 * them, the quality opt-in, and with the tensor-core MoE the model against its kernels. */
MUST_CHECK result_status map_descriptor_check(const char *tables,
					      uint64_t table_byte_count)
{
	return model_instance_map_check(
		&instance, pack, tables, table_byte_count,
		execution_placement == GPU_SPLIT_PP5_A4NX ?
			EXL3_MAP_A4NX_PIPELINE :
		gpu_splits[execution_placement].a4nx_map ? EXL3_MAP_A4NX_SPLIT :
		gpu_splits[execution_placement].fitq_map ? EXL3_MAP_FITQ_SPLIT :
		exl3_unrated_map != 0			 ? EXL3_MAP_UNRATED :
							   EXL3_MAP_RATED,
		tc_moe_selected() ? model_options()->tensor_core_moe_ranks : 0u,
		model_options()->expert_rotation());
}

/* A whole file; with expected (a --model_dir file), only the resolved file itself. */
char *file_read(const char *path, const struct model_file_record *expected,
		uint64_t *byte_count_out)
{
	/* a --model_dir file opens without blocking (a FIFO swapped in refuses below), then reads blocking */
	const int descriptor =
		expected == NULL ? -1 :
				   open(path, O_RDONLY | O_CLOEXEC |
						      O_NONBLOCK | O_NOCTTY);
	if (descriptor >= 0 &&
	    fcntl(descriptor, F_SETFL,
		  fcntl(descriptor, F_GETFL) & ~O_NONBLOCK) != 0) {
		(void)close(descriptor);
		*byte_count_out = 0;
		return NULL;
	}
	FILE *const file = expected == NULL ? fopen(path, "rb") :
			   descriptor >= 0  ? fdopen(descriptor, "rb") :
					      NULL;
	if (expected != NULL && descriptor >= 0 && file == NULL)
		(void)close(descriptor);
	long byte_count = -1;
	char *bytes = NULL;
	struct stat metadata;
	if (file != NULL && expected != NULL &&
	    (fstat(fileno(file), &metadata) != 0 ||
	     !model_file_is(expected, metadata.st_dev, metadata.st_ino))) {
		(void)fprintf(
			stderr,
			"model_dir: %s changed between its check and its open\n",
			path);
		(void)fclose(file);
		*byte_count_out = 0;
		return NULL;
	}
	if (file != NULL && expected != NULL)
		(void)fprintf(stderr, "model_dir: %s -> %s (device %u:%u)\n",
			      model_file_names[CLI_MODEL_FILE_TABLES], path,
			      major(metadata.st_dev), minor(metadata.st_dev));
	if (file != NULL) {
		byte_count = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
		bytes = byte_count > 0 && fseek(file, 0, SEEK_SET) == 0 ?
				malloc((size_t)byte_count) :
				NULL;
		if (bytes != NULL && fread(bytes, 1, (size_t)byte_count,
					   file) != (size_t)byte_count) {
			free(bytes);
			bytes = NULL;
		}
		(void)fclose(file);
	}
	*byte_count_out = bytes != NULL ? (uint64_t)byte_count : 0;
	return bytes;
}
