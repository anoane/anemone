/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef STORAGE_AUTOTUNE_H
#define STORAGE_AUTOTUNE_H
#include "engine/storage/replicas/replica_prepare.h"
#include "engine/storage/profile/storage_profile.h"
/* What every stage's command line shares: the options begin after `anemone autotune`; a lease of at most
 * AUTOTUNE_SECONDS_MOST seconds (default AUTOTUNE_SECONDS_DEFAULT) that ends unfinished exits AUTOTUNE_RETRY_EXIT, and
 * the same command resumes it. */
#define AUTOTUNE_FIRST_OPTION 2
#define AUTOTUNE_SECONDS_DEFAULT 1650u
#define AUTOTUNE_SECONDS_MOST 1700u
#define AUTOTUNE_RETRY_EXIT 75
#define AUTOTUNE_STAGE_OPTION "--stage="
/* The monotonic clock and the process's CPU time (user and system), in nanoseconds. */
uint64_t autotune_now_nanoseconds(void);
uint64_t autotune_cpu_nanoseconds(void);
/* Device telemetry both tuning stages record beside their points (on the device-discovery side of the owner's split,
 * 9 Nov 2026, as the clocks above are plumbing): every NVMe controller's composite temperature (its first hwmon's
 * temp1_input), at most AUTOTUNE_DRIVES_MOST; none when sysfs has none. autotune_drives_json writes
 * ,"NAME":{"nvme0":millicelsius,...}. */
#define AUTOTUNE_DRIVES_MOST 16u
#define AUTOTUNE_DRIVE_NAME_BYTES 32u
struct autotune_drives {
	uint32_t count;
	char names[AUTOTUNE_DRIVES_MOST][AUTOTUNE_DRIVE_NAME_BYTES];
	int64_t millicelsius[AUTOTUNE_DRIVES_MOST];
};
void autotune_drives_read(struct autotune_drives *drives);
void autotune_drives_json(FILE *output, const char *name,
			  const struct autotune_drives *drives);
/* A decimal of at most most; false for anything else. */
bool autotune_number_option(const char *text, uint32_t most, uint32_t *output);
/* Every refusal names its reason and path on stderr; false, for a validity chain. */
bool autotune_refused(const char *reason, const char *path);
/* The profile's default path: $XDG_CONFIG_HOME/anemone/storage-profile.json, else $HOME/.config/anemone/...; false,
 * the refusal named (autotune_refused), when neither is set or the path does not fit. */
bool autotune_profile_default(char *output, size_t capacity);
/* The copy stage's decisions beside the profile (<profile>.copy.json): whether the copy completed, its parameters
 * (copy_workers) and one decision a device. */
MUST_CHECK result_status
prepare_decisions_write(const char *path, const struct prepare_target *targets,
			uint32_t count, bool complete, uint32_t copy_workers);
void prepare_decision_json(FILE *output, const struct prepare_target *target);
/* The device an explicit destination directory will be on: the directory's description, else, while the path does not
 * exist yet, its nearest existing ancestor's, with the mount entries of mount_table (the product's is
 * /proc/self/mounts). An automount that has not fired fails (STATUS_UNSUPPORTED, device naming autofs). */
MUST_CHECK result_status
prepare_destination_device(const char *mount_table, const char *directory,
			   struct local_device_description *device);
/* A stage after the copy: the run without --stage runs each in its table's order, --stage=NAME (its option) runs one
 * alone. Its name (at most AUTOTUNE_STAGE_NAME_MOST bytes), its option, whether its profile section is current, its
 * run, its lease's most seconds and whether it replays the --tokens cases. The composition root gives the table (the
 * cli: the load stage, then the Engram stage, the owner's split of 9 Nov 2026); the dispatch is the table's, so
 * storage_autotune.c names no stage. The context is the composition root's too (the cli's cli_autotune_context):
 * serving's flight shape, its steps and the card wait its reads' limit is within, so a stage measures in serving's
 * flight shape without naming a cli or step value. */
#define AUTOTUNE_STAGE_NAME_MOST 15u
struct storage_autotune_context {
	uint64_t card_wait_limit_nanoseconds;
	uint32_t flight_steps;
};
struct storage_autotune_stage {
	const char *name, *option;
	bool (*current)(const char *source, const char *profile, bool external,
			const struct storage_autotune_context *context,
			char reason[STORAGE_PROFILE_REASON_BYTES]);
	int (*run)(int count, char **arguments,
		   const struct storage_autotune_context *context);
	uint32_t seconds_most;
	bool takes_tokens;
};
int storage_autotune_cli(int count, char **arguments,
			 const struct storage_autotune_stage *stages,
			 size_t stage_count,
			 const struct storage_autotune_context *context);
/* The combined tuning's --prompt, retired with it (v0.0.4): every stage refuses it by name, with this reason. */
#define AUTOTUNE_PROMPT_RETIRED \
	"--prompt went with the combined tuning: the Engram stage replays every --tokens case whole"
/* Whether a stage's section of the profile is current: it reads and names this pack (source, a real path) and exactly
 * the copies the stage would measure now, by their device keys in order (the load stage: the copies serving finds,
 * in its host shape; the Engram stage: the copies serving's disk store admits, in serving's flight shape), a candidate
 * or qualified. False with reason otherwise: the section's own reason (missing, no_load_section,
 * engram_section_stale_copies, ...), or AUTOTUNE_COPIES_UNOPENED. No copy is opened without a section.
 * `anemone autotune PACK` without --stage skips a stage whose section is current; with --retune only one that finished
 * earlier in the same --retune series (<profile>.retune-series names each stage that finished since the series' first
 * run; a run that ends with an exit other than AUTOTUNE_RETRY_EXIT ends the series). */
#define AUTOTUNE_COPIES_UNOPENED "copies_unopened"
#define AUTOTUNE_TOKENS_MOST \
	16u /* --tokens files the run without --stage passes to the stages that take them */
void storage_autotune_hint(FILE *output);
#endif
