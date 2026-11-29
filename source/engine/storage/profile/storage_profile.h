/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef STORAGE_PROFILE_H
#define STORAGE_PROFILE_H
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include "engine/storage/storage_seam.h"
#include "engine/storage/replicas/replicas.h"
#include "engine/storage/io/local_device.h"
#include "common/sha256.h"
#include "engine/storage/replicas/storage_prepare.h"
#include "common/json.h"
#define STORAGE_PROFILE_REASON_BYTES 128u
#define STORAGE_PROFILE_OBSERVATIONS 64u
struct storage_replica_observation {
	char mount[REPLICA_PATH_CAPACITY], reason[STORAGE_PROFILE_REASON_BYTES];
	/* why one role of an included copy was refused (empty when it was not): media or duplicate, say */
	char load_reason[STORAGE_PROFILE_REASON_BYTES],
		lookup_reason[STORAGE_PROFILE_REASON_BYTES];
	uint64_t physical[LOCAL_DEVICE_PHYSICAL_MOST];
	uint32_t physical_count, load_weight, lookup_weight;
	bool included, load_active, lookup_active;
};
struct storage_profile {
	char identity[SHA256_HEX_BYTES];
	char source[REPLICA_PATH_CAPACITY];
	char pack_identity[SHA256_HEX_BYTES];
	uint64_t source_bytes;
	bool source_unavailable;
	struct storage_replica_observation
		observations[STORAGE_PROFILE_OBSERVATIONS];
	uint32_t observation_count;
	char paths[STORAGE_MAXIMUM_COPIES][REPLICA_PATH_CAPACITY];
	uint32_t load_weights[STORAGE_MAXIMUM_COPIES];
	uint32_t lookup_weights[STORAGE_MAXIMUM_COPIES];
	uint32_t count, excluded, load_enabled, lookup_enabled;
	uint32_t replica_external, replica_floor_percent;
	uint32_t load_threads;
	uint64_t created_unix;
};
/* The load stage's section of a schema 3 profile (anemone autotune PACK --stage=load; docs/user/STORAGE_PROFILE.md).
 * A schema 3 profile's top level holds its schema, the source's real path and one member a stage; a stage rewrites
 * only its own member, and every other byte stays. storage_load_section_read reads the section's identity (the pack's
 * header digest and size, the copies' device keys in order), the TP host arena's measured read (readers a copy, the
 * host role's own cap; piece bytes) and the shape it was measured in (host threads, copy split), enabled 0 for a
 * candidate. False with reason when there is none: missing, not_a_stage_profile (a schema 2 profile, say),
 * no_load_section, load_section_malformed; the caller keeps its defaults. storage_load_section_matches says whether
 * the section names this pack and exactly these copies, by their device keys in order, measured with these host
 * threads and this split (false: load_section_stale_pack, load_section_stale_copies or load_section_stale_shape). */
#define STORAGE_PROFILE_STAGES_SCHEMA 3u
#define STORAGE_LOAD_SECTION_SCHEMA 1u
#define STORAGE_LOAD_SECTION_NAME "load"
#define STORAGE_PACK_IDENTITY_DIGITS \
	16u /* every stage section's header digest, in hexadecimal */
struct storage_load_section {
	char source[REPLICA_PATH_CAPACITY];
	char pack_identity[SHA256_HEX_BYTES];
	char keys[STORAGE_MAXIMUM_COPIES][SHA256_HEX_BYTES];
	uint64_t file_byte_count, tp_piece_bytes;
	uint32_t copy_count, enabled, tp_readers_per_copy, tp_host_threads,
		tp_split;
};
bool storage_load_section_read(const char *path,
			       struct storage_load_section *output,
			       char reason[STORAGE_PROFILE_REASON_BYTES]);
bool storage_load_section_matches(const struct storage_load_section *section,
				  const struct pack_header *header,
				  const char *const *copy_paths,
				  uint32_t copy_count, bool external,
				  uint32_t host_threads, uint32_t split,
				  char reason[STORAGE_PROFILE_REASON_BYTES]);
/* An EXL3 map's section was measured in serving's --map_reads auto (the load stage reads as auto does: DROPPED for
 * a lone map, DIRECT_DROPPED with replicas): an explicit map_reads (an enum exl3_read_mode, storage_exl3.h) other
 * than that is another shape, load_section_stale_shape; auto (EXL3_READ_MODES or above) matches. */
bool storage_load_section_reads_match(uint32_t copy_count, uint32_t map_reads,
				      char reason[STORAGE_PROFILE_REASON_BYTES]);
/* Knob over profile over default, a parameter at a time: choice holds the knob's or the default's values on entry;
 * an applicable section (NULL: none) replaces each one no knob gave, and says so. The section's readers were
 * measured on the host arena alone, so they go to tp_host_readers_per_copy (the host role's cap) and the whole load's
 * cap tp_readers_per_copy keeps its knob or default. Without a section nothing changes, so a load without a profile
 * reads exactly as before. */
struct storage_load_choice {
	uint64_t tp_piece_bytes;
	uint32_t tp_readers_per_copy, tp_host_readers_per_copy;
	bool readers_from_profile, piece_from_profile;
};
void storage_load_choose(const struct storage_load_section *section,
			 bool explicit_readers, bool explicit_piece,
			 struct storage_load_choice *choice);
/* The schema 3 container, a stage's member by the stage's own record (struct storage_stage_member: the member's name, a
 * JSON key that needs no escape, and the refusal when it holds no candidate; the load stage's is storage_load_member,
 * every other stage defines its own; none is STATUS_INVALID_ARGUMENT): file plumbing only, so every stage's parameters,
 * state and decision stay its own. storage_stage_section_write writes section (length bytes of JSON) as that member of
 * the profile at path, atomically: a new schema 3 profile when there is none, else the member replaced or added with
 * every other byte kept. A file that is no schema 3 profile of real_source is refused, its reason in *refusal, so a
 * stage never replaces another tuning's profile. storage_stage_section_qualify turns that member's candidate (enabled
 * 0) into a qualified one (enabled 1), alone. storage_stage_section_writable is read-only, before a stage measures:
 * STATUS_OK when a write could write path (no file, or a schema 3 profile of real_source), else its refusal in
 * *refusal; the write's own check stays authoritative. The storage_load_section_* calls are these for the load stage's
 * member. A stage that a schema 2 profile also holds registers its legacy reader there (legacy; NULL: none):
 * storage_profile_read dispatches that profile's member (legacy->name, beside the profile's own turbo_load) to read,
 * which checks it, fills the stage's own record (state; NULL: check only) and *enabled, false when it is malformed;
 * legacy->weight names the decision manifest's per-copy share of the stage's role (lookup). */
struct storage_legacy_member {
	const char *name, *weight;
	bool (*read)(struct prepare_document *profile, struct json_value member,
		     uint32_t *enabled, void *state);
};
struct storage_stage_member {
	const char *name, *no_candidate;
	const struct storage_legacy_member *legacy;
};
extern const struct storage_stage_member storage_load_member;
MUST_CHECK result_status storage_stage_section_write(
	const char *path, const char *real_source,
	const struct storage_stage_member *member, const char *section,
	size_t length, const char **refusal);
MUST_CHECK result_status storage_stage_section_qualify(
	const char *path, const char *real_source,
	const struct storage_stage_member *member, const char **refusal);
MUST_CHECK result_status storage_stage_section_writable(const char *path,
							const char *real_source,
							const char **refusal);
MUST_CHECK result_status storage_load_section_write(const char *path,
						    const char *real_source,
						    const char *section,
						    size_t length,
						    const char **refusal);
MUST_CHECK result_status storage_load_section_qualify(const char *path,
						      const char *real_source,
						      const char **refusal);
MUST_CHECK result_status storage_load_section_writable(const char *path,
						       const char *real_source,
						       const char **refusal);
/* CPU-only, bounded startup validation. No benchmark, copy, service or hardware modification.
 * Every admitted full-pack replica matches every SHA256 chunk in the referenced source manifest.
 * A stale or identity-mismatched replica is excluded independently; no remaining replica or invalid
 * profile-wide configuration gives false and reason.
 * Missing/invalid profiles leave output and lookup_state untouched. Caller chooses its unchanged defaults on false.
 * lookup is the lookup role's stage (its legacy member and weight); lookup_state its record (NULL: none). */
bool storage_profile_read(const char *path,
			  const struct storage_stage_member *lookup,
			  void *lookup_state, struct storage_profile *output,
			  char reason[STORAGE_PROFILE_REASON_BYTES]);
MUST_CHECK result_status storage_device_key(const char *path,
					    char key[SHA256_HEX_BYTES],
					    uint64_t *physical_out);
enum storage_replica_role { STORAGE_REPLICA_LOAD, STORAGE_REPLICA_LOOKUP };
/* Startup-only observation updates; never called by the HTTP poller or token path. A full table drops a new
 * mount's entry (STATUS_OK): diagnostics never fail startup. */
void storage_profile_roles(bool tuned_load, bool tuned_lookup,
			   bool disk_lookup);
MUST_CHECK result_status
storage_profile_note(const struct local_device_description *device,
		     const char *reason, enum storage_replica_role role);
/* Startup/report diagnostics survive safe configuration fallback. Never mutate after serving starts. */
const struct storage_profile *storage_profile_decisions(void);
/* The copies a tuned load reads, in profile order, with their positive load shares; returns their count. A zero
 * load share keeps a device for lookup only. */
uint32_t storage_profile_load_list(const struct storage_profile *profile,
				   const char *paths[STORAGE_MAXIMUM_COPIES],
				   uint32_t weights[STORAGE_MAXIMUM_COPIES]);
/* The pack header at the start of a pack's bytes, and how many bytes it has, as the loader reads them: an EXL3 map's
 * logical header and size through the map reader (the map file itself starts with the map's own header); any other
 * regular file's first bytes and size. False, outputs untouched, when it does not open or read. */
MUST_CHECK bool storage_pack_header_read(const char *path,
					 struct pack_header *header_out,
					 uint64_t *bytes_out);
/* An untuned startup's copy, which the loader reads whatever its media: an included line and note, and a media
 * refusal as one advisory line. */
MUST_CHECK result_status storage_profile_note_loaded(
	FILE *output, const struct local_device_description *device,
	const char *refusal, uint32_t floor_percent);
#define STORAGE_PROFILE_METRICS_BYTES (2u << 20u)
MUST_CHECK result_status storage_profile_metrics(
	FILE *output, const struct storage_profile *profile, bool enabled);
/* anemone storage-*: lookup is the lookup role's stage, as storage_profile_read. */
int storage_profile_cli(int count, char **arguments,
			const struct storage_stage_member *lookup);

bool storage_profile_reason_set(char *reason, const char *text);
bool storage_stage_section_open(const char *path, const char *member_name,
				struct prepare_document *profile,
				struct json_value *section,
				char source[REPLICA_PATH_CAPACITY],
				char reason[STORAGE_PROFILE_REASON_BYTES]);
bool storage_stage_section_identity(struct prepare_document *profile,
				    struct json_value section,
				    uint32_t member_schema, uint32_t *enabled,
				    char pack_identity[SHA256_HEX_BYTES],
				    uint64_t *file_byte_count,
				    char (*keys)[SHA256_HEX_BYTES],
				    uint32_t *copy_count);
bool storage_stage_section_names(
	const char *member_name, const char *pack_identity,
	uint64_t file_byte_count, const char (*keys)[SHA256_HEX_BYTES],
	uint32_t key_count, const struct pack_header *header,
	const char (*copy_keys)[SHA256_HEX_BYTES], uint32_t copy_count,
	char reason[STORAGE_PROFILE_REASON_BYTES]);

#endif
