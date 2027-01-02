/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engram_profile.h: the Engram stage's section of the storage profile: its record, reader, match against a pack and
 * copies, choice and apply, and the profile's --engram_* arguments.
 */
#ifndef ENGRAM_PROFILE_H
#define ENGRAM_PROFILE_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#include "engine/storage/replicas/replicas.h"
#include "common/sha256.h"
#include "engine/storage/storage_seam.h"
#include "engine/storage/profile/storage_profile.h"
#include "engine/formats/pack/pack.h"
#include "common/status.h"

/* The Engram stage's section of a schema 3 profile (anemone autotune PACK --stage=engram;
 * docs/user/STORAGE_PROFILE.md), its own schema: its identity as the load section's (the pack, the copies' device keys
 * in order), the flight shape it was measured in (interface STORAGE_ENGRAM_INTERFACE, steps of slots) and its step I/O
 * selection (method, threads a copy, spin, pin), enabled 0 for a candidate. storage_engram_section_read: reason
 * missing, not_a_stage_profile, no_engram_section or engram_section_malformed. storage_engram_section_matches: whether
 * it names this pack and exactly these copies, by their device keys (storage_device_key_for; an empty key matches
 * none) in order, and this shape (false:
 * engram_section_stale_pack, _stale_copies or _stale_shape). It never holds a RAM share: the tables' place is the RAM
 * fit's. */
#define STORAGE_ENGRAM_SECTION_SCHEMA 2u
#define STORAGE_ENGRAM_INTERFACE "flight_step"
/* The section's member of the schema 3 container (storage_profile.h), the stage's own, with its legacy reader: a schema
 * 2 profile's STORAGE_ENGRAM_LEGACY_NAME member (enabled, the tables' RAM share below ENGRAM_RAM_PERCENT, the disk
 * block cache to STORAGE_ENGRAM_LEGACY_CACHE_MIB_MOST, the step I/O and the mechanism it names) into struct
 * storage_engram_legacy, and the decision manifest's per-copy share STORAGE_ENGRAM_LEGACY_WEIGHT. */
#define STORAGE_ENGRAM_SECTION_NAME "engram"
#define STORAGE_ENGRAM_LEGACY_NAME "turbo_engram"
#define STORAGE_ENGRAM_LEGACY_WEIGHT "engram_weight"
#define STORAGE_ENGRAM_LEGACY_CACHE_MIB_MOST 4096u
extern const struct storage_stage_member storage_engram_member;
struct storage_engram_legacy {
	uint32_t ram_percent, cache_mib, io;
};
struct storage_engram_section {
	char source[REPLICA_PATH_CAPACITY];
	char pack_identity[SHA256_HEX_BYTES];
	char keys[STORAGE_MAXIMUM_COPIES][SHA256_HEX_BYTES];
	uint64_t file_byte_count;
	uint32_t copy_count, enabled, steps, slots, threads_per_copy, spin_us,
		pin, method;
};
bool storage_engram_section_read(const char *path,
				 struct storage_engram_section *output,
				 char reason[STORAGE_PROFILE_REASON_BYTES]);
bool storage_engram_section_matches(const struct storage_engram_section *section,
				    const struct pack_header *header,
				    const char (*copy_keys)[SHA256_HEX_BYTES],
				    uint32_t copy_count, uint32_t steps,
				    uint32_t slots,
				    char reason[STORAGE_PROFILE_REASON_BYTES]);
/* Knob over profile over default, a parameter at a time, as storage_load_choose: choice holds the knob's or the
 * default's values on entry; an applicable section (NULL: none) replaces each one no knob gave, and says so, only while
 * the tables are read from disk (ram_percent below ENGRAM_RAM_PERCENT): with every table in RAM no step I/O starts and
 * the section is not applied. */
struct storage_engram_choice {
	uint32_t threads_per_copy, spin_us, pin, method;
	bool threads_from_profile, spin_from_profile, pin_from_profile,
		method_from_profile;
};
void storage_engram_choose(const struct storage_engram_section *section,
			   uint32_t ram_percent, bool explicit_threads,
			   bool explicit_spin, bool explicit_pin,
			   struct storage_engram_choice *choice);
/* Serving's application of the profile's engram section where step I/O starts (cli_engram.c's engram_steps_start), its
 * test seam: with the tables on disk (ram_percent below ENGRAM_RAM_PERCENT) the section of the profile at profile
 * (NULL or empty: none) is read, and applied through storage_engram_choose when it is enabled and names this pack
 * (header), exactly the disk store's admitted copies by their device keys in order (copy_keys; an empty key matches
 * none) and serving's flight shape (steps of slots); each knob given (explicit_*) keeps choice's value. reason gets
 * why it is not applied (profile_off, tables_in_ram, the read's or the match's reason, engram_section_candidate),
 * empty when it is. With every table in RAM nothing is read. The RAM share is an input only: it stays the RAM fit's. */
struct storage_engram_serving {
	const char *profile;
	const struct pack_header *header;
	const char (*copy_keys)[SHA256_HEX_BYTES];
	uint32_t copy_count, steps, slots, ram_percent;
	bool explicit_threads, explicit_spin, explicit_pin, explicit_method;
};
void storage_engram_section_apply(const struct storage_engram_serving *serving,
				  struct storage_engram_choice *choice,
				  char reason[STORAGE_PROFILE_REASON_BYTES]);
/* The profile's disk lookup sources as an --engram_sources list (paths joined by commas) into output: every verified
 * device but an EXL3 map, which the disk store cannot open (it reads packs: the map's flat copies hold its tables);
 * *count_out: how many. False when they do not fit in capacity: output then holds an empty list. */
MUST_CHECK bool
storage_profile_engram_sources(const struct storage_profile *profile,
			       char *output, size_t capacity,
			       uint32_t *count_out);
/* Whether a command-line argument sets the disk lookup (Engram storage) family, which overrides its profile:
 * --engram_io, --engram_ram_percent, --engram_cache_mib, --engram_sources, --turbo-nvme-engrams. */
bool storage_profile_engram_argument(const char *argument);

#endif
