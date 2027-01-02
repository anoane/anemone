/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * engram_profile.c: the Engram stage's section of the storage profile.
 */
#include "engram_profile.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "engine/storage/profile/storage_profile.h"
#include "engine/storage/io/storage_exl3.h"
#include "engine/storage/replicas/storage_prepare.h"
#include "common/json.h"
#include "engine/storage/io/storage_flight.h"
#include "engram_step.h"
#include "engine/formats/pack/pack.h"
#include "common/sha256.h"
#include "engram_disk.h"

bool storage_profile_engram_argument(const char *argument)
{
	/* --engram_shared (a TP host-gather staging knob) is not storage lookup and keeps the tuned profile. */
	static const char *const family[] = {
		"--engram_io=", "--engram_ram_percent=", "--engram_cache_mib=",
		"--engram_sources=", "--turbo-nvme-engrams="
	};
	for (size_t index = 0; index < sizeof(family) / sizeof(family[0]);
	     index++)
		if (strncmp(argument, family[index], strlen(family[index])) ==
		    0)
			return true;
	return false;
}

bool storage_profile_engram_sources(const struct storage_profile *profile,
				    char *output, size_t capacity,
				    uint32_t *count_out)
{
	size_t used = 0;
	uint32_t count = 0;
	if (capacity == 0)
		return false;
	output[0] = '\0';
	for (uint32_t index = 0; index < profile->count; index++) {
		if (storage_for_path(profile->paths[index]) == &storage_exl3)
			continue;
		const int length = snprintf(output + used, capacity - used,
					    "%s%s", count != 0 ? "," : "",
					    profile->paths[index]);
		if (length < 0 || (size_t)length >= capacity - used) {
			output[0] = '\0';
			return false;
		}
		used += (size_t)length;
		count++;
	}
	*count_out = count;
	return true;
}

/* The schema 2 member (engram_profile.h): every field checked before the record is filled. */
static bool engram_legacy_read(struct prepare_document *profile,
			       struct json_value member, uint32_t *enabled,
			       void *state)
{
	struct storage_engram_legacy legacy = { 0 };
	char mechanism[STORAGE_PROFILE_REASON_BYTES];
	const bool valid =
		prepare_document_field(profile, member, "enabled", 1,
				       enabled) &&
		prepare_document_field(profile, member, "ram_percent",
				       ENGRAM_RAM_PERCENT - 1u,
				       &legacy.ram_percent) &&
		prepare_document_field(profile, member, "cache_mib",
				       STORAGE_ENGRAM_LEGACY_CACHE_MIB_MOST,
				       &legacy.cache_mib) &&
		prepare_document_field(profile, member, "io", 1, &legacy.io) &&
		prepare_document_text(profile,
				      prepare_document_member(profile, member,
							      "mechanism"),
				      mechanism, sizeof(mechanism)) &&
		strcmp(mechanism, legacy.io != 0 ? "uring_fixed_direct" :
						   "direct_pread") == 0;
	if (valid && state != NULL)
		*(struct storage_engram_legacy *)state = legacy;
	return valid;
}

static const struct storage_legacy_member engram_legacy = {
	STORAGE_ENGRAM_LEGACY_NAME, STORAGE_ENGRAM_LEGACY_WEIGHT,
	engram_legacy_read
};

const struct storage_stage_member storage_engram_member = {
	STORAGE_ENGRAM_SECTION_NAME,
	"the profile holds no candidate engram section", &engram_legacy
};

bool storage_engram_section_read(const char *path,
				 struct storage_engram_section *output,
				 char reason[STORAGE_PROFILE_REASON_BYTES])
{
	if (path == NULL || output == NULL || reason == NULL)
		return false;
	struct prepare_document profile;
	struct json_value section;
	struct storage_engram_section result = { 0 };
	if (!storage_stage_section_open(path, STORAGE_ENGRAM_SECTION_NAME,
					&profile, &section, result.source,
					reason))
		return false;
	uint32_t schema = 0;
	if (prepare_document_field(&profile, section, "schema", UINT32_MAX,
				   &schema) &&
	    schema != STORAGE_ENGRAM_SECTION_SCHEMA) {
		prepare_document_close(&profile);
		return storage_profile_reason_set(
			reason, "engram_section_stale_schema");
	}
	const struct json_value shape =
		prepare_document_member(&profile, section, "shape");
	const struct json_value step_io =
		prepare_document_member(&profile, section, "step_io");
	char interface[sizeof(STORAGE_ENGRAM_INTERFACE)] = "";
	const bool valid =
		storage_stage_section_identity(
			&profile, section, STORAGE_ENGRAM_SECTION_SCHEMA,
			&result.enabled, result.pack_identity,
			&result.file_byte_count, result.keys,
			&result.copy_count) &&
		prepare_document_text(&profile,
				      prepare_document_member(&profile, shape,
							      "interface"),
				      interface, sizeof(interface)) &&
		strcmp(interface, STORAGE_ENGRAM_INTERFACE) == 0 &&
		prepare_document_field(&profile, shape, "steps", UINT32_MAX,
				       &result.steps) &&
		prepare_document_field(&profile, shape, "slots", UINT32_MAX,
				       &result.slots) &&
		prepare_document_field(&profile, step_io, "threads_per_copy",
				       STORAGE_FLIGHT_THREADS_PER_COPY_MOST,
				       &result.threads_per_copy) &&
		result.threads_per_copy != 0 &&
		prepare_document_field(&profile, step_io, "spin_us",
				       ENGRAM_STEP_SPIN_US_MOST,
				       &result.spin_us) &&
		prepare_document_field(&profile, step_io, "pin", 1,
				       &result.pin) &&
		prepare_document_field(&profile, step_io, "method",
				       STORAGE_FLIGHT_METHODS,
				       &result.method) &&
		result.method != 0;
	prepare_document_close(&profile);
	if (!valid)
		return storage_profile_reason_set(reason,
						  "engram_section_malformed");
	*output = result;
	return true;
}

bool storage_engram_section_matches(const struct storage_engram_section *section,
				    const struct pack_header *header,
				    const char (*copy_keys)[SHA256_HEX_BYTES],
				    uint32_t copy_count, uint32_t steps,
				    uint32_t slots,
				    char reason[STORAGE_PROFILE_REASON_BYTES])
{
	/* another flight shape is another measurement (one driver's: STEP_DRIVER_ENGRAM_RECORDS steps) */
	return storage_stage_section_names(
		       STORAGE_ENGRAM_SECTION_NAME, section->pack_identity,
		       section->file_byte_count,
		       (const char (*)[SHA256_HEX_BYTES])section->keys,
		       section->copy_count, header, copy_keys, copy_count,
		       reason) &&
	       ((section->steps == steps && section->slots == slots) ||
		storage_profile_reason_set(reason,
					   "engram_section_stale_shape"));
}

void storage_engram_choose(const struct storage_engram_section *section,
			   uint32_t ram_percent, bool explicit_threads,
			   bool explicit_spin, bool explicit_pin,
			   struct storage_engram_choice *choice)
{
	const bool applies = section != NULL &&
			     ram_percent < ENGRAM_RAM_PERCENT;
	choice->threads_from_profile = applies && !explicit_threads;
	choice->spin_from_profile = applies && !explicit_spin;
	choice->pin_from_profile = applies && !explicit_pin;
	if (choice->threads_from_profile)
		choice->threads_per_copy = section->threads_per_copy;
	if (choice->spin_from_profile)
		choice->spin_us = section->spin_us;
	if (choice->pin_from_profile)
		choice->pin = section->pin;
}

void storage_engram_section_apply(const struct storage_engram_serving *serving,
				  struct storage_engram_choice *choice,
				  char reason[STORAGE_PROFILE_REASON_BYTES])
{
	struct storage_engram_section section = { 0 };
	const bool on_disk = serving->ram_percent < ENGRAM_RAM_PERCENT;
	(void)snprintf(reason, STORAGE_PROFILE_REASON_BYTES, "%s",
		       !on_disk ? "tables_in_ram" : "profile_off");
	bool usable = on_disk && serving->profile != NULL &&
		      serving->profile[0] != '\0' &&
		      storage_engram_section_read(serving->profile, &section,
						  reason) &&
		      storage_engram_section_matches(&section, serving->header,
						     serving->copy_keys,
						     serving->copy_count,
						     serving->steps,
						     serving->slots, reason);
	if (usable && section.enabled == 0) {
		(void)snprintf(reason, STORAGE_PROFILE_REASON_BYTES, "%s",
			       "engram_section_candidate");
		usable = false;
	}
	if (usable)
		reason[0] = '\0';
	storage_engram_choose(usable ? &section : NULL, serving->ram_percent,
			      serving->explicit_threads, serving->explicit_spin,
			      serving->explicit_pin, choice);
	choice->method_from_profile = usable && !serving->explicit_method;
	if (choice->method_from_profile)
		choice->method = section.method;
}
