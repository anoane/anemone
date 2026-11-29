/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "engine/storage/profile/storage_profile.h"
#include "engine/engram/engram_profile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SENTINEL 73u
#define LOAD_SHARE 3u
#define LOOKUP_ONLY_COPIES 2u
static unsigned failures;
static void expect(bool good, const char *message)
{
	if (!good) {
		failures++;
		(void)fprintf(stderr, "FAILED: %s\n", message);
	}
}

static void refusal_cases(void)
{
	struct storage_profile profile = { .count = SENTINEL };
	char reason[STORAGE_PROFILE_REASON_BYTES];
	char key[SHA256_HEX_BYTES] = "unchanged";
	uint64_t physical = SENTINEL;
	expect(!storage_profile_read(NULL, &storage_engram_member, NULL,
				     &profile, reason) &&
		       profile.count == SENTINEL &&
		       !storage_profile_read("/proc/version",
					     &storage_engram_member, NULL,
					     &profile, reason) &&
		       profile.count == SENTINEL &&
		       strcmp(reason, "unreadable_or_invalid_json") == 0 &&
		       storage_device_key(NULL, key, &physical) ==
			       STATUS_INVALID_ARGUMENT &&
		       storage_device_key("/proc/version", key, &physical) ==
			       STATUS_UNSUPPORTED &&
		       strcmp(key, "unchanged") == 0 && physical == SENTINEL,
	       "invalid profiles and keys leave outputs untouched");
}

/* A zero load share keeps a device for lookup only: never in the load list (the loader refuses zero shares). */
static void load_list_cases(void)
{
	static struct storage_profile profile;
	profile.count = LOOKUP_ONLY_COPIES;
	(void)snprintf(profile.paths[0], sizeof(profile.paths[0]), "%s",
		       "/mnt/a/model.anemone");
	(void)snprintf(profile.paths[1], sizeof(profile.paths[1]), "%s",
		       "/mnt/b/model.anemone");
	profile.load_weights[0] = LOAD_SHARE;
	profile.lookup_weights[1] = LOAD_SHARE;
	const char *paths[STORAGE_MAXIMUM_COPIES];
	uint32_t weights[STORAGE_MAXIMUM_COPIES];
	expect(storage_profile_load_list(&profile, paths, weights) == 1u &&
		       paths[0] == profile.paths[0] && weights[0] == LOAD_SHARE,
	       "a zero load share is a lookup-only device, absent from the load list");
}

/* The disk lookup sources are the verified packs: an EXL3 map (an EXL3 profile's source) is left out, since the disk
 * store cannot open it; a map alone leaves none. A list that does not fit is refused, and empty. */
static void engram_source_cases(void)
{
	static struct storage_profile profile;
	static const char *const devices[] = { "/mnt/a/model.exl3map",
					       "/mnt/b/flat.anemone",
					       "/mnt/c/flat.anemone" };
	const uint32_t device_count = sizeof(devices) / sizeof(devices[0]);
	profile.count = device_count;
	for (uint32_t index = 0; index < device_count; index++)
		(void)snprintf(profile.paths[index],
			       sizeof(profile.paths[index]), "%s",
			       devices[index]);
	char sources[sizeof(profile.paths)];
	uint32_t count = SENTINEL;
	expect(storage_profile_engram_sources(&profile, sources,
					      sizeof(sources), &count) &&
		       count == profile.count - 1u &&
		       strcmp(sources,
			      "/mnt/b/flat.anemone,/mnt/c/flat.anemone") == 0,
	       "an EXL3 map is no disk lookup source; its flat copies are");
	count = SENTINEL;
	expect(!storage_profile_engram_sources(&profile, sources,
					       strlen(devices[1]), &count) &&
		       count == SENTINEL && sources[0] == '\0',
	       "a list that does not fit is refused and left empty");
	profile.count = 1;
	expect(storage_profile_engram_sources(&profile, sources,
					      sizeof(sources), &count) &&
		       count == 0 && sources[0] == '\0',
	       "a profile whose only verified device is an EXL3 map has no disk lookup source");
}

static void engram_family_cases(void)
{
	expect(storage_profile_engram_argument("--engram_io=1") &&
		       storage_profile_engram_argument(
			       "--engram_ram_percent=50") &&
		       storage_profile_engram_argument(
			       "--engram_cache_mib=256") &&
		       storage_profile_engram_argument(
			       "--engram_sources=/a,/b") &&
		       storage_profile_engram_argument(
			       "--turbo-nvme-engrams=1"),
	       "the disk lookup family overrides its profile");
	expect(!storage_profile_engram_argument("--engram_shared=1") &&
		       !storage_profile_engram_argument("--turbo_load=1"),
	       "--engram_shared (TP staging) keeps the tuned lookup profile");
}

/* Diagnostics never fail startup: a full observation table drops a new mount's entry. */
static void observation_cases(void)
{
	char reason[STORAGE_PROFILE_REASON_BYTES];
	struct storage_profile unused;
	(void)storage_profile_read("/nonexistent/anemone-profile.json",
				   &storage_engram_member, NULL, &unused,
				   reason); /* resets the decisions */
	bool noted = true;
	for (uint32_t index = 0; index <= STORAGE_PROFILE_OBSERVATIONS;
	     index++) {
		struct local_device_description device = {
			.count = 1, .physical = { index + 1u }
		};
		(void)snprintf(device.mount, sizeof(device.mount),
			       "/mnt/full%u", index);
		noted = noted &&
			storage_profile_note(&device,
					     "device_disappeared_or_unknown",
					     STORAGE_REPLICA_LOOKUP) ==
				STATUS_OK;
	}
	expect(noted && storage_profile_decisions()->observation_count ==
				STORAGE_PROFILE_OBSERVATIONS,
	       "a full observation table drops the 65th entry and startup continues");
}

/* An untuned startup loads its given copy whatever the media: reported included, the refusal advisory. */
static void loaded_copy_cases(void)
{
	char reason[STORAGE_PROFILE_REASON_BYTES];
	struct storage_profile unused;
	(void)storage_profile_read("/nonexistent/anemone-profile.json",
				   &storage_engram_member, NULL, &unused,
				   reason);
	struct local_device_description device = { .count = 1,
						   .physical = { SENTINEL },
						   .rotational = true,
						   .mount = "/mnt/disk",
						   .model = "fixture_hdd",
						   .transport = "internal" };
	char *text = NULL;
	size_t bytes = 0;
	FILE *const stream = open_memstream(&text, &bytes);
	expect(stream != NULL, "loaded-copy capture opens");
	if (stream == NULL)
		return;
	const result_status noted = storage_profile_note_loaded(
		stream, &device, "rotational_device",
		LOCAL_DEVICE_DEFAULT_FLOOR_PERCENT);
	const bool closed = fclose(stream) == 0;
	const struct storage_profile *const decisions =
		storage_profile_decisions();
	expect(noted == STATUS_OK && closed &&
		       strstr(text, "included: eligible") != NULL &&
		       strstr(text, "excluded") == NULL &&
		       strstr(text, "advisory: rotational_device") != NULL &&
		       decisions->observation_count == 1u &&
		       decisions->observations[0].included &&
		       decisions->observations[0].load_active,
	       "the copy being loaded is reported included, its media refusal advisory");
	free(text);
}

/* Untuned with disk lookup: the loaded copy's lookup role refused for its media reports that reason, not
 * zero_tuned_weight. */
static void refused_role_cases(void)
{
	char reason[STORAGE_PROFILE_REASON_BYTES];
	struct storage_profile unused;
	(void)storage_profile_read("/nonexistent/anemone-profile.json",
				   &storage_engram_member, NULL, &unused,
				   reason);
	storage_profile_roles(false, false, true);
	struct local_device_description device = { .count = 1,
						   .physical = { SENTINEL },
						   .rotational = true,
						   .mount = "/mnt/bulk",
						   .model = "fixture_hdd",
						   .transport = "internal" };
	char *text = NULL;
	size_t bytes = 0;
	FILE *const lines = open_memstream(&text, &bytes);
	expect(lines != NULL, "refused-role capture opens");
	if (lines == NULL)
		return;
	const bool noted =
		storage_profile_note_loaded(
			lines, &device, "rotational_device",
			LOCAL_DEVICE_DEFAULT_FLOOR_PERCENT) == STATUS_OK &&
		storage_profile_note(&device, "rotational_device",
				     STORAGE_REPLICA_LOOKUP) == STATUS_OK;
	const bool metrics =
		storage_profile_metrics(lines, storage_profile_decisions(),
					true) == STATUS_OK;
	const bool closed = fclose(lines) == 0;
	expect(closed && text != NULL && noted && metrics &&
		       strstr(text,
			      "mount=\"/mnt/bulk\",role=\"load\","
			      "status=\"included\",reason=\"eligible\"") !=
			       NULL &&
		       strstr(text, "mount=\"/mnt/bulk\",role=\"lookup\","
				    "status=\"excluded\","
				    "reason=\"rotational_device\"") != NULL,
	       "a refused lookup role of the loaded copy reports its refusal reason");
	free(text);
}

/* The profile round trip over every schema 2 and schema 3 fixture: the generic reader dispatches a schema 2 profile's
 * turbo_engram member to the Engram section's legacy reader (the old inline parse's bounds and mechanisms), whose
 * record written back as that member parses byte-identically; a schema 3 profile is no schema 2 one (schema_mismatch)
 * and its members are the stages' own sections. The fixtures are tools/storage/host_test.py's member and its refusals,
 * the bounds, and the stage tests' schema 3 profiles. */
#define ROUND_TRIP_BYTES 512u
#define ROUND_TRIP_SOURCE "/nonexistent/round-trip-source.anemone"
#define ROUND_TRIP_PROFILE(member)                                                                                 \
	"{\"schema\":2,\"enabled\":1,\"turbo_load\":{\"enabled\":1,\"threads\":1,\"mechanism\":\"direct_pread\"}," \
	"\"turbo_engram\":" member "}\n"
struct legacy_fixture {
	const char *text;
	bool valid;
	uint32_t enabled;
	struct storage_engram_legacy record;
};
static bool fixture_write(const char *path, const char *text)
{
	FILE *file = fopen(path, "w");
	const bool written = file != NULL && fputs(text, file) >= 0;
	return file != NULL && fclose(file) == 0 && written;
}
static bool legacy_parse(const char *path, uint32_t *enabled,
			 struct storage_engram_legacy *record)
{
	struct prepare_document document;
	if (!prepare_document_open(path, &document))
		return false;
	const struct storage_legacy_member *legacy =
		storage_engram_member.legacy;
	const bool valid = legacy->read(
		&document,
		prepare_document_member(&document, document.root, legacy->name),
		enabled, record);
	prepare_document_close(&document);
	return valid;
}
static void round_trip_cases(void)
{
	static const struct legacy_fixture fixtures[] = {
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":50,\"cache_mib\":1,"
			  "\"io\":0,\"mechanism\":\"direct_pread\"}"),
		  true,
		  1,
		  { 50, 1, 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":0,\"ram_percent\":0,\"cache_mib\":0,"
			  "\"io\":1,\"mechanism\":\"uring_fixed_direct\"}"),
		  true,
		  0,
		  { 0, 0, 1 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":99,\"cache_mib\":4096,"
			  "\"io\":0,\"mechanism\":\"direct_pread\"}"),
		  true,
		  1,
		  { 99, 4096, 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":50,\"cache_mib\":1,"
			  "\"io\":0,\"mechanism\":\"mmap\"}"),
		  false,
		  1,
		  { 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":100,\"cache_mib\":1,"
			  "\"io\":0,\"mechanism\":\"direct_pread\"}"),
		  false,
		  1,
		  { 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":50,\"cache_mib\":4097,"
			  "\"io\":0,\"mechanism\":\"direct_pread\"}"),
		  false,
		  1,
		  { 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":50,\"cache_mib\":1,"
			  "\"io\":9,\"mechanism\":\"direct_pread\"}"),
		  false,
		  1,
		  { 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":1,\"ram_percent\":50,\"cache_mib\":1,"
			  "\"io\":1,\"mechanism\":\"direct_pread\"}"),
		  false,
		  1,
		  { 0 } },
		{ ROUND_TRIP_PROFILE(
			  "{\"enabled\":2,\"ram_percent\":50,\"cache_mib\":1,"
			  "\"io\":0,\"mechanism\":\"direct_pread\"}"),
		  false,
		  0,
		  { 0 } },
		{ ROUND_TRIP_PROFILE("{\"enabled\":1}"), false, 1, { 0 } },
	};
	static const char *const stage_profiles[] = {
		"{\"schema\":3,\"source\":\"" ROUND_TRIP_SOURCE "\"}\n",
		"{\"schema\":3,\"source\":\"" ROUND_TRIP_SOURCE
		"\",\"load\":{\"kept\":[1,2]}}\n",
		"{\"schema\":3,\"source\":\"" ROUND_TRIP_SOURCE
		"\",\"engram\":{\"kept\":[1,2]}}\n",
		"{\"schema\":3,\"source\":\"" ROUND_TRIP_SOURCE
		"\",\"load\":{\"kept\":[1,2]},\"engram\":{\"kept\":[1,2]}}\n",
	};
	static const struct {
		const char *load, *engram;
	} stage_reasons[] = {
		{ "no_load_section", "no_engram_section" },
		{ "load_section_malformed", "no_engram_section" },
		{ "no_load_section", "engram_section_malformed" },
		{ "load_section_malformed", "engram_section_malformed" },
	};
	char path[] = "/tmp/anemone-round-trip-XXXXXX";
	const int descriptor = mkstemp(path);
	expect(descriptor >= 0 && close(descriptor) == 0,
	       "the round trip has a profile file");
	char reason[STORAGE_PROFILE_REASON_BYTES];
	for (size_t index = 0; index < sizeof(fixtures) / sizeof(fixtures[0]);
	     index++) {
		const struct legacy_fixture *fixture = &fixtures[index];
		uint32_t enabled = 0, again_enabled = 0;
		struct storage_engram_legacy record = { 0 }, again = { 0 };
		const bool valid = fixture_write(path, fixture->text) &&
				   legacy_parse(path, &enabled, &record);
		char member[ROUND_TRIP_BYTES], text[ROUND_TRIP_BYTES];
		const bool rewritten =
			valid &&
			snprintf(
				member, sizeof(member),
				"{\"enabled\":%u,\"ram_percent\":%u,\"cache_mib\":%u,\"io\":%u,\"mechanism\":\"%s\"}",
				enabled, record.ram_percent, record.cache_mib,
				record.io,
				record.io != 0 ?
					"uring_fixed_direct" :
					"direct_pread") < (int)sizeof(member) &&
			snprintf(text, sizeof(text), ROUND_TRIP_PROFILE("%s"),
				 member) < (int)sizeof(text) &&
			fixture_write(path, text) &&
			legacy_parse(path, &again_enabled, &again);
		struct storage_profile untouched = { .count = SENTINEL };
		expect(valid == fixture->valid && enabled == fixture->enabled &&
			       memcmp(&record, &fixture->record,
				      sizeof(record)) == 0 &&
			       rewritten == fixture->valid &&
			       (!valid || (again_enabled == enabled &&
					   memcmp(&again, &record,
						  sizeof(again)) == 0)) &&
			       fixture_write(path, fixture->text) &&
			       !storage_profile_read(
				       path, &storage_engram_member, NULL,
				       &untouched, reason) &&
			       untouched.count == SENTINEL,
		       "a schema 2 turbo_engram member parses as the inline parse did, "
		       "and its record round-trips byte-identically");
	}
	for (size_t index = 0;
	     index < sizeof(stage_profiles) / sizeof(stage_profiles[0]);
	     index++) {
		struct storage_profile untouched = { .count = SENTINEL };
		struct storage_load_section load;
		struct storage_engram_section engram;
		char load_reason[STORAGE_PROFILE_REASON_BYTES],
			engram_reason[STORAGE_PROFILE_REASON_BYTES];
		expect(fixture_write(path, stage_profiles[index]) &&
			       !storage_profile_read(
				       path, &storage_engram_member, NULL,
				       &untouched, reason) &&
			       strcmp(reason, "schema_mismatch") == 0 &&
			       untouched.count == SENTINEL &&
			       !storage_load_section_read(path, &load,
							  load_reason) &&
			       strcmp(load_reason, stage_reasons[index].load) ==
				       0 &&
			       !storage_engram_section_read(path, &engram,
							    engram_reason) &&
			       strcmp(engram_reason,
				      stage_reasons[index].engram) == 0,
		       "a schema 3 profile is no schema 2 one, and its members are the stages' own sections");
	}
	struct storage_load_section load;
	char load_reason[STORAGE_PROFILE_REASON_BYTES];
	expect(fixture_write(path, fixtures[0].text) &&
		       !storage_load_section_read(path, &load, load_reason) &&
		       strcmp(load_reason, "not_a_stage_profile") == 0,
	       "a schema 2 profile holds no stage section");
	expect(unlink(path) == 0, "the round trip's file is removed");
}

int main(void)
{
	refusal_cases();
	load_list_cases();
	engram_source_cases();
	engram_family_cases();
	observation_cases();
	loaded_copy_cases();
	round_trip_cases();
	refused_role_cases();
	return failures != 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
