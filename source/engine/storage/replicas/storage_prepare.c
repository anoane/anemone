/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "storage_prepare.h"
#include "engine/formats/pack/pack.h"
#include "replicas.h"
#include "common/utf8.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <inttypes.h>
#include <dirent.h>
#include <mntent.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <time.h>
#define JSON_CONTROL_LIMIT 32u
#define JSON_HEX_WIDTH 4

bool prepare_utf8_text(const char *text)
{
	const size_t end = strlen(text);
	bool valid = true;
	for (size_t position = 0; valid && position < end;)
		position += tokenizer_utf8_sequence_bytes(text, position, end,
							  &valid);
	return valid;
}

void prepare_json_text(FILE *output, const char *text)
{
	(void)fputc('"', output);
	const size_t end = strlen(text);
	for (size_t position = 0; position < end;) {
		bool valid = false;
		const uint32_t bytes = tokenizer_utf8_sequence_bytes(
			text, position, end, &valid);
		const unsigned char byte = (unsigned char)text[position];
		/* JSON text is UTF-8 (json_read_document refuses a whole document otherwise): what is no UTF-8 is
		   written as U+FFFD, so one raw path never makes a profile or manifest unreadable. */
		if (!valid)
			(void)fputs("\\ufffd", output);
		else if (byte == '"' || byte == '\\')
			(void)fprintf(output, "\\%c", byte);
		else if (byte < JSON_CONTROL_LIMIT)
			(void)fprintf(output, "\\u%0*x", JSON_HEX_WIDTH,
				      (unsigned)byte);
		else
			(void)fwrite(text + position, 1, bytes, output);
		position += bytes;
	}
	(void)fputc('"', output);
}

void prepare_file_abort(struct prepare_file *file)
{
	if (file->stream != NULL)
		(void)fclose(file->stream);
	file->stream = NULL;
	if (file->temporary[0] != '\0')
		(void)unlink(file->temporary);
	file->temporary[0] = '\0';
}

result_status prepare_file_open(const char *path, struct prepare_file *file)
{
	if (path == NULL || file == NULL || path[0] != '/' ||
	    strlen(path) >= sizeof(file->final))
		return STATUS_INVALID_ARGUMENT;
	struct prepare_file value = { 0 };
	const int length = snprintf(value.temporary, sizeof(value.temporary),
				    "%s.tmp.XXXXXX", path);
	if (length < 0 || (size_t)length >= sizeof(value.temporary))
		return STATUS_INVALID_ARGUMENT;
	(void)snprintf(value.final, sizeof(value.final), "%s", path);
	const int descriptor = mkostemp(value.temporary, O_CLOEXEC);
	if (descriptor < 0)
		return STATUS_INPUT_OUTPUT_ERROR;
	value.stream = fdopen(descriptor, "w");
	if (value.stream == NULL) {
		(void)close(descriptor);
		(void)unlink(value.temporary);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	*file = value;
	return STATUS_OK;
}

result_status prepare_file_commit(struct prepare_file *file)
{
	if (file == NULL || file->stream == NULL)
		return STATUS_INVALID_ARGUMENT;
	bool valid = !ferror(file->stream) && fflush(file->stream) == 0 &&
		     fsync(fileno(file->stream)) == 0;
	valid = fclose(file->stream) == 0 && valid;
	file->stream = NULL;
	if (valid)
		valid = rename(file->temporary, file->final) == 0;
	char parent[PATH_MAX];
	(void)snprintf(parent, sizeof(parent), "%s", file->final);
	char *const slash = strrchr(parent, '/');
	if (slash != NULL)
		*(slash == parent ? slash + 1 : slash) = '\0';
	const int directory =
		valid ? open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC) : -1;
	valid = directory >= 0 && fsync(directory) == 0 && valid;
	if (directory >= 0)
		(void)close(directory);
	prepare_file_abort(file);
	return valid ? STATUS_OK : STATUS_INPUT_OUTPUT_ERROR;
}

result_status prepare_manifest_write(const char *path,
				     const struct prepare_manifest *manifest)
{
	if (manifest == NULL || manifest->known > manifest->chunks ||
	    manifest->chunks > PREPARE_CHUNKS_MOST)
		return STATUS_INVALID_ARGUMENT;
	struct prepare_file file;
	result_status status = prepare_file_open(path, &file);
	if (status != STATUS_OK)
		return status;
	(void)fprintf(file.stream, "{\"schema\":1,\"source\":");
	prepare_json_text(file.stream, manifest->source);
	(void)fputs(",\"pack_id\":", file.stream);
	prepare_json_text(file.stream, manifest->pack_identity);
	(void)fprintf(file.stream,
		      ",\"bytes\":%" PRIu64 ",\"chunk_bytes\":%" PRIu64
		      ",\"chunks\":[",
		      manifest->bytes, manifest->chunk_bytes);
	for (uint32_t chunk = 0; chunk < manifest->known; chunk++) {
		if (chunk != 0)
			(void)fputc(',', file.stream);
		prepare_json_text(file.stream, manifest->hashes[chunk]);
	}
	(void)fputs("]}\n", file.stream);
	return prepare_file_commit(&file);
}

#define DOCUMENT_BYTES (4u << 20u)
#define HEX_CHARACTERS 2u
#define HEX_DIGITS 16u
#define KEY_INPUT_BYTES (32u << 10u)
#define MOST_ANCESTORS 24u
#define MOST_UUIDS 256u
#define DECIMAL 10
#define DEVICE_NUMBER_PARTS 2

void prepare_document_close(struct prepare_document *document)
{
	free(document->bytes);
	free(document->scratch_bytes);
	memset(document, 0, sizeof(*document));
}

bool prepare_document_open(const char *path, struct prepare_document *document)
{
	memset(document, 0, sizeof(*document));
	const int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (descriptor < 0)
		return false;
	struct stat file;
	bool valid = fstat(descriptor, &file) == 0 && S_ISREG(file.st_mode) &&
		     file.st_uid == geteuid() &&
		     (file.st_mode & (S_IWGRP | S_IWOTH)) == 0 &&
		     file.st_size > 0 &&
		     (uint64_t)file.st_size <= DOCUMENT_BYTES;
	if (valid) {
		document->bytes = malloc((size_t)file.st_size + 1);
		document->scratch_bytes = malloc(DOCUMENT_BYTES);
		valid = document->bytes != NULL &&
			document->scratch_bytes != NULL;
	}
	size_t done = 0;
	while (valid && done < (size_t)file.st_size) {
		const ssize_t count = read(descriptor, document->bytes + done,
					   (size_t)file.st_size - done);
		if (count < 0 && errno == EINTR)
			continue;
		valid = count > 0;
		if (valid)
			done += (size_t)count;
	}
	(void)close(descriptor);
	if (valid) {
		document->bytes[done] = '\0';
		document->scratch =
			(struct json_scratch){ .bytes = document->scratch_bytes,
					       .capacity = DOCUMENT_BYTES };
		valid = json_read_document(document->bytes, done,
					   &document->root) ==
				JSON_DOCUMENT_VALID &&
			document->bytes[document->root.begin] == '{' &&
			!json_has_repeated_key(&document->scratch,
					       document->root) &&
			!document->scratch.is_short;
	}
	if (!valid)
		prepare_document_close(document);
	return valid;
}

struct json_value prepare_document_member(struct prepare_document *document,
					  struct json_value object,
					  const char *name)
{
	size_t cursor = object.begin;
	struct json_value key, value;
	if (object.text != NULL && object.text[object.begin] == '{')
		while (json_next(object, &cursor, &key, &value)) {
			document->scratch.used = 0;
			if (json_string_is(&document->scratch, key, name))
				return value;
		}
	return (struct json_value){ 0 };
}

bool prepare_document_text(struct prepare_document *document,
			   struct json_value value, char *output,
			   size_t capacity)
{
	if (value.text == NULL || value.text[value.begin] != '"')
		return false;
	document->scratch.used = 0;
	document->scratch.is_short = false;
	const struct json_bytes bytes =
		json_unescape(&document->scratch, value);
	if (document->scratch.is_short || bytes.count >= capacity ||
	    memchr(bytes.data, '\0', bytes.count) != NULL)
		return false;
	memcpy(output, bytes.data, bytes.count);
	output[bytes.count] = '\0';
	return true;
}

bool prepare_json_number(struct json_value value, uint64_t most,
			 uint64_t *output)
{
	if (value.text == NULL || value.begin == value.end)
		return false;
	uint64_t result = 0;
	for (size_t index = value.begin; index < value.end; index++) {
		const unsigned char byte = (unsigned char)value.text[index];
		if (byte < '0' || byte > '9' || result > most / DECIMAL ||
		    (result == most / DECIMAL &&
		     (uint64_t)(byte - '0') > most % DECIMAL))
			return false;
		result = result * DECIMAL + (uint64_t)(byte - '0');
	}
	*output = result;
	return true;
}

bool prepare_document_field(struct prepare_document *document,
			    struct json_value object, const char *name,
			    uint64_t most, uint32_t *output)
{
	uint64_t result = 0;
	if (!prepare_json_number(prepare_document_member(document, object,
							 name),
				 most, &result))
		return false;
	*output = (uint32_t)result;
	return true;
}

bool prepare_hex_key(const char *key)
{
	if (strlen(key) != SHA256_HEX_BYTES - 1)
		return false;
	return strspn(key, "0123456789abcdef") == SHA256_HEX_BYTES - 1;
}

/* A digest as the profile writes it: lower-case hexadecimal, NUL-terminated. */
void prepare_digest_text(const unsigned char digest[SHA256_DIGEST_BYTES],
			 char key[SHA256_HEX_BYTES])
{
	static const char hex[] = "0123456789abcdef";
	for (uint32_t index = 0; index < SHA256_DIGEST_BYTES; index++) {
		key[(size_t)(index * HEX_CHARACTERS)] =
			hex[digest[index] / HEX_DIGITS];
		key[index * HEX_CHARACTERS + 1u] =
			hex[digest[index] % HEX_DIGITS];
	}
	key[SHA256_HEX_BYTES - 1] = '\0';
}

static bool hash_memory(const void *bytes, size_t count, char *output)
{
	unsigned char digest[SHA256_DIGEST_BYTES];
	if (sha256_of(bytes, count, digest) != STATUS_OK)
		return false;
	prepare_digest_text(digest, output);
	return true;
}

static bool append_file(char *output, size_t *used, const char *directory,
			const char *name)
{
	char path[REPLICA_PATH_CAPACITY], text[REPLICA_PATH_CAPACITY];
	const int length =
		snprintf(path, sizeof(path), "%s/%s", directory, name);
	if (length < 0 || (size_t)length >= sizeof(path))
		return false;
	const int descriptor = open(path, O_RDONLY | O_CLOEXEC);
	if (descriptor < 0)
		return false;
	const ssize_t count = read(descriptor, text, sizeof(text) - 1);
	(void)close(descriptor);
	if (count <= 0 || (size_t)count >= sizeof(text) - 1)
		return false;
	text[count] = '\0';
	const int added = snprintf(output + *used, KEY_INPUT_BYTES - *used,
				   "%s=%s\n", name, text);
	if (added < 0 || (size_t)added >= KEY_INPUT_BYTES - *used)
		return false;
	*used += (size_t)added;
	return true;
}

#define UDEV_VALUE_BYTES 1024u
static bool append_udev(char *input, size_t *used, const char *device)
{
	char path[REPLICA_PATH_CAPACITY], number[REPLICA_PATH_CAPACITY];
	const int length = snprintf(path, sizeof(path), "%s/dev", device);
	if (length < 0 || (size_t)length >= sizeof(path))
		return false;
	FILE *file = fopen(path, "re");
	unsigned major_number = 0, minor_number = 0;
	const bool read = file != NULL &&
			  fscanf(file, "%u:%u", &major_number, &minor_number) ==
				  DEVICE_NUMBER_PARTS;
	if (file != NULL)
		(void)fclose(file);
	if (!read)
		return false;
	const int added = snprintf(path, sizeof(path), "/run/udev/data/b%u:%u",
				   major_number, minor_number);
	if (added < 0 || (size_t)added >= sizeof(path))
		return false;
	file = fopen(path, "re");
	if (file == NULL)
		return false;
	static const char *const names[] = {
		"E:ID_MODEL=", "E:ID_SERIAL=",	 "E:ID_SERIAL_SHORT=",
		"E:ID_WWN=",   "E:ID_REVISION=", "E:ID_BUS=",
		"E:ID_PATH="
	};
	char values[sizeof(names) / sizeof(names[0])][UDEV_VALUE_BYTES] = {
		{ 0 }
	};
	bool identity = false;
	for (uint32_t line = 0;
	     line < MOST_UUIDS && fgets(number, sizeof(number), file) != NULL;
	     line++) {
		for (size_t property = 0;
		     property < sizeof(names) / sizeof(names[0]); property++) {
			if (strncmp(number, names[property],
				    strlen(names[property])) != 0)
				continue;
			if (strlen(number) >= sizeof(values[property])) {
				(void)fclose(file);
				return false;
			}
			memcpy(values[property], number, strlen(number) + 1);
			identity = identity ||
				   strcmp(names[property], "E:ID_SERIAL=") ==
					   0 ||
				   strcmp(names[property], "E:ID_WWN=") == 0;
		}
	}
	(void)fclose(file);
	for (size_t property = 0; property < sizeof(names) / sizeof(names[0]);
	     property++) {
		const int amount = snprintf(input + *used,
					    KEY_INPUT_BYTES - *used, "%s",
					    values[property]);
		if (amount < 0 || (size_t)amount >= KEY_INPUT_BYTES - *used)
			return false;
		*used += (size_t)amount;
	}
	return identity;
}

result_status
storage_device_key_for(const char *path, bool external,
		       char key[SHA256_HEX_BYTES],
		       struct local_device_description *description)
{
	if (path == NULL || key == NULL || description == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct local_device_description device_info;
	const result_status status = local_device_describe(path, &device_info);
	if (status != STATUS_OK)
		return status;
	if (local_device_media_refusal(&device_info, external) != NULL)
		return STATUS_UNSUPPORTED;
	const uint64_t physical = local_device_group(&device_info);
	struct stat file;
	struct utsname kernel;
	char link[REPLICA_PATH_CAPACITY], input[KEY_INPUT_BYTES];
	if (stat(path, &file) != 0 || uname(&kernel) != 0)
		return STATUS_INPUT_OUTPUT_ERROR;
	const int prefix = snprintf(input, sizeof(input),
				    "kernel=%s\nphysical=%016" PRIx64
				    "\nexternal=%u\n",
				    kernel.release, physical,
				    device_info.external ? 1u : 0u);
	if (prefix < 0 || (size_t)prefix >= sizeof(input))
		return STATUS_UNSUPPORTED;
	size_t used = (size_t)prefix;
	/* Filesystem UUID binds partitions independently of device-number renumbering. */
	DIR *const uuids = opendir("/dev/disk/by-uuid");
	bool uuid_found = false;
	if (uuids != NULL) {
		struct dirent *entry;
		uint32_t count = 0;
		while (count++ < MOST_UUIDS &&
		       (entry = readdir(uuids)) != NULL) {
			struct stat block;
			const int length = snprintf(link, sizeof(link),
						    "/dev/disk/by-uuid/%s",
						    entry->d_name);
			if (length > 0 && (size_t)length < sizeof(link) &&
			    stat(link, &block) == 0 && S_ISBLK(block.st_mode) &&
			    block.st_rdev == file.st_dev) {
				const int added = snprintf(input + used,
							   sizeof(input) - used,
							   "uuid=%s\n",
							   entry->d_name);
				uuid_found = added > 0 &&
					     (size_t)added <
						     sizeof(input) - used;
				if (uuid_found)
					used += (size_t)added;
				break;
			}
		}
		(void)closedir(uuids);
	}
	FILE *const mounts = setmntent("/proc/self/mounts", "r");
	bool mount_found = false;
	if (mounts != NULL) {
		struct mntent record, *entry;
		char buffer[KEY_INPUT_BYTES];
		while ((entry = getmntent_r(mounts, &record, buffer,
					    sizeof(buffer))) != NULL) {
			struct stat mounted;
			if (strcmp(entry->mnt_dir, device_info.mount) == 0 &&
			    stat(entry->mnt_fsname, &mounted) == 0 &&
			    S_ISBLK(mounted.st_mode) &&
			    mounted.st_rdev == file.st_dev) {
				const int added = snprintf(
					input + used, sizeof(input) - used,
					"mount=%s\nfs=%s\noptions=%s\n",
					entry->mnt_dir, entry->mnt_type,
					entry->mnt_opts);
				mount_found = added > 0 &&
					      (size_t)added <
						      sizeof(input) - used;
				if (mount_found)
					used += (size_t)added;
				break;
			}
		}
		(void)endmntent(mounts);
	}

	for (uint32_t leaf = 0; leaf < device_info.count; leaf++) {
		char device[REPLICA_PATH_CAPACITY];
		memcpy(device, device_info.sysfs[leaf], sizeof(device));
		bool identified = append_udev(input, &used, device);
		identified = append_file(input, &used, device, "wwid") ||
			     identified;
		(void)append_file(input, &used, device,
				  "queue/logical_block_size");
		(void)append_file(input, &used, device,
				  "queue/physical_block_size");
		(void)append_file(input, &used, device, "device/model");
		identified =
			append_file(input, &used, device, "device/serial") ||
			identified;
		(void)append_file(input, &used, device, "device/rev");
		char *slash = strrchr(device, '/');
		if (slash != NULL &&
		    strncmp(slash + 1, "nvme", strlen("nvme")) == 0) {
			*slash = '\0';
			if (!append_file(input, &used, device, "model") ||
			    !append_file(input, &used, device, "serial") ||
			    !append_file(input, &used, device, "firmware_rev"))
				return STATUS_UNSUPPORTED;
			identified = true;
		}
		bool bus_found = false;
		for (uint32_t ancestor = 0; ancestor < MOST_ANCESTORS;
		     ancestor++) {
			const size_t saved = used;
			if (append_file(input, &used, device,
					"current_link_speed") &&
			    append_file(input, &used, device,
					"current_link_width") &&
			    append_file(input, &used, device,
					"max_link_speed") &&
			    append_file(input, &used, device,
					"max_link_width")) {
				const int address = snprintf(
					input + used, sizeof(input) - used,
					"pci=%s\n", device);
				if (address < 0 ||
				    (size_t)address >= sizeof(input) - used)
					return STATUS_UNSUPPORTED;
				used += (size_t)address;
				bus_found = true;
				break;
			}
			used = saved;
			if (append_file(input, &used, device, "idVendor") &&
			    append_file(input, &used, device, "idProduct") &&
			    append_file(input, &used, device, "bcdDevice") &&
			    append_file(input, &used, device, "speed") &&
			    append_file(input, &used, device, "devpath")) {
				char controller[REPLICA_PATH_CAPACITY];
				memcpy(controller, device, strlen(device) + 1);
				char *const usb = strstr(controller, "/usb");
				if (usb != NULL)
					*usb = '\0';
				const int address = snprintf(
					input + used, sizeof(input) - used,
					"usb_controller=%s\n", controller);
				if (address < 0 ||
				    (size_t)address >= sizeof(input) - used)
					return STATUS_UNSUPPORTED;
				used += (size_t)address;
				bus_found = true;
				break;
			}
			used = saved;
			if (append_file(input, &used, device, "cid") &&
			    append_file(input, &used, device, "manfid")) {
				(void)append_file(input, &used, device,
						  "fwrev");
				(void)append_file(input, &used, device,
						  "hwrev");
				identified = true;
				bus_found = true;
				break;
			}
			used = saved;
			slash = strrchr(device, '/');
			if (slash == NULL || slash == device)
				break;
			*slash = '\0';
		}
		if (!identified || !bus_found)
			return STATUS_UNSUPPORTED;
	}
	char result[SHA256_HEX_BYTES];
	if (!uuid_found || !mount_found || !hash_memory(input, used, result))
		return STATUS_UNSUPPORTED;
	memcpy(key, result, sizeof(result));
	*description = device_info;
	return STATUS_OK;
}

/* Explicit preparation shares the startup parser/hash, but never runs from startup. */
result_status prepare_hash(const void *bytes, size_t count,
			   char output[SHA256_HEX_BYTES])
{
	if (bytes == NULL || output == NULL)
		return STATUS_INVALID_ARGUMENT;
	char value[SHA256_HEX_BYTES];
	if (!hash_memory(bytes, count, value))
		return STATUS_INPUT_OUTPUT_ERROR;
	memcpy(output, value, sizeof(value));
	return STATUS_OK;
}

result_status prepare_hash_two(const void *first, const void *second,
			       size_t count,
			       char first_output[SHA256_HEX_BYTES],
			       char second_output[SHA256_HEX_BYTES])
{
	if (first == NULL || second == NULL || first_output == NULL ||
	    second_output == NULL)
		return STATUS_INVALID_ARGUMENT;
	unsigned char first_digest[SHA256_DIGEST_BYTES],
		second_digest[SHA256_DIGEST_BYTES];
	if (sha256_of_two(first, second, count, first_digest, second_digest) !=
	    STATUS_OK)
		return STATUS_INPUT_OUTPUT_ERROR;
	prepare_digest_text(first_digest, first_output);
	prepare_digest_text(second_digest, second_output);
	return STATUS_OK;
}

result_status prepare_manifest_read(const char *path,
				    struct prepare_manifest *output)
{
	if (path == NULL || output == NULL)
		return STATUS_INVALID_ARGUMENT;
	struct prepare_document document;
	if (!prepare_document_open(path, &document))
		return STATUS_INPUT_OUTPUT_ERROR;
	struct prepare_manifest *const value = calloc(1, sizeof(*value));
	uint32_t schema = 0;
	bool valid =
		value != NULL &&
		prepare_document_field(&document, document.root, "schema",
				       UINT32_MAX, &schema) &&
		schema == PREPARE_MANIFEST_SCHEMA &&
		prepare_document_text(&document,
				      prepare_document_member(&document,
							      document.root,
							      "source"),
				      value->source, sizeof(value->source)) &&
		prepare_document_text(
			&document,
			prepare_document_member(&document, document.root,
						"pack_id"),
			value->pack_identity, sizeof(value->pack_identity)) &&
		prepare_json_number(prepare_document_member(
					    &document, document.root, "bytes"),
				    INT64_MAX, &value->bytes) &&
		value->bytes != 0 &&
		prepare_json_number(
			prepare_document_member(&document, document.root,
						"chunk_bytes"),
			PREPARE_MOST_CHUNK_BYTES, &value->chunk_bytes) &&
		value->chunk_bytes >= PACK_BLOCK_BYTES &&
		value->chunk_bytes % PACK_BLOCK_BYTES == 0 &&
		value->bytes % PACK_BLOCK_BYTES == 0 &&
		(value->bytes - 1u) / value->chunk_bytes < PREPARE_CHUNKS_MOST;
	const struct json_value chunks =
		prepare_document_member(&document, document.root, "chunks");
	valid = valid && chunks.text != NULL &&
		chunks.text[chunks.begin] == '[';
	size_t cursor = chunks.begin;
	struct json_value hash;
	if (valid)
		value->chunks =
			(uint32_t)((value->bytes - 1u) / value->chunk_bytes +
				   1u);
	while (valid && json_next(chunks, &cursor, NULL, &hash)) {
		valid = value->known < value->chunks &&
			prepare_document_text(&document, hash,
					      value->hashes[value->known],
					      SHA256_HEX_BYTES) &&
			prepare_hex_key(value->hashes[value->known]);
		if (valid)
			value->known++;
	}
	prepare_document_close(&document);
	if (valid)
		*output = *value;
	free(value);
	return valid ? STATUS_OK : STATUS_CORRUPT_PACK;
}
