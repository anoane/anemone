/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* The inventory and mutations share one walk. No search path, receipt or model option is a deletion path.
 * Only canonical children of an opened replica directory can be changed. */
#include "replica_internal.h"
#include "replica_prepare.h"
#include "common/hooks.h"
#include "engine/formats/fitq/fitq2_check.h"
#include "models/model_registry.h"
#include "models/model_snapshot.h"
#include "engine/storage/io/storage_exl3.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/openat2.h>
#include <signal.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <sys/file.h>
#include <sys/syscall.h>
#include <sys/xattr.h>
#include <time.h>
#include <unistd.h>

#define RECEIPT_FIELDS 3
#define PART_FIELDS 5
#define DIGEST_LENGTH 16u
#define GB 1000000000.0
#define BLOCK_BYTES 512u
#define SECOND_NS 1000000000ull
#define DEFAULT_SECONDS 1650u
#define RATE_DEFAULT 0u
#define EXIT_USAGE 2
#define EXIT_RESUME 75
#define FIRST_ARGUMENT 3
#define ACTION_ARGUMENT 2
#define DECIMAL 10
#define HEX 16
#define NAME_BYTES 128u
#define OWN_DIRECTORY "user.anemone.directory"
#define COPY_PENDING "user.anemone.copy"
#define PUNCH_PENDING "user.anemone.remove"
#define PARTIAL ".creating"
#define NEW_RECEIPT ".receipt.next"
#define SEARCH_COMPONENTS 2u
#define OWN_MODE 0700
#define FILE_MODE 0600
#define TABLE_MAX_ENTRIES 65536u
#define ARGUMENTS_MOST 32
enum action { LIST, CREATE, VERIFY, DELETE };
#define FOLDER_SUFFIX ".fitq2"
#define FOLDER_ATTRIBUTE "user.anemone.fitq2"
#define MEMBER_ATTRIBUTE "user.anemone.shard"
#define MANIFEST "fitq_manifest.json"
#define SHARDS_MOST 4096u
struct options {
	struct fitq2_container folder;
	unsigned char manifest_digest[SHA256_DIGEST_BYTES];
	uint64_t manifest_bytes;
	uint32_t *roles;

	const char *model, *drives, *models[ARGUMENTS_MOST];
	uint32_t model_count;
	char source[PATH_MAX], digest[SHA256_HEX_BYTES];
	enum action action;
	uint32_t parts, copies, floor, workers, rate, seconds, external, plan,
		yes, all, stale, json;
	uint64_t deadline;
	uint32_t made, found, rows;
	uint64_t bytes;
	bool missing, source_shown;
	int result;
	struct pack_header header;
	struct storage_parts layout;
};
struct receipt {
	struct stat file;
	struct pack_header header;
	char source[PATH_MAX];
	uint32_t parts;
	uint64_t inode;
};
struct drive {
	uint64_t reserved;
	struct local_device_description device;
	char path[PATH_MAX];
	const char *reason;
};
struct entry {
	struct receipt receipt;
	struct stat file;
	char base[NAME_BYTES], name[NAME_BYTES], side[NAME_BYTES],
		path[PATH_MAX];
	int directory, descriptor;
	bool partial, stale, busy, punching, unknown;
	int current, earlier;
};

static uint64_t now_ns(void)
{
	struct timespec time;
	return clock_gettime(CLOCK_MONOTONIC, &time) == 0 ?
		       (uint64_t)time.tv_sec * SECOND_NS +
			       (uint64_t)time.tv_nsec :
		       UINT64_MAX;
}
static bool number(const char *text, uint32_t least, uint32_t most,
		   uint32_t *value)
{
	if (*text == '\0' || text[strspn(text, "0123456789")] != '\0')
		return false;
	errno = 0;
	const unsigned long count = strtoul(text, NULL, DECIMAL);
	if (errno != 0 || count < least || count > most)
		return false;
	*value = (uint32_t)count;
	return true;
}
static bool parse(struct options *options, int count, char **arguments)
{
	if (count < FIRST_ARGUMENT || count > ARGUMENTS_MOST)
		return false;
	const char *action = arguments[ACTION_ARGUMENT];
	if (strcmp(action, "list") == 0)
		options->action = LIST;
	else if (strcmp(action, "create") == 0)
		options->action = CREATE;
	else if (strcmp(action, "verify") == 0)
		options->action = VERIFY;
	else if (strcmp(action, "delete") == 0)
		options->action = DELETE;
	else
		return false;
	struct option {
		const char *name;
		enum action action;
		uint32_t *value;
		uint32_t least, most;
	};
	const struct option values[] = {
		{ "--json", LIST, &options->json, 0, 1 },
		{ "--copies", CREATE, &options->copies, 1, MOUNTS_MOST },
		{ "--plan", CREATE, &options->plan, 0, 1 },
		{ "--replica_external", CREATE, &options->external, 0, 1 },
		{ "--replica_floor_percent", CREATE, &options->floor, 0,
		  LOCAL_DEVICE_PERCENT - 1u },
		{ "--copy_workers", CREATE, &options->workers, 1,
		  PREPARE_COPY_WORKERS_MOST },
		{ "--rate_mib", CREATE, &options->rate, 0, UINT32_MAX },
		{ "--seconds", CREATE, &options->seconds, 1, UINT32_MAX },
		{ "--all_models", DELETE, &options->all, 1, 1 },
		{ "--yes", DELETE, &options->yes, 0, 1 },
		{ "--stale", DELETE, &options->stale, 0, 1 }
	};
	for (int index = FIRST_ARGUMENT; index < count; index++) {
		const char *word = arguments[index];
		if (word[0] != '-') {
			if ((options->action == DELETE &&
			     options->model != NULL) ||
			    word[0] == '\0')
				return false;
			struct stat current;
			const bool exists = stat(word, &current) == 0;
			for (uint32_t item = 0; item < options->model_count;
			     item++) {
				struct stat prior;
				const char *path = options->models[item];
				if (strcmp(word, path) == 0 ||
				    (exists && stat(path, &prior) == 0 &&
				     current.st_dev == prior.st_dev &&
				     current.st_ino == prior.st_ino)) {
					(void)fprintf(
						stderr,
						"replicas: repeated model %s\n",
						word);
					return false;
				}
			}
			options->models[options->model_count++] = word;
			options->model = word;
			continue;
		}
		const char *equal = strchr(word, '=');
		if (equal == NULL || equal[1] == '\0')
			return false;
		const size_t length = (size_t)(equal - word);
		for (int previous = FIRST_ARGUMENT; previous < index;
		     previous++)
			if (strncmp(word, arguments[previous], length + 1u) ==
			    0)
				return false;
		if (strncmp(word, "--parts=", strlen("--parts=")) == 0) {
			if (strcmp(equal + 1, "weights") == 0)
				options->parts = STORAGE_WEIGHTS;
			else if (strcmp(equal + 1, "engrams") == 0)
				options->parts = STORAGE_ENGRAMS;
			else if (strcmp(equal + 1, "all") != 0)
				return false;
		} else if (strncmp(word, "--drives=", strlen("--drives=")) ==
			   0) {
			options->drives = equal + 1;
			if (strcmp(options->drives, "auto") == 0)
				options->drives = NULL;
			else if (equal[1] != '/' ||
				 strstr(equal, ",,") != NULL ||
				 word[strlen(word) - 1u] == ',')
				return false;
		} else {
			bool valid = false;
			for (size_t item = 0;
			     item < sizeof(values) / sizeof(values[0]);
			     item++) {
				const struct option *value = &values[item];
				if (value->action == options->action &&
				    strlen(value->name) == length &&
				    strncmp(word, value->name, length) == 0)
					valid = number(equal + 1, value->least,
						       value->most,
						       value->value);
			}
			if (!valid)
				return false;
		}
	}
	return (options->action != DELETE ||
		((options->model != NULL) != (options->all != 0))) &&
	       (options->action != CREATE || options->model != NULL);
}
static bool same(const struct stat *a, const struct stat *b)
{
	return a->st_dev == b->st_dev && a->st_ino == b->st_ino;
}
static bool owned(const struct stat *file)
{
	return S_ISREG(file->st_mode) && file->st_uid == geteuid() &&
	       file->st_size >= 0 && file->st_blocks >= 0;
}
static bool matches(int directory, const char *name, const struct stat *file)
{
	struct stat current;
	return fstatat(directory, name, &current, AT_SYMLINK_NOFOLLOW) == 0 &&
	       owned(&current) && same(&current, file) &&
	       current.st_nlink == file->st_nlink;
}
static bool absent(int directory, const char *name)
{
	struct stat ignored;
	return fstatat(directory, name, &ignored, AT_SYMLINK_NOFOLLOW) != 0 &&
	       errno == ENOENT;
}
static int checked_open(int parent, const char *path, int flags)
{
	const struct open_how how = {
		.flags = (uint64_t)(unsigned)(flags | O_CLOEXEC | O_NOFOLLOW |
					      O_NONBLOCK),
		.resolve = RESOLVE_NO_SYMLINKS |
			   (parent == AT_FDCWD ?
				    0u :
				    RESOLVE_BENEATH | RESOLVE_NO_XDEV)
	};
	return (int)syscall(SYS_openat2, parent, path, &how, sizeof(how));
}
static bool directory_owned(int directory)
{
	struct stat file;
	return fstat(directory, &file) == 0 && S_ISDIR(file.st_mode) &&
	       file.st_uid == geteuid() && (file.st_mode & S_IWOTH) == 0;
}
static bool child_make(int parent, const char *name)
{
	if (parent < 0 || mkdirat(parent, name, OWN_MODE) != 0)
		return false;
	int child = checked_open(parent, name, O_RDONLY | O_DIRECTORY);
	if (child < 0)
		return false;
	const bool good = fsetxattr(child, OWN_DIRECTORY, name, strlen(name),
				    XATTR_CREATE) == 0 &&
			  fsync(child) == 0 && fsync(parent) == 0;
	(void)close(child);
	return good;
}
/* The final two components are fixed by replica_directories. The prefix is a mount or HOME. */
static int directory_open(const char *path, dev_t device, bool make, bool plan)
{
	char buffer[PATH_MAX];
	(void)snprintf(buffer, sizeof(buffer), "%s", path);
	char *leaf = strrchr(buffer, '/');
	if (leaf == NULL)
		return -1;
	*leaf = '\0';
	char *first = strrchr(buffer, '/');
	if (first == NULL)
		return -1;
	*first = '\0';
	const char *components[] = { first + 1, leaf + 1 };
	int folder = checked_open(AT_FDCWD, *buffer == '\0' ? "/" : buffer,
				  O_DIRECTORY | O_RDONLY);
	struct stat file;
	if (folder < 0)
		return -1;
	if (fstat(folder, &file) != 0 || file.st_dev != device) {
		(void)close(folder);
		return -1;
	}
	for (size_t level = 0;
	     level < sizeof(components) / sizeof(components[0]); level++) {
		const char *name = components[level];
		int child = checked_open(folder, name, O_DIRECTORY | O_RDONLY);
		if (child < 0 && errno == ENOENT && make) {
			if (plan && faccessat(folder, ".", W_OK | X_OK,
					      AT_EACCESS) == 0)
				return folder;
			if (!plan && child_make(folder, name))
				child = checked_open(folder, name,
						     O_DIRECTORY | O_RDONLY);
		}
		(void)close(folder);
		if (child < 0)
			return -1;
		folder = child;
	}
	if (!directory_owned(folder) ||
	    (make && faccessat(folder, ".", W_OK | X_OK, AT_EACCESS) != 0)) {
		(void)close(folder);
		return -1;
	}
	return folder;
}
static bool directory_same(int directory, const char *path)
{
	struct stat file, now;
	if (directory < 0)
		return false;
	int opened = checked_open(AT_FDCWD, path, O_DIRECTORY | O_RDONLY);
	if (opened < 0)
		return false;
	const bool valid = fstat(directory, &file) == 0 &&
			   fstat(opened, &now) == 0 && same(&file, &now);
	(void)close(opened);
	return valid;
}
/* Only the two search components can be ours. The mount point and HOME are never removed. */
static void directory_clean(const char *path, int folder)
{
	char buffer[PATH_MAX];
	(void)snprintf(buffer, sizeof(buffer), "%s", path);
	int child = dup(folder);
	for (unsigned level = 0; child >= 0 && level < SEARCH_COMPONENTS;
	     level++) {
		char *leaf = strrchr(buffer, '/');
		if (leaf == NULL || leaf == buffer)
			break;
		*leaf++ = '\0';
		char tag[NAME_BYTES];
		struct stat opened, named;
		if (!directory_owned(child) || fstat(child, &opened) != 0 ||
		    fgetxattr(child, OWN_DIRECTORY, tag, sizeof(tag)) !=
			    (ssize_t)strlen(leaf) ||
		    memcmp(leaf, tag, strlen(leaf)) != 0)
			break;
		int parent =
			checked_open(AT_FDCWD, buffer, O_DIRECTORY | O_RDONLY);
		if (parent < 0)
			break;
		bool removed = fstatat(parent, leaf, &named,
				       AT_SYMLINK_NOFOLLOW) == 0 &&
			       same(&named, &opened) &&
			       unlinkat(parent, leaf, AT_REMOVEDIR) == 0 &&
			       fsync(parent) == 0;
		(void)close(child);
		child = parent;
		if (!removed)
			break;
	}
	if (child >= 0)
		(void)close(child);
}
static bool stamp_equal(const struct stat *a, const struct stat *b)
{
	return same(a, b) && a->st_size == b->st_size &&
	       a->st_mtim.tv_sec == b->st_mtim.tv_sec &&
	       a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
	       a->st_ctim.tv_sec == b->st_ctim.tv_sec &&
	       a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}
static bool canonical(const char *text, struct receipt *receipt)
{
	char expected[RECEIPT_CAPACITY], parts[NAME_BYTES] = "";
	uint64_t bytes = 0, digest = 0, inode = 0;
	const int fields =
		sscanf(text,
		       "anemone replica 1\nsource %4095[^\n]\nbytes %20" SCNu64
		       "\nheader_digest %16" SCNx64,
		       receipt->source, &bytes, &digest);
	uint32_t held = STORAGE_ALL;
	if (fields != RECEIPT_FIELDS) {
		if (sscanf(text,
			   "anemone replica 2\nsource %4095[^\n]\nbytes %20" SCNu64
			   "\nheader_digest %16" SCNx64
			   "\nparts %127s\ninode %20" SCNu64,
			   receipt->source, &bytes, &digest, parts,
			   &inode) != PART_FIELDS)
			return false;
		held = strcmp(parts, "weights") == 0 ? STORAGE_WEIGHTS :
						       STORAGE_ENGRAMS;
	}
	receipt->header.file_byte_count = bytes;
	receipt->header.header_digest = digest;
	receipt->parts = held;
	receipt->inode = inode;
	return bytes != 0 && bytes <= INT64_MAX && receipt->source[0] == '/' &&
	       prepare_utf8_text(receipt->source) &&
	       replica_part_text(expected, receipt->source, &receipt->header,
				 held, inode) &&
	       strcmp(text, expected) == 0;
}
static bool read_receipt(int directory, const char *name,
			 struct receipt *receipt)
{
	char text[RECEIPT_CAPACITY];
	int file = checked_open(directory, name, O_RDONLY);
	if (file < 0)
		return false;
	bool good = fstat(file, &receipt->file) == 0 && owned(&receipt->file) &&
		    receipt->file.st_nlink == 1 &&
		    (uint64_t)receipt->file.st_size < sizeof(text) &&
		    read(file, text, sizeof(text)) == receipt->file.st_size;
	(void)close(file);
	if (!good)
		return false;
	text[receipt->file.st_size] = '\0';
	return strlen(text) == (size_t)receipt->file.st_size &&
	       canonical(text, receipt);
}
static bool checkpoint(int descriptor, const struct stat *file,
		       struct receipt *receipt)
{
	char text[RECEIPT_CAPACITY];
	ssize_t length =
		fgetxattr(descriptor, COPY_PENDING, text, sizeof(text));
	if (length <= 0 || (size_t)length >= sizeof(text))
		return false;
	text[length] = '\0';
	return strlen(text) == (size_t)length && canonical(text, receipt) &&
	       (receipt->inode == 0 || receipt->inode == file->st_ino);
}
static bool pack_read(const char *path, struct pack_header *header,
		      struct storage_parts *layout)
{
	const struct storage_operations_record *storage =
		storage_for_path(path);
	struct storage_reader *reader = NULL;
	struct pack_record *pack = NULL;
	bool good = storage->reader_open(&path, 1, &reader) == STATUS_OK &&
		    pack_open_entry(storage, reader, &pack) == STATUS_OK;
	if (good) {
		*header = *pack_header_of(pack);
		if (layout != NULL)
			good = storage_parts_layout(pack, layout);
	}
	pack_close(pack);
	storage->reader_close(reader);
	return good;
}
static bool manifest_hash(const char *source,
			  unsigned char digest[SHA256_DIGEST_BYTES],
			  uint64_t *size)
{
	int directory = checked_open(AT_FDCWD, source, O_RDONLY | O_DIRECTORY);
	if (directory < 0)
		return false;
	int file = checked_open(directory, MANIFEST, O_RDONLY);
	(void)close(directory);
	if (file < 0)
		return false;
	struct stat before, after;
	const bool good =
		fstat(file, &before) == 0 && S_ISREG(before.st_mode) &&
		before.st_size > 0 &&
		(uint64_t)before.st_size <= PACK_MAXIMUM_TABLES_BYTES &&
		fitq2_file_digest(file, (uint64_t)before.st_size, digest) ==
			STATUS_OK &&
		fstat(file, &after) == 0 && stamp_equal(&before, &after);
	if (good)
		*size = (uint64_t)before.st_size;
	(void)close(file);
	return good;
}
static bool folder_open(struct options *options)
{
	if (!manifest_hash(options->source, options->manifest_digest,
			   &options->manifest_bytes)) {
		(void)fputs(
			"replicas: missing fitq_manifest.json. Official safetensors folders have no trusted extent "
			"digests for a second copy. Convert the folder to a pack first.\n",
			stderr);
		return false;
	}
	struct fitq2_container *folder = &options->folder;
	const struct model_entry *model = model_registry_default();
	const struct fitq2_expert_shape *experts =
		model != NULL && model->snapshot != NULL ?
			&model->snapshot->fitq2.experts :
			NULL;
	char problem[FITQ2_PROBLEM_BYTES] = "";
	if (fitq2_container_open(options->source, experts, folder, problem) !=
		    STATUS_OK ||
	    folder->shard_count > SHARDS_MOST) {
		(void)fprintf(stderr, "replicas: FITQ 2.0 refused: %s\n",
			      problem);
		return false;
	}
	prepare_digest_text(folder->weights_sha256, options->digest);
	options->roles = calloc((size_t)folder->shard_count + 1u,
				sizeof(*options->roles));
	if (options->roles == NULL)
		return false;
	bool tables = false, missing = false;
	for (uint32_t index = 0; index < folder->record_count; index++) {
		const struct fitq2_record *record = &folder->records[index];
		const bool rows = record->kind == FITQ2_PACKEDROW &&
				  record->inputs == FITQ2_TILE_VALUES &&
				  record->outputs != 0;
		tables = tables || rows;
		missing = missing ||
			  (rows && !folder->shards[record->shard].is_present);
		options->roles[record->shard] |= rows ? STORAGE_ENGRAMS :
							STORAGE_WEIGHTS;
	}
	if (options->action == CREATE && options->parts == STORAGE_ENGRAMS &&
	    (!tables || missing)) {
		(void)fputs(
			"replicas: this FITQ 2.0 folder has no complete packed n-gram tables for --fitq2_tables=1\n",
			stderr);
		return false;
	}
	return true;
}
static bool model_open(struct options *options)
{
	if (options->model == NULL)
		return true;
	if (options->action != CREATE &&
	    (strlen(options->model) == DIGEST_LENGTH ||
	     strlen(options->model) == SHA256_HEX_BYTES - 1u) &&
	    strspn(options->model, "0123456789abcdef") ==
		    strlen(options->model)) {
		(void)snprintf(options->digest, sizeof(options->digest), "%s",
			       options->model);
		return true;
	}
	if (realpath(options->model, options->source) == NULL) {
		if (errno != ENOENT || options->action == CREATE ||
		    strlen(options->model) >= PATH_MAX)
			return false;
		char path[PATH_MAX], parent[PATH_MAX];
		(void)snprintf(path, sizeof(path), "%s", options->model);
		char *leaf = strrchr(path, '/');
		if (leaf != NULL)
			*leaf++ = '\0';
		if (realpath(leaf == NULL  ? "." :
			     *path == '\0' ? "/" :
					     path,
			     parent) == NULL)
			return false;
		int n = snprintf(options->source, sizeof(options->source),
				 "%s%s%s", parent,
				 strcmp(parent, "/") == 0 ? "" : "/",
				 leaf != NULL ? leaf : path);
		if (n <= 0 || n >= PATH_MAX)
			return false;
		(void)fprintf(
			stderr,
			"replicas: source %s is gone. Use the digest listed for it.\n",
			options->source);
		options->missing = true;
		options->action = LIST;
		return true;
	}
	if (strchr(options->source, '\n') != NULL ||
	    !prepare_utf8_text(options->source))
		return false;
	struct stat source;
	if (stat(options->source, &source) != 0)
		return false;
	if (S_ISDIR(source.st_mode))
		return folder_open(options);
	if (!S_ISREG(source.st_mode) ||
	    !pack_read(options->source, &options->header, &options->layout))
		return false;
	if (options->action == CREATE &&
	    (storage_for_path(options->source) != &storage_direct ||
	     (options->parts == STORAGE_ENGRAMS &&
	      options->layout.count == 0))) {
		(void)fprintf(
			stderr,
			"replicas: use replicate for an EXL3 map. Engrams need n-gram tables\n");
		return false;
	}
	(void)snprintf(options->digest, sizeof(options->digest), "%016" PRIx64,
		       options->header.header_digest);
	return true;
}
static bool file_path(int descriptor, char path[NAME_BYTES])
{
	int length = snprintf(path, NAME_BYTES, "/proc/self/fd/%d", descriptor);
	return length > 0 && length < (int)NAME_BYTES;
}
static bool name_join(char name[NAME_BYTES], const char *base,
		      const char *suffix)
{
	int length = snprintf(name, NAME_BYTES, "%s%s", base, suffix);
	return length > 0 && length < (int)NAME_BYTES;
}
static bool entry_names(struct entry *entry, int directory, const char *parent,
			uint64_t digest, bool partial)
{
	entry->directory = directory;
	entry->partial = partial;
	(void)snprintf(entry->base, sizeof(entry->base), REPLICA_NAME_FORMAT,
		       digest);
	if (!name_join(entry->name, entry->base, partial ? PARTIAL : "") ||
	    !name_join(entry->side, entry->base, REPLICA_RECEIPT_SUFFIX))
		return false;
	int length = snprintf(entry->path, sizeof(entry->path), "%s/%s", parent,
			      entry->name);
	return length > 0 && length < PATH_MAX;
}
static bool link_file(int file, int directory, const char *name)
{
	char path[NAME_BYTES];
	return file_path(file, path) &&
	       linkat(AT_FDCWD, path, directory, name, AT_SYMLINK_FOLLOW) ==
		       0 &&
	       fsync(directory) == 0;
}
static bool publish(struct entry *entry, const char *text)
{
	const int directory = entry->directory;
	char next[NAME_BYTES];
	if (directory < 0 || !name_join(next, entry->base, NEW_RECEIPT))
		return false;
	if (absent(directory, next)) {
		int file = openat(directory, ".",
				  O_TMPFILE | O_WRONLY | O_CLOEXEC, FILE_MODE);
		if (file < 0)
			return false;
		const bool written = !FAULT_POINT(replica_receipt_full) &&
				     write(file, text, strlen(text)) ==
					     (ssize_t)strlen(text) &&
				     !FAULT_POINT(replica_receipt_sync) &&
				     fsync(file) == 0 &&
				     link_file(file, directory, next);
		(void)close(file);
		if (!written)
			return false;
	}
	struct receipt pending = { 0 };
	char actual[RECEIPT_CAPACITY];
	if (!read_receipt(directory, next, &pending) ||
	    !replica_part_text(actual, pending.source, &pending.header,
			       pending.parts, pending.inode) ||
	    strcmp(actual, text) != 0)
		return false;
	const bool replacing = entry->receipt.file.st_ino != 0;
	if (FAULT_POINT(replica_kill_before_receipt))
		(void)raise(SIGKILL);
	if (!matches(directory, entry->base, &entry->file) ||
	    (replacing &&
	     !matches(directory, entry->side, &entry->receipt.file)) ||
	    !matches(directory, next, &pending.file) ||
	    renameat2(directory, next, directory, entry->side,
		      replacing ? 0u : RENAME_NOREPLACE) != 0 ||
	    FAULT_POINT(replica_receipt_directory_sync) ||
	    fsync(directory) != 0)
		return false;
	if (FAULT_POINT(replica_kill_after_receipt))
		(void)raise(SIGKILL);
	return true;
}
static bool discard_attribute(int file, const char *name)
{
	return fremovexattr(file, name) == 0 || errno == ENODATA;
}
static bool set_parts(int file, const struct storage_parts *layout)
{
	return (layout->held == STORAGE_ALL ?
			discard_attribute(file, STORAGE_PARTS_ATTRIBUTE) :
			fsetxattr(file, STORAGE_PARTS_ATTRIBUTE, layout,
				  sizeof(*layout), 0) == 0) &&
	       fsync(file) == 0;
}
static bool lease(int descriptor)
{
	/* A write lease fails even for a reader that never used flock. A lease break interrupts the
	 * operation at its next check. No wait for the other process, no /proc process scan. */
	return fcntl(descriptor, F_SETLEASE, F_WRLCK) == 0;
}
static bool valid_lease(struct entry *entry)
{
	struct stat file;
	return fcntl(entry->descriptor, F_GETLEASE) == F_WRLCK &&
	       fstat(entry->descriptor, &file) == 0 &&
	       same(&file, &entry->file) &&
	       file.st_nlink == entry->file.st_nlink &&
	       matches(entry->directory, entry->name, &entry->file);
}
static uint64_t wanted_bytes(const struct storage_parts *layout, uint64_t size,
			     uint32_t parts)
{
	uint64_t tables = 0;
	for (uint32_t index = 0; index < layout->count; index++)
		tables += layout->end[index] - layout->start[index];
	return parts == STORAGE_ALL	? size :
	       parts == STORAGE_ENGRAMS ? layout->index_end + tables :
					  size - tables;
}
static bool span_add(struct prepare_range *ranges, uint32_t *chunks,
		     uint64_t start, uint64_t end)
{
	while (start < end) {
		if (*chunks == PREPARE_CHUNKS_MOST)
			return false;
		uint64_t bytes = end - start < PREPARE_CHUNK_BYTES ?
					 end - start :
					 PREPARE_CHUNK_BYTES;
		ranges[*chunks] = (struct prepare_range){ .offset = start,
							  .bytes = bytes };
		(*chunks)++;
		start += bytes;
	}
	return true;
}
/* The same partition drives allocation, copying and hole punching. Never remove the index. */
static bool spans(const struct storage_parts *layout, uint64_t size,
		  uint32_t parts, bool index, struct prepare_range *ranges,
		  uint32_t *chunks)
{
	if (parts == STORAGE_ALL)
		return span_add(ranges, chunks, 0, size);
	uint64_t start = layout->index_end;
	if (index && !span_add(ranges, chunks, 0, start))
		return false;
	for (uint32_t table = 0; table < layout->count; table++) {
		if (parts == STORAGE_WEIGHTS &&
		    !span_add(ranges, chunks, start, layout->start[table]))
			return false;
		if (parts == STORAGE_ENGRAMS &&
		    !span_add(ranges, chunks, layout->start[table],
			      layout->end[table]))
			return false;
		start = layout->end[table];
	}
	return parts != STORAGE_WEIGHTS ||
	       span_add(ranges, chunks, start, size);
}
static bool remove_sidecar(const struct entry *entry, const char *parent,
			   const char *suffix, int lock)
{
	char name[NAME_BYTES];
	int directory = entry->directory;
	if (lock >= 0 && lock == entry->earlier) {
		int length = snprintf(name, sizeof(name), ".%s.copy.lock",
				      entry->base);
		if (length <= 0 || length >= (int)sizeof(name))
			return false;
	} else if (!name_join(name, entry->base, suffix))
		return false;
	if (absent(directory, name))
		return true;
	int file = lock >= 0 ? lock : checked_open(directory, name, O_RDONLY);
	if (file < 0)
		return false;
	char digest[DIGEST_LENGTH + 1u];
	(void)snprintf(digest, sizeof(digest), "%016" PRIx64,
		       entry->receipt.header.header_digest);
	struct stat info;
	bool ours = fstat(file, &info) == 0 && owned(&info) &&
		    info.st_nlink == 1;
	if (ours && lock >= 0)
		ours = info.st_size == 0;
	else if (ours && strcmp(suffix, NEW_RECEIPT) == 0) {
		struct receipt pending = { 0 };
		ours = read_receipt(directory, name, &pending) &&
		       same(&info, &pending.file) &&
		       pending.header.header_digest ==
			       entry->receipt.header.header_digest &&
		       strcmp(pending.source, entry->receipt.source) == 0;
	} else if (ours)
		ours = replica_copy_sidecar(
			file, strcmp(suffix, ".copy-state") == 0,
			entry->file.st_ino != 0 ? entry->file.st_ino :
						  entry->receipt.inode,
			entry->receipt.header.file_byte_count, digest);
	bool good = !ours || (directory_same(directory, parent) &&
			      matches(directory, name, &info) &&
			      unlinkat(directory, name, 0) == 0 &&
			      fsync(directory) == 0);
	if (lock < 0)
		(void)close(file);
	return good;
}
static bool finish_removal(struct entry *entry, const char *parent)
{
	int directory = entry->directory;
	if (!absent(directory, entry->name) ||
	    !remove_sidecar(entry, parent, ".verified", -1) ||
	    !remove_sidecar(entry, parent, ".copy-state", -1) ||
	    !remove_sidecar(entry, parent, NEW_RECEIPT, -1) ||
	    (entry->current >= 0 &&
	     !remove_sidecar(entry, parent, ".copy-lock", entry->current)) ||
	    (entry->earlier >= 0 &&
	     !remove_sidecar(entry, parent, ".copy.lock", entry->earlier)))
		return false;
	if (FAULT_POINT(replica_kill_sidecars))
		(void)raise(SIGKILL);
	return entry->receipt.file.st_ino == 0 ||
	       (directory_same(directory, parent) &&
		absent(directory, entry->name) &&
		matches(directory, entry->side, &entry->receipt.file) &&
		unlinkat(directory, entry->side, 0) == 0 &&
		!FAULT_POINT(replica_delete_sync) && fsync(directory) == 0);
}
static bool punch(struct entry *entry, const char *parent,
		  struct storage_parts *layout, uint32_t parts)
{
	const int file = entry->descriptor;
	if (entry->file.st_nlink != 1 || !valid_lease(entry))
		return false;
	layout->held = STORAGE_ALL ^ parts;
	char text[RECEIPT_CAPACITY];
	if (!replica_part_text(text, entry->receipt.source,
			       &entry->receipt.header, layout->held,
			       entry->file.st_ino) ||
	    fsetxattr(file, PUNCH_PENDING, &parts, sizeof(parts), 0) != 0 ||
	    FAULT_POINT(replica_intent_sync) || fsync(file) != 0)
		return false;
	if (FAULT_POINT(replica_kill_intent))
		(void)raise(SIGKILL);
	if (!publish(entry, text) || !set_parts(file, layout) ||
	    !remove_sidecar(entry, parent, ".verified", -1))
		return false;
	if (FAULT_POINT(replica_kill_marked))
		(void)raise(SIGKILL);
	struct prepare_range *ranges =
		calloc(PREPARE_CHUNKS_MOST, sizeof(*ranges));
	uint32_t chunks = 0;
	bool good = ranges != NULL &&
		    spans(layout, entry->receipt.header.file_byte_count, parts,
			  false, ranges, &chunks);
	for (uint32_t chunk = 0; good && chunk < chunks; chunk++) {
		good = directory_same(entry->directory, parent) &&
		       valid_lease(entry) && !FAULT_POINT(replica_punch) &&
		       fallocate(file,
				 FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
				 (off_t)ranges[chunk].offset,
				 (off_t)ranges[chunk].bytes) == 0;
		if (FAULT_POINT(replica_kill_punch))
			(void)raise(SIGKILL);
	}
	free(ranges);
	if (!good || FAULT_POINT(replica_punch_sync) || fsync(file) != 0)
		return false;
	if (FAULT_POINT(replica_kill_punched))
		(void)raise(SIGKILL);
	return discard_attribute(file, PUNCH_PENDING) && fsync(file) == 0;
}
static bool remove_entry(struct entry *entry, const char *parent)
{
	int directory = entry->directory;
	const bool side = entry->receipt.file.st_ino != 0;
	if (FAULT_POINT(replica_pause_delete))
		(void)raise(SIGSTOP);
	if (FAULT_POINT(replica_kill_delete))
		(void)raise(SIGKILL);
	if (!directory_same(directory, parent) ||
	    (side && !matches(directory, entry->side, &entry->receipt.file)) ||
	    !valid_lease(entry) || unlinkat(directory, entry->name, 0) != 0 ||
	    FAULT_POINT(replica_unlink_sync) || fsync(directory) != 0)
		return false;
	if (FAULT_POINT(replica_kill_unlinked))
		(void)raise(SIGKILL);
	return entry->partial ? true : finish_removal(entry, parent);
}
enum source_state { CURRENT, CHANGED, UNKNOWN };
/* A failed read is not evidence that the source changed. In particular --stale must
 * never select a healthy file after an I/O error, a permission failure or a short allocation. */
static enum source_state source_state_of(const struct receipt *receipt)
{
	struct stat before, after;
	if (stat(receipt->source, &before) != 0)
		return errno == ENOENT || errno == ENOTDIR ? CHANGED : UNKNOWN;
	if (!S_ISREG(before.st_mode))
		return UNKNOWN;
	struct pack_header header;
	bool good = pack_read(receipt->source, &header, NULL);
	if (stat(receipt->source, &after) != 0 || !stamp_equal(&before, &after))
		return UNKNOWN;
	if (!good)
		return storage_for_path(receipt->source) == &storage_direct &&
				       (uint64_t)before.st_size !=
					       receipt->header.file_byte_count ?
			       CHANGED :
			       UNKNOWN;
	return header.header_digest == receipt->header.header_digest &&
			       header.file_byte_count ==
				       receipt->header.file_byte_count ?
		       CURRENT :
		       CHANGED;
}
static void row(struct options *options, const char *kind, const char *mount,
		const char *path, const char *source, const char *digest,
		const char *parts, const char *state, uint64_t used,
		uint64_t freed, uint64_t available)
{
	if (strcmp(kind, "source") == 0 && options->source[0] != '\0' &&
	    !options->missing) {
		if (options->source_shown)
			return;
		options->source_shown = true;
	}
	if (options->json != 0) {
		(void)printf("%s{\"kind\":", options->rows != 0 ? "," : "");
		prepare_json_text(stdout, kind);
		(void)fputs(",\"drive\":", stdout);
		prepare_json_text(stdout, mount);
		(void)fputs(",\"path\":", stdout);
		prepare_json_text(stdout, path);
		(void)fputs(",\"source\":", stdout);
		prepare_json_text(stdout, source);
		(void)printf(",\"digest\":\"%s\",\"parts\":\"%s\",\"state\":",
			     digest, parts);
		prepare_json_text(stdout, state);
		(void)printf(",\"disk_bytes\":%" PRIu64
			     ",\"freeable_bytes\":%" PRIu64
			     ",\"available_bytes\":%" PRIu64 "}",
			     used, freed, available);
	} else {
		(void)printf(
			"%-8s %-16s %-8s %-15s %10.1f %10.1f %10.1f %-20s %s%s%s\n",
			kind, digest, parts, state, (double)used / GB,
			(double)freed / GB, (double)available / GB, mount, path,
			*source != '\0' && strcmp(source, path) != 0 ?
				"  from " :
				"",
			strcmp(source, path) != 0 ? source : "");
	}
	options->rows++;
}
static void source_row(struct options *options)
{
	if (options->action != LIST || options->source[0] == '\0' ||
	    options->missing)
		return;
	struct stat file;
	uint64_t bytes = 0;
	uint32_t parts = STORAGE_ALL;
	if (options->roles == NULL) {
		if (stat(options->source, &file) == 0)
			bytes = (uint64_t)file.st_blocks * BLOCK_BYTES;
	} else {
		int folder = checked_open(AT_FDCWD, options->source,
					  O_DIRECTORY | O_RDONLY);
		if (folder < 0)
			return;
		parts = 0;
		if (fstatat(folder, MANIFEST, &file, AT_SYMLINK_NOFOLLOW) == 0)
			bytes = (uint64_t)file.st_blocks * BLOCK_BYTES;
		for (uint32_t index = 0; index < options->folder.shard_count;
		     index++) {
			const struct fitq2_shard *shard =
				&options->folder.shards[index];
			if (shard->is_present &&
			    fstatat(folder, shard->file_name, &file,
				    AT_SYMLINK_NOFOLLOW) == 0) {
				parts |= options->roles[index];
				bytes += (uint64_t)file.st_blocks * BLOCK_BYTES;
			}
		}
		(void)close(folder);
	}
	row(options, "source", "", options->source, options->source,
	    options->digest, replica_parts_name(parts), "ready", bytes, 0, 0);
}
static void report(struct options *options, const struct entry *entry,
		   const char *mount, const char *digest,
		   const struct storage_parts *layout)
{
	const struct receipt *receipt = &entry->receipt;
	const bool adopted = entry->file.st_nlink > 1;
	const uint64_t used = (uint64_t)entry->file.st_blocks * BLOCK_BYTES;
	uint64_t freed = adopted ? 0 : used;
	if (!entry->partial && !adopted && receipt->parts == STORAGE_ALL &&
	    options->parts != STORAGE_ALL)
		freed = wanted_bytes(layout, receipt->header.file_byte_count,
				     options->parts) -
			layout->index_end;
	row(options, "copy", mount, entry->path, receipt->source, digest,
	    replica_parts_name(receipt->parts),
	    entry->busy	   ? "in use" :
	    entry->partial ? "partial" :
	    entry->stale   ? "stale" :
	    adopted	   ? "adopted" :
			     "ready",
	    used, freed, 0);
	struct stat file;
	bool present = stat(receipt->source, &file) == 0;
	row(options, "source", "", receipt->source, receipt->source, digest,
	    "all",
	    entry->unknown ? "unavailable" :
	    entry->stale   ? "changed or gone" :
			     "ready",
	    present ? (uint64_t)file.st_blocks * BLOCK_BYTES : 0, 0, 0);
}
static bool no_source(const struct entry *entry)
{
	struct stat source;
	if (strcmp(entry->path, entry->receipt.source) == 0)
		return false;
	if (stat(entry->receipt.source, &source) == 0)
		return !same(&entry->file, &source);
	return errno == ENOENT || errno == ENOTDIR;
}
static bool copy_lock(int folder, const char *name, int *lock)
{
	*lock = checked_open(folder, name, O_RDONLY);
	if (*lock < 0)
		return errno == ENOENT;
	struct stat file;
	return fstat(*lock, &file) == 0 && owned(&file) && file.st_nlink == 1 &&
	       flock(*lock, LOCK_EX | LOCK_NB) == 0;
}
static bool verify_entry(const struct entry *entry,
			 const struct pack_header *header, uint32_t parts)
{
	char path[NAME_BYTES];
	uint32_t differing = UINT32_MAX;
	struct stat before, after;
	return file_path(entry->descriptor, path) &&
	       fstat(entry->descriptor, &before) == 0 &&
	       replica_verified(path, header, &differing, parts) &&
	       fstat(entry->descriptor, &after) == 0 &&
	       stamp_equal(&before, &after);
}
static bool transfer_file(struct options *options, struct entry *entry,
			  int source, const struct prepare_range *ranges,
			  uint32_t chunks, uint64_t size)
{
	struct prepare_manifest *manifest = calloc(1, sizeof(*manifest));
	if (manifest == NULL)
		return false;
	manifest->bytes = size;
	manifest->chunk_bytes = PREPARE_CHUNK_BYTES;
	manifest->chunks = chunks;
	struct prepare_target target = { 0 };
	const struct prepare_copy_options job = {
		.targets = &target,
		.manifest = manifest,
		.workers = options->workers < chunks ? options->workers :
						       chunks,
		.floor_percent = options->floor,
		.count = 1,
		.deadline_ns = options->deadline,
		.pair_source_hashes = PREPARE_PAIR_SOURCE_HASHES_DEFAULT
	};
	const result_status status =
		prepare_ranges(&job, source, entry->directory,
			       entry->descriptor, ranges, options->rate);
	free(manifest);
	if (status == STATUS_TIMED_OUT)
		options->result = EXIT_RESUME;
	(void)printf("replicas: %s written=%" PRIu64 " verified=%" PRIu64
		     " %s\n",
		     entry->path, target.written, target.verified,
		     status_text(status));
	return status == STATUS_OK;
}
static bool copy_pack(struct options *options, struct entry *entry,
		      const char *parent, const char *key, bool fresh,
		      uint32_t held, uint32_t requested)
{
	const int directory = entry->directory;
	const uint64_t size = options->header.file_byte_count;
	int source =
		checked_open(AT_FDCWD, options->source, O_RDONLY | O_DIRECT);
	if (source < 0)
		return false;
	struct stat before, after;
	const uint32_t result = held | requested;
	const uint32_t missing = result & ~held;
	struct storage_parts layout = options->layout;
	layout.held = result;
	struct prepare_range *ranges =
		calloc(PREPARE_CHUNKS_MOST, sizeof(*ranges));
	uint32_t chunks = 0;
	bool good = ranges != NULL && fstat(source, &before) == 0 &&
		    (uint64_t)before.st_size == size &&
		    spans(&layout, size, missing, held == 0, ranges, &chunks) &&
		    chunks != 0;
	if (fresh && good) {
		entry->descriptor = openat(
			directory, ".",
			O_TMPFILE | O_RDWR | O_CLOEXEC | O_DIRECT, FILE_MODE);
		good = entry->descriptor >= 0 &&
		       ftruncate(entry->descriptor, (off_t)size) == 0 &&
		       fstat(entry->descriptor, &entry->file) == 0;
	}
	const int file = entry->descriptor;
	char text[RECEIPT_CAPACITY];
	good = good && owned(&entry->file) &&
	       entry->file.st_nlink == (fresh ? 0u : 1u) &&
	       !same(&before, &entry->file) && (fresh || lease(file)) &&
	       replica_part_text(text, options->source, &options->header,
				 result, entry->file.st_ino) &&
	       fsetxattr(file, COPY_PENDING, text, strlen(text), 0) == 0 &&
	       !FAULT_POINT(replica_prepare_sync) && fsync(file) == 0;
	if (good && fresh) {
		if (FAULT_POINT(replica_kill_unnamed))
			(void)raise(SIGKILL);
		good = link_file(file, directory, entry->name) &&
		       fstat(file, &entry->file) == 0;
	}
	if (good && fresh)
		good = lease(file);
	if (good && FAULT_POINT(replica_pause_linked))
		(void)raise(SIGSTOP);
	if (FAULT_POINT(replica_kill_linked))
		(void)raise(SIGKILL);
	for (uint32_t chunk = 0; good && chunk < chunks; chunk++)
		good = valid_lease(entry) && !FAULT_POINT(replica_no_space) &&
		       fallocate(file, 0, (off_t)ranges[chunk].offset,
				 (off_t)ranges[chunk].bytes) == 0;
	if (good && FAULT_POINT(replica_kill_allocated))
		(void)raise(SIGKILL);
	if (good)
		good = transfer_file(options, entry, source, ranges, chunks,
				     size);
	free(ranges);
	good = good && fstat(source, &after) == 0 &&
	       stamp_equal(&before, &after) &&
	       stat(options->source, &after) == 0 &&
	       stamp_equal(&before, &after) && valid_lease(entry) &&
	       !FAULT_POINT(replica_layout_sync) && set_parts(file, &layout) &&
	       fcntl(file, F_SETLEASE, F_UNLCK) == 0;
	(void)close(source);
	if (!good)
		return false;
	if (FAULT_POINT(replica_kill_layout))
		(void)raise(SIGKILL);
	struct stat verified;
	if (fstat(file, &verified) != 0 ||
	    !verify_entry(entry, &options->header, result) || !lease(file) ||
	    fstat(file, &after) != 0 || !stamp_equal(&verified, &after)) {
		(void)discard_attribute(file, PREPARE_PROGRESS);
		return false;
	}
	char current[SHA256_HEX_BYTES];
	struct local_device_description device;
	if (FAULT_POINT(replica_kill_verified))
		(void)raise(SIGKILL);
	good = stat(options->source, &after) == 0 &&
	       stamp_equal(&before, &after) &&
	       storage_device_key_for(parent, options->external != 0, current,
				      &device) == STATUS_OK &&
	       strcmp(current, key) == 0 &&
	       local_device_space_refusal(device.total_bytes,
					  device.available_bytes, 0,
					  options->floor, 0,
					  device.readonly) == NULL &&
	       directory_same(directory, parent) &&
	       matches(directory, entry->name, &entry->file);
	if (good && entry->partial) {
		good = renameat2(directory, entry->name, directory, entry->base,
				 RENAME_NOREPLACE) == 0 &&
		       !FAULT_POINT(replica_publish_sync) &&
		       fsync(directory) == 0;
		if (FAULT_POINT(replica_kill_renamed))
			(void)raise(SIGKILL);
	}
	return good && fcntl(file, F_GETLEASE) == F_WRLCK &&
	       publish(entry, text) &&
	       discard_attribute(file, PREPARE_PROGRESS) &&
	       discard_attribute(file, COPY_PENDING) && fsync(file) == 0;
}
static bool entry_open(struct entry *entry, bool writeable)
{
	entry->descriptor =
		checked_open(entry->directory, entry->name,
			     (writeable ? O_RDWR : O_RDONLY) | O_DIRECT);
	const int file = entry->descriptor;
	if (file < 0 || fstat(file, &entry->file) != 0 ||
	    !owned(&entry->file) ||
	    !matches(entry->directory, entry->name, &entry->file))
		return false;
	struct receipt *receipt = &entry->receipt;
	if (entry->partial || absent(entry->directory, entry->side)) {
		if (!checkpoint(file, &entry->file, receipt))
			return false;
	} else if (!read_receipt(entry->directory, entry->side, receipt))
		return false;
	char base[NAME_BYTES];
	(void)snprintf(base, sizeof(base), REPLICA_NAME_FORMAT,
		       receipt->header.header_digest);
	return strcmp(base, entry->base) == 0 &&
	       (uint64_t)entry->file.st_size ==
		       receipt->header.file_byte_count &&
	       (receipt->inode == 0 || receipt->inode == entry->file.st_ino) &&
	       no_source(entry);
}
static bool inspect(struct options *options, struct entry *entry,
		    const char *parent, const char *mount)
{
	struct receipt *receipt = &entry->receipt;
	char path[NAME_BYTES], digest[SHA256_HEX_BYTES];
	(void)snprintf(digest, sizeof(digest), "%016" PRIx64,
		       receipt->header.header_digest);
	if ((options->digest[0] != '\0' &&
	     strcmp(options->digest, digest) != 0) ||
	    (options->source[0] != '\0' &&
	     strcmp(options->source, receipt->source) != 0))
		return true;
	const enum source_state source = source_state_of(receipt);
	if (source == UNKNOWN && options->stale != 0)
		return false;
	entry->stale = source == CHANGED;
	entry->unknown = source == UNKNOWN;
	uint32_t removing = 0;
	entry->punching = fgetxattr(entry->descriptor, PUNCH_PENDING, &removing,
				    sizeof(removing)) ==
			  (ssize_t)sizeof(removing);
	if ((options->stale != 0 && !entry->stale) ||
	    ((options->parts & receipt->parts) == 0 &&
	     (!entry->punching || removing != options->parts)))
		return true;
	/* Completing a part can stop after its layout was made whole and before
     * replacing the part receipt. The old receipt still pins this inode. */
	struct receipt pending = { 0 };
	const bool completing =
		receipt->parts != STORAGE_ALL && receipt->file.st_ino != 0 &&
		receipt->inode == entry->file.st_ino &&
		checkpoint(entry->descriptor, &entry->file, &pending) &&
		pending.parts == STORAGE_ALL &&
		pending.header.header_digest == receipt->header.header_digest &&
		pending.header.file_byte_count ==
			receipt->header.file_byte_count &&
		strcmp(receipt->source, pending.source) == 0;
	const bool incomplete = entry->partial || receipt->file.st_ino == 0 ||
				completing;
	if (incomplete && options->action == DELETE &&
	    options->parts != STORAGE_ALL)
		return true;
	struct pack_header header = { 0 };
	struct storage_parts layout = { 0 }, stored = { 0 };
	bool valid =
		(incomplete && !completing) ||
		(file_path(entry->descriptor, path) &&
		 pack_read(path, &header, &layout) &&
		 header.header_digest == receipt->header.header_digest &&
		 header.file_byte_count == receipt->header.file_byte_count);
	if (!incomplete && valid && !entry->punching) {
		layout.held = receipt->parts == STORAGE_ALL ? 0 :
							      receipt->parts;
		valid = storage_parts_read(entry->descriptor, &stored) &&
			(stored.held == 0 ?
				 layout.held == 0 :
				 memcmp(&stored, &layout, sizeof(layout)) == 0);
	}
	if (options->action == VERIFY) {
		bool verified = !incomplete && valid &&
				verify_entry(entry, &header,
					     receipt->parts & options->parts);
		(void)printf("%s %s %s\n", verified ? "verified" : "failed",
			     replica_parts_name(receipt->parts), entry->path);
		return verified;
	}
	entry->busy = entry->busy || !lease(entry->descriptor);
	if (options->action == LIST) {
		entry->partial = incomplete || !valid || entry->punching;
		report(options, entry, mount, digest, &layout);
		return true;
	}
	if (valid && !incomplete && layout.count == 0 &&
	    options->parts == STORAGE_ENGRAMS)
		return true;
	bool trim = layout.count != 0 && options->parts != STORAGE_ALL &&
		    (receipt->parts == STORAGE_ALL || entry->punching);
	const char *reason = entry->busy ? "in use" :
			     !valid	 ? "unverified receipt" :
			     trim && entry->file.st_nlink > 1 ?
				      "adopted, cannot punch" :
			     entry->punching && options->parts != STORAGE_ALL &&
					     removing != options->parts ?
				      "unfinished removal" :
				      NULL;
	const uint64_t freed =
		entry->file.st_nlink > 1 ? 0 :
		trim ? wanted_bytes(&layout, header.file_byte_count,
				    options->parts) -
				layout.index_end :
		       (uint64_t)entry->file.st_blocks * BLOCK_BYTES;
	(void)printf("%-7s %-8s %7.1f GB freed  %s%s%s\n",
		     reason != NULL ? "refused" :
		     trim	    ? "punch" :
				      "delete",
		     replica_parts_name(options->parts), (double)freed / GB,
		     entry->path, entry->file.st_nlink > 1 ? " adopted " : " ",
		     reason != NULL ? reason : "");
	if (reason != NULL)
		return false;
	if (options->yes != 0) {
		if (!directory_same(entry->directory, parent) ||
		    !no_source(entry) ||
		    (options->stale != 0 &&
		     source_state_of(receipt) != CHANGED))
			return false;
		if (!(trim ? punch(entry, parent, &layout, options->parts) :
			     remove_entry(entry, parent)))
			return false;
	}
	options->found++;
	options->bytes += freed;
	return true;
}
static bool lock_entry(struct entry *entry, int *current, int *earlier)
{
	char name[NAME_BYTES];
	if (!name_join(name, entry->base, ".copy-lock") ||
	    !copy_lock(entry->directory, name, current))
		return false;
	int length = snprintf(name, sizeof(name), ".%s.copy.lock", entry->base);
	return length > 0 && (size_t)length < sizeof(name) &&
	       copy_lock(entry->directory, name, earlier);
}
static void release_entry(struct entry *entry, int current, int earlier)
{
	if (entry->descriptor >= 0)
		(void)close(entry->descriptor);
	if (current >= 0)
		(void)close(current);
	if (earlier >= 0)
		(void)close(earlier);
}
/* Each folder and each member carry their own receipt. A directory is visible to startup only when
 * every selected shard has been read back and checked against the signed manifest. */
struct folder_receipt {
	uint64_t inode;
	uint32_t parts, ready, members, removing;
	unsigned char manifest[SHA256_DIGEST_BYTES];
	char digest[SHA256_HEX_BYTES], source[PATH_MAX];
};
struct member_receipt {
	uint64_t inode, bytes;
	struct timespec modified;
	uint32_t parts, ready;
	unsigned char sha[SHA256_DIGEST_BYTES];
	char digest[SHA256_HEX_BYTES], name[NAME_MAX + 1u];
};
struct member {
	struct member_receipt receipt;
	struct stat file;
	int descriptor;
};
static bool folder_mark(int folder, const struct folder_receipt *receipt)
{
	size_t bytes = offsetof(struct folder_receipt, source) +
		       strlen(receipt->source) + 1u;
	return folder >= 0 &&
	       fsetxattr(folder, FOLDER_ATTRIBUTE, receipt, bytes, 0) == 0 &&
	       fsync(folder) == 0;
}
static bool folder_read(int folder, const char *digest,
			struct folder_receipt *receipt)
{
	struct stat file;
	ssize_t bytes =
		fgetxattr(folder, FOLDER_ATTRIBUTE, receipt, sizeof(*receipt));
	return bytes > (ssize_t)offsetof(struct folder_receipt, source) &&
	       receipt->source[0] == '/' &&
	       strnlen(receipt->source, PATH_MAX) < PATH_MAX &&
	       (size_t)bytes == offsetof(struct folder_receipt, source) +
					strlen(receipt->source) + 1u &&
	       receipt->parts > 0 && receipt->parts <= STORAGE_ALL &&
	       receipt->ready <= 1 && receipt->members <= SHARDS_MOST + 1u &&
	       receipt->removing <= STORAGE_ALL &&
	       memcmp(receipt->digest, digest, SHA256_HEX_BYTES) == 0 &&
	       directory_owned(folder) && fstat(folder, &file) == 0 &&
	       file.st_ino == receipt->inode;
}
static bool member_read(struct member *member, int folder, const char *name,
			const char *digest, bool writable)
{
	struct member_receipt *receipt = &member->receipt;
	int file = checked_open(folder, name, writable ? O_RDWR : O_RDONLY);
	member->descriptor = file;
	return file >= 0 && fstat(file, &member->file) == 0 &&
	       owned(&member->file) &&
	       fgetxattr(file, MEMBER_ATTRIBUTE, receipt, sizeof(*receipt)) ==
		       (ssize_t)sizeof(*receipt) &&
	       receipt->inode == member->file.st_ino &&
	       receipt->bytes == (uint64_t)member->file.st_size &&
	       receipt->parts <= STORAGE_ALL && receipt->ready <= 1 &&
	       memcmp(receipt->digest, digest, SHA256_HEX_BYTES) == 0 &&
	       strncmp(receipt->name, name, sizeof(receipt->name)) == 0 &&
	       (receipt->parts == 0) == (strcmp(name, MANIFEST) == 0) &&
	       matches(folder, name, &member->file);
}
static bool member_unchanged(const struct member *member)
{
	return member->file.st_mtim.tv_sec == member->receipt.modified.tv_sec &&
	       member->file.st_mtim.tv_nsec == member->receipt.modified.tv_nsec;
}
/* Do not add a folder that lost a shard or acquired a foreign file. The normal FITQ
 * check still compares the admitted shards to the source manifest before loading. */
static bool folder_complete(int folder, const struct folder_receipt *receipt)
{
	int view = checked_open(folder, ".", O_RDONLY | O_DIRECTORY);
	if (view < 0)
		return false;
	DIR *entries = fdopendir(view);
	if (entries == NULL) {
		(void)close(view);
		return false;
	}
	uint32_t count = 0;
	bool good = true, manifest = false;
	while (good) {
		errno = 0;
		struct dirent *item = readdir(entries);
		if (item == NULL) {
			good = errno == 0;
			break;
		}
		if (strcmp(item->d_name, ".") == 0 ||
		    strcmp(item->d_name, "..") == 0)
			continue;
		struct member member = { .descriptor = -1 };
		good = ++count <= receipt->members &&
		       member_read(&member, folder, item->d_name,
				   receipt->digest, false) &&
		       member.receipt.ready != 0 && member_unchanged(&member);
		if (member.receipt.parts == 0)
			manifest = good &&
				   memcmp(receipt->manifest, member.receipt.sha,
					  sizeof(receipt->manifest)) == 0;
		else
			good = good &&
			       (member.receipt.parts & receipt->parts) != 0;
		if (member.descriptor >= 0)
			(void)close(member.descriptor);
	}
	(void)closedir(entries);
	return good && manifest && count == receipt->members;
}
static bool member_check(const struct member *member)
{
	unsigned char digest[SHA256_DIGEST_BYTES];
	struct stat before, after;
	int file = member->descriptor;
	return fstat(file, &before) == 0 &&
	       fitq2_file_digest(file, member->receipt.bytes, digest) ==
		       STATUS_OK &&
	       memcmp(member->receipt.sha, digest, sizeof(digest)) == 0 &&
	       fstat(file, &after) == 0 && stamp_equal(&before, &after);
}
static bool member_copy(struct options *options, int folder, int original,
			const struct fitq2_shard *shard, uint32_t parts)
{
	const char *name = shard->file_name;
	int direct = shard->byte_count % PACK_BLOCK_BYTES == 0 ? O_DIRECT : 0;
	int source = checked_open(original, name, O_RDONLY | direct);
	if (source < 0)
		return false;
	struct member member = { .descriptor = -1 };
	struct member_receipt *receipt = &member.receipt;
	bool fresh = absent(folder, name);
	struct stat before, after;
	bool good = fstat(source, &before) == 0 && S_ISREG(before.st_mode) &&
		    (uint64_t)before.st_size == shard->byte_count &&
		    shard->byte_count != 0 && shard->byte_count <= INT64_MAX &&
		    strlen(name) <= NAME_MAX;
	if (good && fresh) {
		member.descriptor = openat(
			folder, ".", O_TMPFILE | O_RDWR | O_CLOEXEC | direct,
			FILE_MODE);
		int file = member.descriptor;
		good = file >= 0 &&
		       ftruncate(file, (off_t)shard->byte_count) == 0 &&
		       fstat(file, &member.file) == 0;
		receipt->inode = member.file.st_ino;
		receipt->bytes = shard->byte_count;
		receipt->parts = parts;
		memcpy(receipt->sha, shard->sha256, sizeof(receipt->sha));
		memcpy(receipt->digest, options->digest,
		       sizeof(receipt->digest));
		memcpy(receipt->name, name, strlen(name) + 1u);
		good = good &&
		       fsetxattr(file, MEMBER_ATTRIBUTE, receipt,
				 sizeof(*receipt), XATTR_CREATE) == 0 &&
		       fsync(file) == 0 && link_file(file, folder, name) &&
		       fstat(file, &member.file) == 0;
	} else if (good) {
		good = member_read(&member, folder, name, options->digest,
				   true) &&
		       member.file.st_nlink == 1 &&
		       !same(&before, &member.file) &&
		       receipt->parts == parts &&
		       receipt->bytes == shard->byte_count &&
		       memcmp(receipt->sha, shard->sha256,
			      sizeof(receipt->sha)) == 0;
	}
	int file = member.descriptor;
	if (good && receipt->ready != 0)
		good = member_unchanged(&member);
	if (good && receipt->ready == 0) {
		struct prepare_range *ranges =
			calloc(PREPARE_CHUNKS_MOST, sizeof(*ranges));
		uint32_t chunks = 0;
		struct entry entry = { .directory = folder,
				       .descriptor = file };
		(void)snprintf(entry.path, sizeof(entry.path), "%s", name);
		good = ranges != NULL &&
		       span_add(ranges, &chunks, 0, shard->byte_count) &&
		       matches(folder, name, &member.file) &&
		       fallocate(file, 0, 0, (off_t)shard->byte_count) == 0 &&
		       transfer_file(options, &entry, source, ranges, chunks,
				     shard->byte_count);
		free(ranges);
		if (good && !member_check(&member)) {
			(void)discard_attribute(file, PREPARE_PROGRESS);
			good = false;
		}
		receipt->ready = 1;
		good = good && fstat(file, &member.file) == 0;
		receipt->modified = member.file.st_mtim;
		good = good && fstat(source, &after) == 0 &&
		       stamp_equal(&before, &after) &&
		       matches(folder, name, &member.file) &&
		       fsetxattr(file, MEMBER_ATTRIBUTE, receipt,
				 sizeof(*receipt), XATTR_REPLACE) == 0 &&
		       discard_attribute(file, PREPARE_PROGRESS) &&
		       fsync(file) == 0;
	}
	if (file >= 0)
		(void)close(file);
	(void)close(source);
	if (!good)
		(void)fprintf(
			stderr,
			"replicas: FITQ 2.0 member failed or stopped: %s\n",
			name);
	return good;
}
static void creation_line(struct options *options, const char *parent,
			  const char *name, uint32_t parts, uint64_t needed,
			  uint64_t available)
{
	(void)printf("%-7s %-8s %7.1f GB (%" PRIu64
		     " bytes) %7.1f GB free after  %s/%s\n",
		     options->plan != 0 ? "plan" : "create",
		     replica_parts_name(parts), (double)needed / GB, needed,
		     (double)(available - needed) / GB, parent, name);
}
static bool folder_create(struct options *options, const struct drive *drive,
			  const char *parent, int directory)
{
	char name[NAME_BYTES];
	if (!name_join(name, options->digest, FOLDER_SUFFIX) ||
	    flock(directory, LOCK_EX | LOCK_NB) != 0)
		return false;
	const bool proposed = options->plan != 0 &&
			      !directory_same(directory, parent);
	const bool fresh = proposed || absent(directory, name);
	int folder =
		fresh ? -1 :
			checked_open(directory, name, O_RDONLY | O_DIRECTORY);
	struct folder_receipt receipt = { 0 };
	bool good = fresh || (folder >= 0 &&
			      folder_read(folder, options->digest, &receipt) &&
			      strcmp(receipt.source, options->source) == 0 &&
			      memcmp(receipt.manifest, options->manifest_digest,
				     sizeof(receipt.manifest)) == 0);
	uint32_t present = 0;
	for (uint32_t shard = 0; shard < options->folder.shard_count; shard++)
		if (options->folder.shards[shard].is_present)
			present |= options->roles[shard];
	uint32_t parts = receipt.parts | (options->parts & present);
	if (good && receipt.removing != 0)
		good = false;
	if (good && receipt.ready != 0)
		good = folder_complete(folder, &receipt);
	if (good && receipt.ready != 0 && parts == receipt.parts) {
		(void)printf("skip %s/%s holds %s\n", parent, name,
			     replica_parts_name(parts));
		(void)close(folder);
		return true;
	}
	uint64_t needed =
		fresh || absent(folder, MANIFEST) ? options->manifest_bytes : 0;
	for (uint32_t index = 0; good && index < options->folder.shard_count;
	     index++) {
		const struct fitq2_shard *shard =
			&options->folder.shards[index];
		if (!shard->is_present || (parts & options->roles[index]) == 0)
			continue;
		uint64_t allocated = 0;
		if (folder >= 0 && !absent(folder, shard->file_name)) {
			struct member existing = { .descriptor = -1 };
			good = member_read(&existing, folder, shard->file_name,
					   options->digest, false);
			if (good)
				allocated = (uint64_t)existing.file.st_blocks *
					    BLOCK_BYTES;
			if (existing.descriptor >= 0)
				(void)close(existing.descriptor);
		}
		const uint64_t extra = shard->byte_count > allocated ?
					       shard->byte_count - allocated :
					       0;
		if (extra > UINT64_MAX - needed)
			good = false;
		else
			needed += extra;
	}
	char key[SHA256_HEX_BYTES];
	struct local_device_description device;
	good = good && parts != 0 &&
	       storage_device_key_for(drive->path, options->external != 0, key,
				      &device) == STATUS_OK;
	if (good && options->plan != 0)
		device.available_bytes = drive->device.available_bytes;
	const char *reason =
		good ? local_device_space_refusal(device.total_bytes,
						  device.available_bytes,
						  needed, options->floor, 0,
						  device.readonly) :
		       "foreign or unavailable folder";
	if (reason != NULL) {
		(void)fprintf(stderr,
			      "replicas: %s/%s excluded: %s bytes=%" PRIu64
			      " available=%" PRIu64 "\n",
			      parent, name, reason, needed,
			      good ? device.available_bytes : 0);
		if (folder >= 0)
			(void)close(folder);
		return good && options->drives == NULL;
	}
	creation_line(options, parent, name, parts, needed,
		      device.available_bytes);
	if (options->plan == 0) {
		int original = checked_open(AT_FDCWD, options->source,
					    O_DIRECTORY | O_RDONLY);
		if (fresh && original >= 0 &&
		    directory_same(directory, parent) &&
		    child_make(directory, name))
			folder = checked_open(directory, name,
					      O_DIRECTORY | O_RDONLY);
		struct stat file;
		good = original >= 0 && folder >= 0 &&
		       fstat(folder, &file) == 0 && directory_owned(folder);
		if (good) {
			receipt.inode = file.st_ino;
			receipt.ready = 0;
			receipt.parts = parts;
			receipt.members = 1;
			receipt.removing = 0;
			memcpy(receipt.source, options->source,
			       strlen(options->source) + 1u);
			memcpy(receipt.digest, options->digest,
			       sizeof(receipt.digest));
			memcpy(receipt.manifest, options->manifest_digest,
			       sizeof(receipt.manifest));
			struct fitq2_shard manifest = {
				.file_name = MANIFEST,
				.byte_count = options->manifest_bytes
			};
			memcpy(manifest.sha256, receipt.manifest,
			       sizeof(manifest.sha256));
			good = folder_mark(folder, &receipt) &&
			       member_copy(options, folder, original, &manifest,
					   0);
		}
		for (uint32_t shard = 0;
		     good && shard < options->folder.shard_count; shard++) {
			const struct fitq2_shard *item =
				&options->folder.shards[shard];
			if (item->is_present &&
			    (options->roles[shard] & parts) != 0) {
				if (now_ns() >= options->deadline) {
					options->result = EXIT_RESUME;
					good = false;
					break;
				}
				receipt.members++;
				good = member_copy(options, folder, original,
						   item, options->roles[shard]);
			}
		}
		if (original >= 0)
			(void)close(original);
		receipt.ready = 1;
		char current[SHA256_HEX_BYTES];
		good = good &&
		       storage_device_key_for(parent, options->external != 0,
					      current, &device) == STATUS_OK &&
		       strcmp(current, key) == 0 &&
		       local_device_space_refusal(device.total_bytes,
						  device.available_bytes, 0,
						  options->floor, 0,
						  device.readonly) == NULL &&
		       directory_same(directory, parent) &&
		       folder_complete(folder, &receipt) &&
		       folder_mark(folder, &receipt);
	}
	if (folder >= 0)
		(void)close(folder);
	if (good) {
		options->made++;
		options->bytes += needed;
	}
	return good;
}
static enum source_state
folder_source_state(int folder, const struct folder_receipt *receipt)
{
	struct stat current, source;
	if (stat(receipt->source, &source) != 0)
		return errno == ENOENT || errno == ENOTDIR ? CHANGED : UNKNOWN;
	if (fstat(folder, &current) != 0 || same(&current, &source) ||
	    !S_ISDIR(source.st_mode))
		return UNKNOWN;
	unsigned char hash[SHA256_DIGEST_BYTES];
	uint64_t size = 0;
	if (!manifest_hash(receipt->source, hash, &size))
		return UNKNOWN;
	return memcmp(hash, receipt->manifest, sizeof(hash)) != 0 ? CHANGED :
								    CURRENT;
}
static bool folder_inspect(struct options *options, int directory,
			   const char *parent, const char *mount,
			   const char *name, bool busy)
{
	char digest[SHA256_HEX_BYTES], path[PATH_MAX];
	memcpy(digest, name, SHA256_HEX_BYTES - 1u);
	digest[SHA256_HEX_BYTES - 1u] = '\0';
	if (options->digest[0] != '\0' && strcmp(options->digest, digest) != 0)
		return true;
	struct folder_receipt receipt = { 0 };
	int folder = checked_open(directory, name, O_RDONLY | O_DIRECTORY);
	if (folder < 0)
		return false;
	const int length = snprintf(path, sizeof(path), "%s/%s", parent, name);
	if (length <= 0 || length >= PATH_MAX ||
	    !folder_read(folder, digest, &receipt) ||
	    strcmp(receipt.source, path) == 0) {
		(void)close(folder);
		return false;
	}
	const enum source_state source = folder_source_state(folder, &receipt);
	if (source == UNKNOWN && options->action == DELETE) {
		(void)close(folder);
		return false;
	}
	bool stale = source == CHANGED;
	if ((options->source[0] != '\0' &&
	     strcmp(receipt.source, options->source) != 0) ||
	    (options->stale != 0 && !stale) ||
	    (receipt.parts & options->parts) == 0) {
		(void)close(folder);
		return true;
	}
	const uint32_t keep = receipt.parts & ~options->parts;
	const bool deleting = options->action == DELETE;
	struct member *members = calloc(SHARDS_MOST + 1u, sizeof(*members));
	DIR *entries = fdopendir(folder);
	bool good = entries != NULL && members != NULL, adopted = false,
	     manifest = false;
	uint32_t count = 0;
	uint64_t used = 0, freed = 0;
	while (good) {
		errno = 0;
		struct dirent *child = readdir(entries);
		if (child == NULL) {
			good = errno == 0;
			break;
		}
		if (strcmp(child->d_name, ".") == 0 ||
		    strcmp(child->d_name, "..") == 0)
			continue;
		if (count > SHARDS_MOST) {
			good = false;
			break;
		}
		struct member *member = &members[count++];
		good = member_read(member, folder, child->d_name, digest,
				   options->action != VERIFY);
		if (!good)
			break;
		const struct member_receipt *record = &member->receipt;
		manifest = manifest || record->parts == 0;
		if (receipt.ready != 0 &&
		    (record->ready == 0 || (options->action != DELETE &&
					    !member_unchanged(member)))) {
			good = false;
			break;
		}
		if (options->action == VERIFY) {
			good = record->ready != 0 && member_check(member);
			continue;
		}
		const uint64_t blocks =
			(uint64_t)member->file.st_blocks * BLOCK_BYTES;
		used += blocks;
		if (member->file.st_nlink != 1)
			adopted = true;
		else if (keep == 0 ||
			 (record->parts != 0 && (record->parts & keep) == 0))
			freed += blocks;
		if (!lease(member->descriptor))
			busy = true;
	}
	if (receipt.ready != 0 && (!manifest || count != receipt.members))
		good = false;
	if (options->action == LIST)
		row(options, "copy", mount, path, receipt.source, digest,
		    replica_parts_name(receipt.parts),
		    busy				     ? "in use" :
		    receipt.ready == 0 || !good || !manifest ? "partial" :
		    stale				     ? "stale" :
		    adopted				     ? "adopted" :
							       "ready",
		    used, freed, 0);
	if (options->action == LIST)
		row(options, "source", "", receipt.source, receipt.source,
		    digest, replica_parts_name(receipt.parts),
		    source == UNKNOWN ? "unavailable" :
		    stale	      ? "changed or gone" :
					"ready",
		    0, 0, 0);
	if (options->action == VERIFY) {
		good = good && receipt.ready != 0 && manifest;
		(void)printf("%s FITQ 2.0 %s\n", good ? "verified" : "failed",
			     path);
	}
	if (deleting) {
		good = good && !busy &&
		       (receipt.ready != 0 || keep == 0 ||
			receipt.removing == options->parts);
		(void)printf("%-7s %-8s %7.1f GB freed  %s%s\n",
			     busy  ? "in use" :
			     !good ? "refused" :
				     "delete",
			     replica_parts_name(options->parts),
			     (double)freed / GB, path,
			     adopted ? " adopted" : "");
		if (good && options->yes != 0) {
			const uint32_t original = receipt.parts;
			receipt.removing = options->parts;
			receipt.members = 0;
			receipt.ready = 0;
			good = directory_same(folder, path) &&
			       folder_source_state(folder, &receipt) ==
				       source &&
			       folder_mark(folder, &receipt);
			for (uint32_t index = 0; good && index < count;
			     index++) {
				struct member *member = &members[index];
				struct member_receipt *record =
					&member->receipt;
				if (keep != 0 &&
				    (record->parts == 0 ||
				     (record->parts & keep) != 0)) {
					receipt.members++;
					continue;
				}
				good = directory_same(folder, path) &&
				       fcntl(member->descriptor, F_GETLEASE) ==
					       F_WRLCK &&
				       matches(folder, record->name,
					       &member->file) &&
				       unlinkat(folder, record->name, 0) == 0;
			}
			good = good && fsync(folder) == 0;
			if (keep != 0) {
				receipt.parts = original & keep;
				receipt.removing = 0;
				receipt.ready = 1;
				good = good && folder_mark(folder, &receipt);
			} else
				good = good && directory_same(folder, path) &&
				       unlinkat(directory, name,
						AT_REMOVEDIR) == 0 &&
				       fsync(directory) == 0;
		}
		if (good) {
			options->found++;
			options->bytes += freed;
		}
	}
	for (uint32_t index = 0; index < count; index++)
		if (members[index].descriptor >= 0)
			(void)close(members[index].descriptor);
	free(members);
	if (entries != NULL)
		(void)closedir(entries);
	else
		(void)close(folder);
	return good;
}

/* Return only completed folders on distinct drives. Startup still checks their shards using the
 * source manifest and the ordinary path for a manually supplied second folder. */
uint32_t replicas_find_folders(FILE *mounts, const char *source,
			       const char *digest, bool external,
			       char (*paths)[REPLICA_PATH_CAPACITY],
			       uint32_t capacity)
{
	char real[PATH_MAX], point[PATH_MAX], name[NAME_BYTES];
	if (mounts == NULL || source == NULL || digest == NULL ||
	    paths == NULL || capacity > REPLICAS_MOST ||
	    !prepare_hex_key(digest) || realpath(source, real) == NULL ||
	    !name_join(name, digest, FOLDER_SUFFIX))
		return 0;
	struct local_device_description selected[STORAGE_MAXIMUM_COPIES];
	if (local_device_describe(real, &selected[0]) != STATUS_OK ||
	    (selected[0].count == 0 &&
	     strcmp(selected[0].filesystem, "tmpfs") != 0))
		return 0;
	uint32_t count = 0, seen_count = 0;
	dev_t seen[MOUNTS_MOST];
	while (count < capacity &&
	       next_mount_point(mounts, seen, &seen_count, point)) {
		struct local_device_description device;
		struct stat file;
		if (local_device_describe(point, &device) != STATUS_OK ||
		    local_device_media_refusal(&device, external) != NULL ||
		    stat(point, &file) != 0)
			continue;
		bool duplicate = false;
		for (uint32_t drive = 0; drive <= count; drive++)
			duplicate = duplicate ||
				    local_device_overlaps(&device,
							  &selected[drive]);
		if (duplicate)
			continue;
		char directories[REPLICA_LAYOUTS][PATH_MAX];
		const uint32_t layouts =
			replica_directories(point, directories);
		for (uint32_t layout = 0; layout < layouts; layout++) {
			int parent = directory_open(directories[layout],
						    file.st_dev, false, false);
			if (parent < 0)
				continue;
			int folder = checked_open(parent, name,
						  O_RDONLY | O_DIRECTORY);
			(void)close(parent);
			if (folder < 0)
				continue;
			struct folder_receipt receipt = { 0 };
			const int length =
				snprintf(paths[count], REPLICA_PATH_CAPACITY,
					 "%s/%s", directories[layout], name);
			bool found = length > 0 &&
				     length < REPLICA_PATH_CAPACITY &&
				     folder_read(folder, digest, &receipt) &&
				     receipt.ready != 0 &&
				     strcmp(receipt.source, real) == 0 &&
				     folder_source_state(folder, &receipt) ==
					     CURRENT &&
				     folder_complete(folder, &receipt);
			(void)close(folder);
			if (!found)
				continue;
			(void)fprintf(
				stderr,
				"turbo load: FITQ 2.0 replica %s holds %s\n",
				paths[count],
				replica_parts_name(receipt.parts));
			count++;
			selected[count] = device;
			break;
		}
	}
	return count;
}

static bool orphan(struct options *options, struct entry *entry,
		   const char *parent, const char *mount)
{
	struct receipt *receipt = &entry->receipt;
	if (!read_receipt(entry->directory, entry->side, receipt))
		return false;
	char digest[DIGEST_LENGTH + 1u];
	(void)snprintf(digest, sizeof(digest), "%016" PRIx64,
		       receipt->header.header_digest);
	if (strncmp(digest, entry->base, DIGEST_LENGTH) != 0)
		return false;
	if ((options->source[0] != '\0' &&
	     strcmp(options->source, receipt->source) != 0) ||
	    (options->parts & receipt->parts) == 0 ||
	    (options->stale != 0 && source_state_of(receipt) != CHANGED))
		return true;
	int length = snprintf(entry->path, sizeof(entry->path), "%s/%s", parent,
			      entry->side);
	if (length <= 0 || length >= PATH_MAX)
		return false;
	if (options->action == LIST) {
		row(options, "receipt", mount, entry->path, receipt->source,
		    digest, replica_parts_name(receipt->parts), "orphan", 0, 0,
		    0);
		return true;
	}
	(void)printf("%s orphan %s\n", entry->busy ? "in use" : "remove",
		     entry->path);
	if (options->action != DELETE || entry->busy)
		return false;
	options->found++;
	return options->yes == 0 || finish_removal(entry, parent);
}
static bool inventoried(struct options *options, const char *parent, int folder,
			const char *mount)
{
	DIR *entries = fdopendir(folder);
	if (entries == NULL) {
		(void)close(folder);
		return false;
	}
	uint32_t found = options->found;
	bool valid = true;
	bool busy = flock(folder, LOCK_EX | LOCK_NB) != 0;
	for (uint32_t count = 0; count < TABLE_MAX_ENTRIES; count++) {
		errno = 0;
		struct dirent *item = readdir(entries);
		if (item == NULL) {
			valid = valid && errno == 0;
			break;
		}
		const char *name = item->d_name;
		if (strspn(name, "0123456789abcdef") == SHA256_HEX_BYTES - 1u &&
		    strcmp(name + SHA256_HEX_BYTES - 1u, FOLDER_SUFFIX) == 0) {
			if (!folder_inspect(options, folder, parent, mount,
					    name, busy))
				valid = false;
			continue;
		}
		if (strlen(options->digest) > DIGEST_LENGTH)
			continue;
		if (strspn(name, "0123456789abcdef") != DIGEST_LENGTH ||
		    (options->digest[0] != '\0' &&
		     strncmp(options->digest, name, DIGEST_LENGTH) != 0))
			continue;
		const bool partial =
			strcmp(name + DIGEST_LENGTH, ".anemone" PARTIAL) == 0;
		const bool side = strcmp(name + DIGEST_LENGTH,
					 ".anemone" REPLICA_RECEIPT_SUFFIX) ==
				  0;
		if (!side && !partial &&
		    strcmp(name + DIGEST_LENGTH, ".anemone") != 0)
			continue;
		const uint64_t digest = strtoull(name, NULL, HEX);
		struct entry entry = { .descriptor = -1 };
		int current = -1, earlier = -1;
		if (!entry_names(&entry, folder, parent, digest, partial))
			continue;
		if (side &&
		    (!absent(folder, entry.base) || absent(folder, entry.side)))
			continue;
		entry.busy = busy || !lock_entry(&entry, &current, &earlier);
		entry.current = current;
		entry.earlier = earlier;
		bool good =
			side ? orphan(options, &entry, parent, mount) :
			       entry_open(&entry, options->action != VERIFY);
		if (good && !side)
			good = inspect(options, &entry, parent, mount);
		if (!good) {
			(void)fprintf(stderr, "replicas: %s: %s\n",
				      entry.busy ? "in use" :
						   "refused or incomplete",
				      entry.path);
			valid = false;
		}
		release_entry(&entry, current, earlier);
	}
	if (!busy && options->action == DELETE && options->yes != 0 &&
	    found != options->found && directory_same(folder, parent))
		directory_clean(parent, folder);
	(void)closedir(entries);
	return valid;
}
static bool create_at(struct options *options, const struct drive *drive,
		      const char *parent, int folder)
{
	if (options->roles != NULL)
		return folder_create(options, drive, parent, folder);
	const bool plan = options->plan != 0;
	struct entry entry = { .descriptor = -1 };
	int current = -1, earlier = -1;
	if (!entry_names(&entry, folder, parent, options->header.header_digest,
			 false))
		return false;
	const bool proposed = plan && !directory_same(folder, parent);
	bool good = proposed || (flock(folder, LOCK_EX | LOCK_NB) == 0 &&
				 lock_entry(&entry, &current, &earlier));
	const bool final = !proposed && !absent(folder, entry.base);
	if (!final)
		good = good && entry_names(&entry, folder, parent,
					   options->header.header_digest, true);
	bool fresh = proposed || (!final && absent(folder, entry.name));
	if (!proposed && !final && !absent(folder, entry.side))
		good = false;
	if (good && !fresh)
		good = entry_open(&entry, !plan) &&
		       strcmp(entry.receipt.source, options->source) == 0 &&
		       entry.receipt.header.file_byte_count ==
			       options->header.file_byte_count;
	const uint32_t held = final && entry.receipt.file.st_ino != 0 ?
				      entry.receipt.parts :
				      0;
	uint32_t result = held | options->parts;
	if (good && !fresh && held == 0 && result != entry.receipt.parts)
		good = false;
	if (good && held == result) {
		(void)printf("skip %s holds %s\n", entry.path,
			     replica_parts_name(held));
		release_entry(&entry, current, earlier);
		return true;
	}
	if (good && !fresh &&
	    (entry.file.st_nlink != 1 ||
	     fgetxattr(entry.descriptor, PUNCH_PENDING, NULL, 0) >= 0))
		good = false;
	const uint64_t size = options->header.file_byte_count;
	uint64_t used = fresh ? 0 :
				(uint64_t)entry.file.st_blocks * BLOCK_BYTES;
	if (good && !fresh && held != 0) {
		struct storage_parts stored;
		struct storage_parts expected = options->layout;
		expected.held = held;
		struct receipt pending = { 0 };
		const bool resuming =
			checkpoint(entry.descriptor, &entry.file, &pending) &&
			pending.parts == result &&
			pending.header.header_digest ==
				options->header.header_digest &&
			pending.header.file_byte_count == size &&
			strcmp(pending.source, options->source) == 0;
		good = storage_parts_read(entry.descriptor, &stored) &&
		       (memcmp(&expected, &stored, sizeof(expected)) == 0 ||
			resuming);
		/* A clean part contributes only the ranges in its receipt. st_blocks also
         * counts metadata and, during a resume, already reserved new ranges. */
		if (!resuming)
			used = wanted_bytes(&options->layout, size, held);
	}
	char key[SHA256_HEX_BYTES];
	struct local_device_description device = { 0 };
	const uint64_t wanted = wanted_bytes(&options->layout, size, result);
	const uint64_t needed = used < wanted ? wanted - used : 0;
	good = good &&
	       storage_device_key_for(drive->path, options->external != 0, key,
				      &device) == STATUS_OK;
	if (good && options->plan != 0)
		device.available_bytes = drive->device.available_bytes;
	const char *reason =
		good ? local_device_space_refusal(device.total_bytes,
						  device.available_bytes,
						  needed, options->floor, 0,
						  device.readonly) :
		       "in use or unverified destination";
	if (reason != NULL) {
		(void)fprintf(stderr,
			      "replicas: %s excluded: %s bytes=%" PRIu64
			      " available=%" PRIu64 "\n",
			      entry.path, reason, needed,
			      device.available_bytes);
		release_entry(&entry, current, earlier);
		return good && options->drives == NULL;
	}
	creation_line(options, parent, entry.base, result, needed,
		      device.available_bytes);
	if (!plan)
		good = copy_pack(options, &entry, parent, key, fresh, held,
				 options->parts);
	if (good) {
		options->made++;
		options->bytes += needed;
	}
	release_entry(&entry, current, earlier);
	return good;
}
static void shell_word(FILE *out, const char *word)
{
	(void)fputc('\'', out);
	for (const char *cursor = word; *cursor != '\0'; cursor++) {
		if (*cursor == '\'')
			(void)fputs("'\\''", out);
		else
			(void)fputc(*cursor, out);
	}
	(void)fputc('\'', out);
}
static bool drive_walk(struct options *options, const struct drive *drive)
{
	char paths[REPLICA_LAYOUTS][REPLICA_PATH_CAPACITY];
	const uint32_t count = replica_directories(drive->path, paths);
	struct stat file;
	if (count == 0 || stat(drive->path, &file) != 0)
		return false;
	bool valid = true;
	for (uint32_t layout = 0; layout < count; layout++) {
		int folder = directory_open(paths[layout], file.st_dev, false,
					    false);
		if (folder < 0)
			continue;
		if (options->action == CREATE) {
			char name[NAME_BYTES], partial[NAME_BYTES],
				receipt[NAME_BYTES];
			(void)snprintf(name, sizeof(name), REPLICA_NAME_FORMAT,
				       options->header.header_digest);
			bool exists = name_join(partial, name, PARTIAL) &&
				      name_join(receipt, name,
						REPLICA_RECEIPT_SUFFIX) &&
				      (!absent(folder, name) ||
				       !absent(folder, partial) ||
				       !absent(folder, receipt));
			if (options->roles != NULL)
				exists = name_join(name, options->digest,
						   FOLDER_SUFFIX) &&
					 !absent(folder, name);
			if (exists)
				valid = create_at(options, drive, paths[layout],
						  folder);
			(void)close(folder);
			if (exists)
				return valid;
		} else if (!inventoried(options, paths[layout], folder,
					drive->path))
			valid = false;
	}
	if (options->action != CREATE)
		return valid;
	for (uint32_t layout = 0; layout < count; layout++) {
		int folder = directory_open(paths[layout], file.st_dev, true,
					    options->plan != 0);
		if (folder < 0)
			continue;
		valid = create_at(options, drive, paths[layout], folder);
		(void)close(folder);
		return valid;
	}
	(void)fprintf(
		stderr,
		"replicas: %s has no writable replica directory\nsudo mkdir -p -- ",
		drive->path);
	shell_word(stderr, paths[count - 1u]);
	(void)fprintf(stderr, "\nsudo chown %ju:%ju -- ", (uintmax_t)geteuid(),
		      (uintmax_t)getegid());
	shell_word(stderr, paths[count - 1u]);
	(void)fputc('\n', stderr);
	return options->drives == NULL;
}
static bool drive_named(const char *names, const char *mount)
{
	if (names == NULL)
		return true;
	for (const char *name = names; *name != '\0';) {
		size_t length = strcspn(name, ",");
		if (strlen(mount) == length &&
		    strncmp(mount, name, length) == 0)
			return true;
		name += length;
		if (*name == ',')
			name++;
	}
	return false;
}
static int drive_order(const void *left, const void *right)
{
	const struct drive *a = left, *b = right;
	if (a->device.external != b->device.external)
		return a->device.external ? 1 : -1;
	if (a->device.available_bytes != b->device.available_bytes)
		return a->device.available_bytes > b->device.available_bytes ?
			       -1 :
			       1;
	return strcmp(a->path, b->path);
}
static bool drive_list(const struct options *options, FILE *mounts,
		       struct drive *drives, uint32_t *length)
{
	dev_t seen[MOUNTS_MOST];
	uint32_t count = 0, seen_count = 0;
	char point[PATH_MAX];
	while (count < MOUNTS_MOST &&
	       next_mount_point(mounts, seen, &seen_count, point)) {
		if (drive_named(options->drives, point)) {
			(void)snprintf(drives[count].path,
				       sizeof(drives[count].path), "%s", point);
			count++;
		}
	}
	if (options->drives != NULL) {
		uint32_t wanted = 1;
		for (const char *cursor = options->drives; *cursor != '\0';
		     cursor++)
			if (*cursor == ',')
				wanted++;
		if (count != wanted) {
			(void)fprintf(
				stderr,
				"replicas: unknown or repeated drive in %s\n",
				options->drives);
			return false;
		}
	}

	*length = count;
	return true;
}
static bool run(struct options *options, struct drive *drives, uint32_t count,
		bool describe)
{
	struct local_device_description source = { 0 };
	if (options->action == CREATE &&
	    (local_device_describe(options->source, &source) != STATUS_OK ||
	     (local_device_media_refusal(&source, options->external != 0) !=
		      NULL &&
	      strcmp(source.filesystem, "tmpfs") != 0)))
		return false;
	bool valid = true;
	for (uint32_t index = 0; index < count; index++) {
		struct drive *drive = &drives[index];
		drive->reason =
			local_device_describe(drive->path, &drive->device) ==
					STATUS_OK ?
				local_device_media_refusal(&drive->device,
							   options->external !=
								   0) :
				"unknown physical topology";
		if (options->action == CREATE && drive->reason == NULL &&
		    local_device_overlaps(&source, &drive->device))
			drive->reason = "source drive";
		uint64_t available = drive->device.available_bytes;
		drive->device.available_bytes =
			available < drive->reserved ?
				0 :
				available - drive->reserved;
	}
	source_row(options);
	qsort(drives, count, sizeof(*drives), drive_order);
	for (uint32_t index = 0;
	     index < count && options->made < options->copies &&
	     options->result != EXIT_RESUME;
	     index++) {
		struct drive *drive = &drives[index];
		if (options->action == CREATE)
			for (uint32_t earlier = 0;
			     earlier < index && drive->reason == NULL;
			     earlier++)
				if (drives[earlier].reason == NULL &&
				    local_device_overlaps(
					    &drives[earlier].device,
					    &drive->device))
					drive->reason =
						"duplicate physical device";
		if (options->action == LIST && describe)
			row(options, "drive", drive->path, "", "", "", "",
			    drive->reason != NULL ? drive->reason : "eligible",
			    0, 0, drive->device.available_bytes);
		if (drive->reason != NULL) {
			if (options->action != LIST)
				(void)fprintf(stderr,
					      "replicas: %s excluded: %s\n",
					      drive->path, drive->reason);
			if (options->drives != NULL && options->action != LIST)
				valid = false;
			continue;
		}
		const uint64_t before = options->bytes;
		if (!drive_walk(options, drive) &&
		    options->result != EXIT_RESUME)
			valid = false;
		if (options->plan != 0)
			drive->reserved += options->bytes - before;
	}
	return valid;
}

/* Model state lasts for one pass. Re-read actual free space after a copy. For a plan
 * carry only the earlier selections' space on each drive through the next sort. */
static bool models_run(struct options *options, FILE *mounts)
{
	struct drive *drives = calloc(MOUNTS_MOST, sizeof(*drives));
	uint32_t count = 0;
	if (drives == NULL || !drive_list(options, mounts, drives, &count)) {
		free(drives);
		return false;
	}
	bool good = true, describe = true;
	uint32_t passes = options->model_count == 0 ? 1u : options->model_count;
	for (uint32_t index = 0; index < passes; index++) {
		struct options one = *options;
		one.model = options->models[index];
		one.bytes = 0;
		one.made = 0;
		if (one.action == CREATE && one.plan == 0 &&
		    (now_ns() >= one.deadline || FAULT_POINT(replica_budget))) {
			options->result = EXIT_RESUME;
			break;
		}
		if (!model_open(&one)) {
			(void)fprintf(stderr,
				      "replicas: cannot open model %s\n",
				      one.model);
			good = false;
		} else {
			if (!run(&one, drives, count, describe) || one.missing)
				good = false;
			if (one.missing && options->action == DELETE)
				options->missing = true;
			if (one.rows != options->rows)
				describe = false;
			options->rows = one.rows;
			options->found = one.found;
			options->made += one.made;
			options->bytes += one.bytes;
		}
		fitq2_container_close(&one.folder);
		free(one.roles);
		if (one.result == EXIT_RESUME) {
			options->result = one.result;
			break;
		}
	}
	free(drives);
	return good;
}
int replicas_command(int count, char **arguments, FILE *mounts)
{
	struct options options = { .parts = STORAGE_ALL,
				   .copies = MOUNTS_MOST,
				   .floor = LOCAL_DEVICE_DEFAULT_FLOOR_PERCENT,
				   .workers = PREPARE_COPY_WORKERS_DEFAULT,
				   .seconds = DEFAULT_SECONDS,
				   .rate = RATE_DEFAULT };
	if (!parse(&options, count, arguments)) {
		(void)fputs(
			"usage: anemone replicas list [MODEL ...] [--json=0|1]\n"
			"       anemone replicas create MODEL [MODEL ...] [--copies=N] [--plan=0|1] "
			"[--replica_external=0|1] [--replica_floor_percent=20] "
			"[--copy_workers=24] [--rate_mib=0] [--seconds=1650]\n"
			"       anemone replicas verify [MODEL ...]\n"
			"       anemone replicas delete MODEL | --all_models=1 [--stale=0|1] [--yes=0|1]\n"
			"all actions take [--parts=all|weights|engrams] [--drives=auto|MOUNT[,MOUNT...]]\n",
			stderr);
		return EXIT_USAGE;
	}
	if (mounts == NULL) {
		(void)fputs("replicas: cannot open mounts\n", stderr);
		return EXIT_FAILURE;
	}
	options.deadline = now_ns() + (uint64_t)options.seconds * SECOND_NS;
	if (options.action == LIST)
		(void)fputs(
			options.json != 0 ?
				"[" :
				"kind     digest           parts    state              disk GB    free GB "
				"   room GB drive                path\n",
			stdout);
	struct sigaction action = { .sa_handler = SIG_IGN }, previous;
	if (sigaction(SIGIO, &action, &previous) != 0)
		return EXIT_FAILURE;
	bool good = models_run(&options, mounts);
	if (sigaction(SIGIO, &previous, NULL) != 0)
		good = false;
	if (options.json != 0)
		(void)puts("]");
	if (options.missing)
		return EXIT_FAILURE;
	if (options.action == CREATE || options.action == DELETE) {
		uint32_t total = options.action == CREATE ? options.made :
							    options.found;
		(void)printf("total: %" PRIu32 " %s, %.1f GB\n", total,
			     total == 1 ? "copy" : "copies",
			     (double)options.bytes / GB);
		if (good && options.action == DELETE && total == 0) {
			(void)puts("nothing to delete");
			return EXIT_SUCCESS;
		}
	}
	if (options.action == DELETE && options.yes == 0) {
		(void)fputs("repeat to delete: anemone replicas delete",
			    stdout);
		for (int index = FIRST_ARGUMENT; index < count; index++) {
			if (strncmp(arguments[index],
				    "--yes=", strlen("--yes=")) == 0)
				continue;
			(void)fputc(' ', stdout);
			shell_word(stdout, arguments[index]);
		}
		(void)puts(" --yes=1");
		return EXIT_USAGE;
	}
	if (options.action == DELETE && options.found != 0)
		(void)fputs(
			"Re-tune affected profiles with anemone autotune PACK --retune\n",
			stdout);
	if (options.result == EXIT_RESUME)
		(void)fputs("Repeat the same command to resume.\n", stderr);
	return good ? options.result : EXIT_FAILURE;
}
int replicas_cli(int count, char **arguments)
{
	FILE *mounts = fopen("/proc/self/mounts", "re");
	int result = replicas_command(count, arguments, mounts);
	if (mounts != NULL)
		(void)fclose(mounts);
	return result;
}
