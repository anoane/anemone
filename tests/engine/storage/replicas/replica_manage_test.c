/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Real pack offsets and direct reads. The only mount the command sees is a private directory. */
#include "engine/storage/replicas/replica_internal.h"
#include "engine/storage/io/storage_parts.h"
#include "engine/storage/io/storage_snapshot.h"
#include "engine/engram/engram_disk.h"
#include "engine/engram/engram_step.h"
#include "support/engram_pack.h"
#include "common/hooks.h"
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

#define ARGUMENTS_MOST 20
#define COMMAND_BYTES (PATH_MAX * 2u)
#define USAGE 2
#define MODE 0600
#define TEST_ATTRIBUTE_BYTES 2048u
#define DIGEST_BYTES 17u
#define EXIT_RESUME 75
#define DROP "delete MODEL --yes=1"
#define SIDE_BYTES (PATH_MAX + 128u)
#define TWO_COPIES 2u
#define PART_CREATE \
	"create MODEL --parts=engrams --replica_floor_percent=0 --copy_workers=1"
#define COMPLETE \
	"create MODEL --parts=weights --replica_floor_percent=0 --copy_workers=1"
#define TRIM "delete MODEL --parts=engrams --yes=1"
#define DELETE_ALL "delete --all_models=1 --yes=1"
static char root[] = "/var/tmp/anemone-copies-XXXXXX";
static char source[] = "/dev/shm/anemone-source-XXXXXX";
static char digest[DIGEST_BYTES], path[PATH_MAX], drive[PATH_MAX];
static unsigned failures;
static char *selected = source;
static void expect(bool valid, const char *reason)
{
	if (!valid) {
		(void)fprintf(stderr, "FAILED: %s\n", reason);
		failures++;
	}
}
static int command(const char *text)
{
	char buffer[COMMAND_BYTES];
	(void)snprintf(buffer, sizeof(buffer), "anemone replicas %s", text);
	char *arguments[ARGUMENTS_MOST], *next = buffer;
	int count = 0;
	while (next != NULL && count < ARGUMENTS_MOST) {
		char *item = strsep(&next, " ");
		arguments[count++] = strcmp(item, "MODEL") == 0	   ? selected :
				     strcmp(item, "ORIGINAL") == 0 ? source :
				     strcmp(item, "DIGEST") == 0   ? digest :
				     strcmp(item, "DRIVE") == 0	   ? drive :
								     item;
	}
	FILE *mounts = tmpfile();
	if (mounts == NULL)
		return -1;
	(void)fprintf(mounts, "/dev/fixture %s ext4 rw 0 0\n", root);
	expect(fseek(mounts, 0, SEEK_SET) == 0, "mount stream");
	const int result = replicas_command(count, arguments, mounts);
	(void)fclose(mounts);
	return result;
}
static void run(const char *text, int expected)
{
	const int result = command(text);
	if (result != expected)
		(void)fprintf(stderr, "got %d expected %d: ", result, expected);
	expect(result == expected, text);
}
static bool copy_is(uint32_t held)
{
	int file = open(path, O_RDONLY | O_CLOEXEC);
	if (file < 0)
		return false;
	struct storage_parts parts;
	bool good = storage_parts_read(file, &parts) && parts.held == held;
	(void)close(file);
	return good;
}
static void completion_plan(uint64_t bytes)
{
	/* An attribute can occupy an extra block. That block buys no pack data. */
	const char name[] = "user.anemone.test";
	const unsigned char attribute[TEST_ATTRIBUTE_BYTES] = { 0 };
	struct storage_parts parts;
	int file = open(path, O_RDONLY | O_CLOEXEC);
	if (file < 0 || !storage_parts_read(file, &parts) ||
	    fsetxattr(file, name, attribute, sizeof(attribute), XATTR_CREATE) !=
		    0) {
		expect(false, "install metadata block");
		if (file >= 0)
			(void)close(file);
		return;
	}
	bytes -= parts.index_end;
	for (uint32_t index = 0; index < parts.count; index++)
		bytes -= parts.end[index] - parts.start[index];
	char expected[SIDE_BYTES], line[SIDE_BYTES];
	(void)snprintf(expected, sizeof(expected), "(%" PRIu64 " bytes)",
		       bytes);
	FILE *capture = tmpfile();
	int saved = dup(STDOUT_FILENO);
	bool good = capture != NULL && saved >= 0 && fflush(stdout) == 0 &&
		    dup2(fileno(capture), STDOUT_FILENO) == STDOUT_FILENO;
	if (good) {
		good = command(COMPLETE " --plan=1") == 0 &&
		       fflush(stdout) == 0 &&
		       fseek(capture, 0, SEEK_SET) == 0 &&
		       fgets(line, sizeof(line), capture) != NULL &&
		       strstr(line, expected) != NULL;
		good = dup2(saved, STDOUT_FILENO) == STDOUT_FILENO && good;
	}
	if (saved >= 0)
		(void)close(saved);
	if (capture != NULL)
		(void)fclose(capture);
	expect(good, "plan counts all missing data despite metadata blocks");
	expect(fremovexattr(file, name) == 0, "remove metadata block");
	(void)close(file);
}
static bool searched(const struct pack_header *header, bool sparse,
		     uint32_t wanted)
{
	FILE *mounts = tmpfile();
	if (mounts == NULL)
		return false;
	const char *original = source;
	char names[1][REPLICA_PATH_CAPACITY];
	(void)fprintf(mounts, "/dev/fixture %s ext4 rw 0 0\n", root);
	expect(fseek(mounts, 0, SEEK_SET) == 0, "mount stream");
	const uint32_t found = replicas_search_mounts(
		sparse, mounts, &original, 1, header, names, 1, false);
	(void)fclose(mounts);
	return found == wanted && (found == 0 || strcmp(names[0], path) == 0);
}
static void disk_test(const struct engram_record *engram, bool has_tables)
{
	const char *paths[] = { source, path };
	struct storage_reader *reader = NULL, *mapped = NULL;
	struct pack_record *pack = NULL;
	bool good =
		storage_direct.reader_open(paths, 1, &reader) == STATUS_OK &&
		pack_open_entry(&storage_direct, reader, &pack) == STATUS_OK &&
		engram_disk_sources_open(paths, TWO_COPIES, pack, engram,
					 &mapped) == STATUS_OK;
	struct engram_disk *disk = NULL;
	if (good)
		good = engram_disk_open(engram_description_of(engram), pack,
					&storage_direct, mapped, 0, 0, 1, 0,
					&disk) == STATUS_OK;
	expect(good == has_tables,
	       "only table holders can enter the disk reader");
	if (good) {
		const uint64_t row = 0;
		unsigned char output[ENGRAM_ROW_BYTES];
		for (uint32_t table = 0; table < TEST_ENGRAM_PACK_TABLES;
		     table++) {
			for (uint32_t pass = 0; pass < TWO_COPIES; pass++) {
				bool exact =
					engram_disk_gather(disk, table, &row, 1,
							   output) == STATUS_OK;
				for (uint32_t byte = 0;
				     exact && byte < sizeof(output); byte++)
					exact = output[byte] ==
						(unsigned char)(byte * TEST_ENGRAM_PACK_PATTERN_MULTIPLIER +
								table);
				expect(exact,
				       "verified disk row on either drive");
			}
		}
		expect(engram_disk_copy_verified(disk, 0) > 0 &&
			       engram_disk_copy_verified(disk, 1) > 0,
		       "both table holders answer runtime reads");
	}
	engram_disk_close(disk);
	storage_direct.reader_close(mapped);
	pack_close(pack);
	storage_direct.reader_close(reader);
}
#if CHECKING_HOOKS_ENABLED
static void simultaneous_create(void)
{
	pid_t child = fork();
	if (child == 0) {
		if (!fault_arm("replica_pause_linked", 1))
			_exit(EXIT_FAILURE);
		_exit(command(PART_CREATE));
	}
	int status = 0;
	if (child > 0 && waitpid(child, &status, WUNTRACED) == child &&
	    WIFSTOPPED(status)) {
		run(PART_CREATE, EXIT_FAILURE);
		expect(kill(child, SIGCONT) == 0 &&
			       waitpid(child, &status, 0) == child &&
			       WIFEXITED(status) && WEXITSTATUS(status) == 0,
		       "winner publishes");
		run(DROP, 0);
	} else
		expect(false, "pause after linking checkpoint");
}
static void killed(const char *fault, const char *text)
{
	pid_t child = fork();
	if (child == 0) {
		if (!fault_arm(fault, 1))
			_exit(EXIT_FAILURE);
		_exit(command(text));
	}
	int status = 0;
	expect(child > 0 && waitpid(child, &status, 0) == child &&
		       WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
	       fault);
}
static void fault(const char *point, const char *text)
{
	expect(fault_arm(point, 1), point);
	run(text, EXIT_FAILURE);
	expect(fault_disarm() == 1, point);
}
#endif
static void refusal_checks(const struct pack_header *header)
{
	char lock[SIDE_BYTES], old_lock[SIDE_BYTES], other[SIDE_BYTES],
		receipt[SIDE_BYTES], verified[SIDE_BYTES];
	(void)snprintf(lock, sizeof(lock), "%s.copy-lock", path);
	(void)snprintf(old_lock, sizeof(old_lock),
		       "%s/anemone_engram_rnd/replicas/.%s.anemone.copy.lock",
		       root, digest);
	(void)snprintf(verified, sizeof(verified), "%s.verified", path);
	(void)snprintf(receipt, sizeof(receipt), "%s.receipt", path);
	(void)snprintf(other, sizeof(other), "%s/saved", root);
	expect(rename(receipt, other) == 0, "hide receipt");
	run(DROP, EXIT_FAILURE);
	expect(symlink(other, receipt) == 0, "receipt link");
	run(DROP, EXIT_FAILURE);
	expect(unlink(receipt) == 0 && rename(other, receipt) == 0,
	       "restore receipt");
	expect(rename(path, other) == 0 && symlink(source, path) == 0,
	       "payload link");
	run(DROP, EXIT_FAILURE);
	expect(unlink(path) == 0 && rename(other, path) == 0,
	       "restore payload");
	int file = open(lock, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, MODE);
	expect(file >= 0 && flock(file, LOCK_EX | LOCK_NB) == 0, "lock held");
	run(DROP, EXIT_FAILURE);
	expect(close(file) == 0, "release copy lock");
	file = open(old_lock, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, MODE);
	expect(file >= 0 && flock(file, LOCK_EX | LOCK_NB) == 0,
	       "earlier lock");
	run(DROP, EXIT_FAILURE);
	expect(close(file) == 0, "release copier lock");
#if CHECKING_HOOKS_ENABLED
	pid_t child = fork();
	if (child == 0) {
		if (!fault_arm("replica_pause_delete", 1))
			_exit(EXIT_FAILURE);
		_exit(command(DROP));
	}
	int status = 0;
	if (child > 0 && waitpid(child, &status, WUNTRACED) == child &&
	    WIFSTOPPED(status)) {
		run(DROP, EXIT_FAILURE);
		expect(rename(path, other) == 0 && symlink(source, path) == 0,
		       "swap just before unlink");
		expect(kill(child, SIGCONT) == 0 &&
			       waitpid(child, &status, 0) == child &&
			       WIFEXITED(status) &&
			       WEXITSTATUS(status) == EXIT_FAILURE,
		       "refuse swapped name");
		expect(unlink(path) == 0 && rename(other, path) == 0,
		       "undo swap");
	} else
		expect(false, "pause at final inode check");
#endif
	struct stat info;
	expect(stat(path, &info) == 0, "verified inode");
	FILE *record = fopen(verified, "wx");
	bool written =
		record != NULL && fchmod(fileno(record), MODE) == 0 &&
		fprintf(record,
			"anemone-verified 2 key=%064u inode=%" PRIu64
			" size=%" PRIu64
			" mtime_ns=1 ctime_ns=1 manifest=%064u pack=%s chunks=1\n",
			1u, (uint64_t)info.st_ino, header->file_byte_count, 1u,
			digest) > 0;
	if (record != NULL)
		written = fclose(record) == 0 && written;
	expect(written, "copy stage receipt");
	run(TRIM, 0);
	expect(access(verified, F_OK) != 0,
	       "no whole verification after punch");
	run("delete MODEL --parts=engrams", 0);
	run(PART_CREATE, 0);
	expect(link(path, other) == 0, "adopted second name");
	run(DROP, 0);
	expect(access(other, F_OK) == 0 && unlink(other) == 0,
	       "other name kept");
	expect(access(lock, F_OK) != 0 && access(old_lock, F_OK) != 0,
	       "lock names cleared");
	run(PART_CREATE, 0);
#if CHECKING_HOOKS_ENABLED
	killed("replica_kill_delete", DROP);
	killed("replica_kill_unlinked", DROP);
	expect(access(receipt, F_OK) == 0 && access(path, F_OK) != 0,
	       "orphan receipt");
	run("list MODEL", 0);
	run(DROP, 0);
	expect(access(receipt, F_OK) != 0, "orphan removed");
	run(PART_CREATE, 0);
	killed("replica_kill_sidecars", DROP);
	run(DROP, 0);
	fault("replica_publish_sync", PART_CREATE);
	run(PART_CREATE, 0);
	fault("replica_delete_sync", DROP);
	run(DROP, 0);
	run(PART_CREATE, 0);
	fault("replica_unlink_sync", DROP);
	run(DROP, 0);
	run(PART_CREATE, 0);
#endif
	run(COMPLETE, 0);
}
static void all_models_test(void)
{
	char alternate[] = "/dev/shm/anemone-second-XXXXXX";
	unsigned char *bytes = NULL;
	struct engram_record *engram = NULL;
	int file = mkstemp(alternate);
	if (file < 0 ||
	    test_engram_pack_open_heads(TEST_ENGRAM_PACK_HEADS + 1u, &bytes,
					&engram) != STATUS_OK) {
		expect(false, "another model");
		if (file >= 0) {
			(void)close(file);
			(void)unlink(alternate);
		}
		return;
	}
	struct pack_header header;
	memcpy(&header, bytes, sizeof(header));
	expect(write(file, bytes, (size_t)header.file_byte_count) ==
			       (ssize_t)header.file_byte_count &&
		       close(file) == 0,
	       "other source");
	selected = alternate;
	run("create MODEL MODEL --plan=1", USAGE);
	run("delete ORIGINAL MODEL --yes=1", USAGE);
	run("create MODEL ORIGINAL --copy_workers=1 --replica_floor_percent=0 --plan=1",
	    0);
#if CHECKING_HOOKS_ENABLED
	expect(fault_arm("replica_budget", TWO_COPIES),
	       "deadline for second model");
	run("create ORIGINAL MODEL --copy_workers=1 --replica_floor_percent=0",
	    EXIT_RESUME);
	expect(fault_disarm() == TWO_COPIES, "both models share the deadline");
#endif
	char other[PATH_MAX];
	(void)snprintf(other, sizeof(other),
		       "%s/anemone_engram_rnd/replicas/%016" PRIx64 ".anemone",
		       root, header.header_digest);
	expect(access(other, F_OK) != 0,
	       "no copy from a plan or past deadline");
	run("create /dev/null ORIGINAL MODEL --copy_workers=1 --replica_floor_percent=0 --parts=all",
	    EXIT_FAILURE);
	run("verify MODEL ORIGINAL", 0);
	run("list MODEL ORIGINAL --json=1", 0);
	expect(strcmp(path, other) != 0 && access(other, F_OK) == 0,
	       "second digest");
	char alias[PATH_MAX], parent[PATH_MAX];
	(void)snprintf(parent, sizeof(parent), "%s/alias", root);
	expect(symlink("/dev/shm", parent) == 0, "alias parent");
	(void)snprintf(alias, sizeof(alias), "%s/alias/%s", root,
		       strrchr(alternate, '/') + 1);
	selected = alias;
	char repeated[COMMAND_BYTES];
	(void)snprintf(repeated, sizeof(repeated), "create MODEL %s --plan=1",
		       alternate);
	run(repeated, USAGE);
	run("delete MODEL --yes=0", USAGE);
	run("delete MODEL --parts=weights --yes=1", 0);
	expect(copy_is(0), "one digest did not affect the other");
	selected = source;
	file = open(path, O_RDONLY | O_CLOEXEC);
	expect(file >= 0, "hold first model");
	run(DELETE_ALL, EXIT_FAILURE);
	expect(close(file) == 0 && access(other, F_OK) != 0 && copy_is(0),
	       "busy first model, second deleted");
	expect(unlink(parent) == 0 && unlink(alternate) == 0,
	       "other fixture cleaned");
	engram_close(engram);
	free(bytes);
}
static void lying_receipt(const struct pack_header *header)
{
	struct storage_parts parts;
	expect(getxattr(path, STORAGE_PARTS_ATTRIBUTE, &parts, sizeof(parts)) ==
		       (ssize_t)sizeof(parts),
	       "read label");
	struct storage_parts wrong = parts;
	wrong.held = STORAGE_WEIGHTS;
	expect(setxattr(path, STORAGE_PARTS_ATTRIBUTE, &wrong, sizeof(wrong),
			XATTR_REPLACE) == 0,
	       "disagree with receipt");
	expect(searched(header, true, 0), "lying receipt skipped");
	run("verify DIGEST", EXIT_FAILURE);
	wrong = parts;
	wrong.start[0] += PACK_BLOCK_BYTES;
	expect(setxattr(path, STORAGE_PARTS_ATTRIBUTE, &wrong, sizeof(wrong),
			XATTR_REPLACE) == 0 &&
		       searched(header, true, 0),
	       "wrong source layout refused");
	expect(setxattr(path, STORAGE_PARTS_ATTRIBUTE, &parts, sizeof(parts),
			XATTR_REPLACE) == 0,
	       "restore label");
}
static void roles_test(void)
{
	/* Both copies see the only map on the first drive. Sending the host to that drive too
	 * would make it deliver both large reads. */
	static const struct snapshot_work work = {
		.host = { { 211, 0 }, { 0, 211 } },
		.cards = { { 237, 0 }, { 181, 56 } }
	};
	struct storage_roles roles = storage_snapshot_roles(&work, TWO_COPIES);
	expect(roles.host == 1 && roles.cards == 0,
	       "host leaves the map drive");
	static const struct snapshot_work separate = {
		.host = { { 211, 0 }, { 0, 211 } },
		.cards = { { 237, 0 }, { 0, 237 } }
	};
	roles = storage_snapshot_roles(&separate, TWO_COPIES);
	expect(roles.host == 0 && roles.cards == 1, "ties keep today's order");
	roles = storage_snapshot_roles(&work, 1);
	expect(roles.host == 0 && roles.cards == 0,
	       "one copy serves both roles");
}

int main(void)
{
	roles_test();
	unsigned char *bytes = NULL;
	struct engram_record *engram = NULL;
	int file = mkstemp(source);
	if (file < 0 || mkdtemp(root) == NULL ||
	    setenv("HOME", "/dev/shm", 1) != 0 ||
	    test_engram_pack_open(&bytes, &engram) != STATUS_OK)
		return EXIT_FAILURE;
	struct pack_header header;
	memcpy(&header, bytes, sizeof(header));
	(void)snprintf(digest, sizeof(digest), "%016" PRIx64,
		       header.header_digest);
	(void)snprintf(path, sizeof(path),
		       "%s/anemone_engram_rnd/replicas/%s.anemone", root,
		       digest);
	(void)snprintf(drive, sizeof(drive), "--drives=%s", root);
	expect(write(file, bytes, (size_t)header.file_byte_count) ==
			       (ssize_t)header.file_byte_count &&
		       close(file) == 0,
	       "write source");
	run("delete", USAGE);
	run("delete MODEL --all_models=1", USAGE);
	run("delete MODEL --yes=1 --yes=0", USAGE);
	run("delete MODEL --parts=bad", USAGE);
	run("create", USAGE);
	run("create MODEL --copy_workers=0", USAGE);
	run("create MODEL --copies=0", USAGE);
	run("create MODEL --replica_floor_percent=100", USAGE);
	run("delete DIGEST --drives=/missing --yes=1", EXIT_FAILURE);
	run(PART_CREATE
	    " DRIVE --plan=1 --copies=1 --replica_external=0 --rate_mib=1 --seconds=10",
	    0);
	expect(access(path, F_OK) != 0, "no copy from a plan");
#if CHECKING_HOOKS_ENABLED
	simultaneous_create();
	fault("replica_prepare_sync", PART_CREATE);
	killed("replica_kill_unnamed", PART_CREATE);
	killed("replica_kill_linked", PART_CREATE);
	killed("replica_kill_allocated", PART_CREATE);
	fault("replica_no_space", PART_CREATE);
	run("list --json=1", 0);
	run(DELETE_ALL, 0);
	expect(fault_arm("prepare_copy_stop_written", 1), "arm deadline");
	run(PART_CREATE, EXIT_RESUME);
	expect(fault_disarm() == 1, "stop on a chunk");
	killed("prepare_copy_killed_verified", PART_CREATE);
	fault("replica_layout_sync", PART_CREATE);
	killed("replica_kill_layout", PART_CREATE);
	killed("replica_kill_verified", PART_CREATE);
	killed("replica_kill_renamed", PART_CREATE);
#endif
	run(PART_CREATE, 0);
	expect(copy_is(STORAGE_ENGRAMS), "tables only");
	run("verify MODEL", 0);
	run("list DIGEST --parts=engrams --json=1 DRIVE", 0);
	run("delete MODEL", USAGE);
	expect(copy_is(STORAGE_ENGRAMS), "dry run kept copy");
	expect(searched(&header, true, 1) && searched(&header, false, 0),
	       "only the new search sees a part");
	completion_plan(header.file_byte_count);
	lying_receipt(&header);
	disk_test(engram, true);
	run(PART_CREATE, 0);
#if CHECKING_HOOKS_ENABLED
	fault("replica_prepare_sync", COMPLETE);
	fault("replica_no_space", COMPLETE);
	killed("replica_kill_allocated", COMPLETE);
	fault("replica_layout_sync", COMPLETE);
	killed("replica_kill_layout", COMPLETE);
	run("verify MODEL", EXIT_FAILURE);
	run(DROP, 0);
	expect(access(path, F_OK) != 0, "delete a dead completion");
	run(PART_CREATE, 0);
	killed("replica_kill_layout", COMPLETE);
	killed("replica_kill_verified", COMPLETE);
	fault("replica_receipt_full", COMPLETE);
	fault("replica_receipt_sync", COMPLETE);
	killed("replica_kill_before_receipt", COMPLETE);
#endif
	run(COMPLETE, 0);
	expect(copy_is(0), "completed");
	disk_test(engram, true);
	expect(searched(&header, true, 1) && searched(&header, false, 1),
	       "both searches see a whole copy");
	run("verify DIGEST", 0);
	all_models_test();
	refusal_checks(&header);
	file = open(path, O_RDONLY | O_CLOEXEC);
	expect(file >= 0, "reader");
	run("delete MODEL --yes=1", EXIT_FAILURE);
	(void)close(file);
	char link_path[PATH_MAX];
	(void)snprintf(link_path, sizeof(link_path), "%s/other", root);
	expect(link(path, link_path) == 0, "adopted");
	run(TRIM, EXIT_FAILURE);
	expect(unlink(link_path) == 0, "release hard link");
#if CHECKING_HOOKS_ENABLED
	fault("replica_intent_sync", TRIM);
	killed("replica_kill_intent", TRIM);
	fault("replica_receipt_sync", TRIM);
	fault("replica_receipt_directory_sync", TRIM);
	killed("replica_kill_after_receipt", TRIM);
	killed("replica_kill_marked", TRIM);
	fault("replica_punch", TRIM);
	fault("replica_punch_sync", TRIM);
	killed("replica_kill_punched", TRIM);
	killed("replica_kill_punch", TRIM);
#endif
	run(TRIM, 0);
	expect(copy_is(STORAGE_WEIGHTS), "weights only");
	disk_test(engram, false);
	run("verify", 0);
	run(PART_CREATE, 0);
	run("delete MODEL --parts=weights --yes=1", 0);
	expect(copy_is(STORAGE_ENGRAMS), "remove weights");
	file = open(path, O_WRONLY | O_CLOEXEC);
	struct pack_extent table;
	memcpy(&table, bytes + PACK_BLOCK_BYTES + sizeof(table), sizeof(table));
	unsigned char wrong = (unsigned char)(bytes[table.byte_offset] ^ 1u);
	expect(file >= 0 &&
		       pwrite(file, &wrong, 1, (off_t)table.byte_offset) == 1 &&
		       close(file) == 0,
	       "corrupt table byte");
	run("verify", EXIT_FAILURE);
	run("delete DIGEST --stale=1 --yes=1", 0);
	expect(copy_is(STORAGE_ENGRAMS), "current source kept");
	expect(unlink(source) == 0, "remove source");
	run(DROP, EXIT_FAILURE);
	expect(copy_is(STORAGE_ENGRAMS), "missing path needs digest");
	run("delete DIGEST --stale=1 --yes=1", 0);
	expect(access(path, F_OK) != 0, "stale copy deleted");
	(void)snprintf(link_path, sizeof(link_path),
		       "%s/anemone_engram_rnd/replicas", root);
	(void)rmdir(link_path);
	(void)snprintf(link_path, sizeof(link_path), "%s/anemone_engram_rnd",
		       root);
	(void)rmdir(link_path);
	expect(rmdir(root) == 0, "scratch empty");
	engram_close(engram);
	free(bytes);
	return failures != 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
