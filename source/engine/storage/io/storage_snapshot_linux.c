/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* storage_snapshot_linux.c: contract in storage_snapshot.h. */
#include "storage_snapshot.h"
#include "storage_parts.h"
#include "local_device.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "common/checked_size.h"
#include "common/hooks.h"
#include "engine/formats/digest/pack_digest.h"
#include "engine/formats/fitq/fitq2_order.h"
#include "engine/formats/fitq/fitq2_rows.h"
#include "engine/formats/weights/checkpoint_layout.h"
#include "engine/formats/weights/exl3_storage.h"
#include "storage_file_bounds.h"

#define BLOCK_BYTES ((uint64_t)PACK_BLOCK_BYTES)
#define GAP_BYTES 65536u /* two ranges nearer than this are one read */
#define RANGE_EXTRA_BYTES \
	(GAP_BYTES +      \
	 2u * PACK_BLOCK_BYTES) /* what a range may read beside itself */
#define ALONE_EXTRA_BYTES \
	((uint64_t)RANGE_EXTRA_BYTES * 2u) /* a part's in a window */
#define PART_BYTES \
	16777216u /* the most of a segment laid out from one window */
#define WINDOW_PARTS 128u
#define SOURCES_OF_PART 2u /* a table's rows: values and scales */
#define SCALE_NOT_A_NUMBER 0xFF
#define MILLISECONDS_PER_SECOND 1000ull
#define WORD_BITS 64u
/* A unit of signs, a word of the file, and one of factors, a tile's outputs */
#define SIGNS_PER_UNIT 32u
#define FLOATS_PER_UNIT 16u
#define FLOAT16_ONE 0x3C00u
#define FLOAT16_SIGN_SHIFT 15u

/* A run of one segment's bytes: what the caller wants of it, and the whole units around that. */
struct part {
	const struct snapshot_segment *segment;
	unsigned char *destination; /* of the byte wanted first */
	uint64_t begin, end; /* wanted, from the segment's start */
	uint64_t unit_begin, unit_end; /* whole tiles, rows' blocks or bytes */
	const unsigned char *sources[SOURCES_OF_PART];
};
struct source_range {
	uint64_t offset, byte_count; /* in the file */
	const unsigned char **source; /* where the part wants to know it lies */
	uint32_t file_index;
};
/* The working memory of one read. */
struct window {
	struct window *next; /* in the reader's list of free ones */
	unsigned char *bytes; /* the pool's gathered_bytes, then one unit */
	uint64_t used;
	uint32_t part_count, range_count;
	uint32_t copy_index;
	struct part parts[WINDOW_PARTS];
	struct source_range ranges[WINDOW_PARTS * SOURCES_OF_PART];
};
/* The windows no read uses now. */
struct window_pool {
	pthread_mutex_t lock;
	struct window *free;
	size_t gathered_bytes; /* what a window reads, SNAPSHOT_WINDOW_BYTES at least */
	size_t window_bytes; /* with a unit behind it */
};
/* What is left to learn of an extent's digest. */
struct extent_learning {
	_Atomic uint64_t sum; /* of the blocks delivered */
	_Atomic uint64_t blocks_left;
};
struct learning {
	struct pack_extent *extents; /* the open pack's */
	struct extent_learning *left;
	_Atomic uint64_t *delivered; /* a bit for every block of the pack */
	uint32_t extent_count;
};
struct storage_reader {
	struct storage_parts original[STORAGE_MAXIMUM_COPIES];
	const struct snapshot_pack *pack;
	/* [copy][file], the first opened_count of them; below 0: the file lies at copy 0's place alone */
	int *descriptors;
	bool *is_direct;
	uint32_t opened_count, copy_count;
	struct storage_reader *flat; /* copies 1..: a direct reader, or NULL */
	struct storage_description flat_description;
	struct window_pool *pool;
	struct learning *learning; /* NULL: nothing to learn */
};

static const struct snapshot_pack *pack_in_use;
static const char *folder_in_use;

void storage_snapshot_use(const struct snapshot_pack *pack,
			  const char *folder_path)
{
	pack_in_use = pack;
	folder_in_use = pack == NULL ? NULL : folder_path;
}

const struct snapshot_pack *storage_snapshot_in_use(void)
{
	return pack_in_use;
}

const char *storage_snapshot_folder(void)
{
	return folder_in_use;
}

bool storage_snapshot_is(const char *path)
{
	return path != NULL && folder_in_use != NULL &&
	       strcmp(path, folder_in_use) == 0;
}

/* What a segment is made of as a whole, a tile, a block of rows or a byte: its bytes in the pack and in the file. */
struct unit_size {
	uint64_t stored, source;
};

static struct unit_size unit_size_of(const struct snapshot_segment *segment)
{
	uint64_t both = 1;
	switch (segment->kind) {
	case SNAPSHOT_E2M1_CODES:
		both = checkpoint_e2m1_codes_tile_bytes(segment->input_size);
		break;
	case SNAPSHOT_E2M1_SCALES:
		both = checkpoint_e2m1_scales_tile_bytes(segment->input_size);
		break;
	case SNAPSHOT_E4M3_CODES:
		both = checkpoint_e4m3_codes_tile_bytes(segment->input_size);
		break;
	case SNAPSHOT_TABLE_ROWS:
		both = PACK_BLOCK_BYTES;
		break;
	case SNAPSHOT_SCALED_FLOATS:
		both = FLOATS_PER_UNIT * sizeof(float);
		break;
	case SNAPSHOT_FITQ2_TILES:
		/* a row of cells: its bytes lie all over the matrix's */
		both = exl3_tiles_bytes(segment->input_size, EXL3_TRANSFORM,
					exl3_tile_words(EXL3_CODEBOOK_FITQ2,
							segment->stored_width));
		break;
	case SNAPSHOT_SIGN_BITS:
		return (struct unit_size){ SIGNS_PER_UNIT * sizeof(uint16_t),
					   sizeof(uint32_t) };
	case SNAPSHOT_BYTE_ROWS:
		return (struct unit_size){ (uint64_t)segment->input_size *
						   sizeof(uint16_t),
					   segment->input_size };
	case SNAPSHOT_FILE_BYTES:
	case SNAPSHOT_FILE_SCALES:
	case SNAPSHOT_MEMORY_BYTES:
		break;
	}
	return (struct unit_size){ both, both };
}

static struct window *window_take(struct window_pool *pool, uint32_t copy_index)
{
	(void)pthread_mutex_lock(&pool->lock);
	struct window *window = pool->free;
	if (window != NULL)
		pool->free = window->next;
	(void)pthread_mutex_unlock(&pool->lock);
	if (window == NULL) {
		window = FAULT_POINT(snapshot_window) ?
				 NULL :
				 calloc(1, sizeof(*window));
		if (window == NULL)
			return NULL;
		window->bytes = mmap(NULL, pool->window_bytes,
				     PROT_READ | PROT_WRITE,
				     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (window->bytes == MAP_FAILED) {
			free(window);
			return NULL;
		}
		(void)madvise(window->bytes, pool->window_bytes, MADV_HUGEPAGE);
	}
	window->used = 0;
	window->part_count = 0;
	window->range_count = 0;
	window->copy_index = copy_index;
	return window;
}

static void window_give(struct window_pool *pool, struct window *window)
{
	(void)pthread_mutex_lock(&pool->lock);
	window->next = pool->free;
	pool->free = window;
	(void)pthread_mutex_unlock(&pool->lock);
}

static int range_order(const void *first, const void *second)
{
	const struct source_range *const a = first, *const b = second;
	return a->file_index != b->file_index ?
		       (a->file_index < b->file_index ? -1 : 1) :
		       (a->offset > b->offset) - (a->offset < b->offset);
}

/* Of the file at place copy * files + file. */
static const char *file_path(const struct snapshot_pack *pack, uint32_t place)
{
	const uint32_t file_count = pack->folder.file_count;
	return place < file_count ? pack->folder.files[place].path :
				    pack->locations[place - file_count].path;
}

/* Start with the conventional pair. Change it only for a strictly smaller maximum per drive. */
struct storage_roles storage_snapshot_roles(const struct snapshot_work *work,
					    uint32_t copies)
{
	struct storage_roles best = { 0 };
	if (work == NULL || copies <= 1 || copies > STORAGE_MAXIMUM_COPIES)
		return best;
	uint64_t least = UINT64_MAX;
	for (uint32_t host = 0; host < copies; host++)
		for (uint32_t last = copies; last > 0; last--) {
			uint32_t cards = last - 1u;
			if (host == cards)
				continue;
			uint64_t peak = 0;
			for (uint32_t drive = 0; drive < SNAPSHOT_DRIVES_MOST;
			     drive++) {
				uint64_t weights = work->cards[cards][drive],
					 tables = work->host[host][drive];
				uint64_t total = weights > UINT64_MAX - tables ?
							 UINT64_MAX :
							 weights + tables;
				if (total > peak)
					peak = total;
			}
			if (peak < least) {
				least = peak;
				best = (struct storage_roles){ .host = host,
							       .cards = cards };
			}
		}
	return best;
}

struct drive_lookup {
	uint64_t device[SNAPSHOT_DRIVES_MOST], physical[SNAPSHOT_DRIVES_MOST];
	uint32_t count;
};
static uint32_t drive_of(struct drive_lookup *lookup,
			 const struct snapshot_pack *pack, uint32_t copy,
			 uint32_t file)
{
	uint32_t count = pack->folder.file_count;
	uint32_t place = copy * count + file;
	if (file_path(pack, place) == NULL)
		place = file;
	uint64_t device = place < count ? pack->folder.files[file].device :
					  pack->locations[place - count].device;
	uint32_t index = 0;
	while (index < lookup->count && lookup->device[index] != device)
		index++;
	if (index == lookup->count) {
		if (index >= SNAPSHOT_DRIVES_MOST ||
		    local_device_identity(file_path(pack, place),
					  &lookup->physical[index]) !=
			    STATUS_OK)
			return SNAPSHOT_DRIVES_MOST;
		lookup->device[index] = device;
		lookup->count++;
	}
	uint32_t first = 0;
	while (first < index &&
	       lookup->physical[first] != lookup->physical[index])
		first++;
	return first;
}

/* The original pack supplies the rows and some weights. Shards without another location still
 * come from their original drive. Count their bytes there even when a different copy was selected. */
void storage_snapshot_balance(struct snapshot_pack *pack,
			      const struct pack_record *original)
{
	if (pack == NULL || pack->copy_count <= 1 ||
	    pack->copy_count > STORAGE_MAXIMUM_COPIES ||
	    pack->table_source.file_byte_count == 0 || original == NULL ||
	    pack->folder.file_count == 0)
		return;
	struct storage_parts layout;
	if (!storage_parts_layout(original, &layout) || layout.count == 0)
		return;
	layout.held = STORAGE_ENGRAMS;
	uint64_t host = 0, weights = 0;
	for (uint32_t index = 0; index < pack->segment_count; index++) {
		const struct snapshot_segment *segment = &pack->segments[index];
		if (segment->kind != SNAPSHOT_FILE_BYTES ||
		    segment->file_index != 0)
			continue;
		if (storage_parts_cover(&layout, segment->file_offset,
					segment->byte_count))
			host += segment->byte_count;
		else
			weights += segment->byte_count;
	}
	if (host == 0)
		return;
	struct snapshot_work work = { 0 };
	struct drive_lookup drives = { 0 };
	uint32_t base = drive_of(&drives, pack, 0, 0);
	if (base == SNAPSHOT_DRIVES_MOST)
		return;
	for (uint32_t copy = 0; copy < pack->copy_count; copy++) {
		uint32_t drive = drive_of(&drives, pack, copy, 0);
		if (drive == SNAPSHOT_DRIVES_MOST)
			return;
		struct storage_parts parts = { 0 };
		const char *path =
			file_path(pack, copy * pack->folder.file_count);
		if (copy != 0 && path != NULL) {
			int descriptor =
				open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
			if (descriptor < 0)
				return;
			bool good = storage_parts_read(descriptor, &parts);
			(void)close(descriptor);
			if (!good)
				return;
		}
		work.host[copy][parts.held == STORAGE_WEIGHTS ? base : drive] =
			host;
		work.cards[copy][parts.held == STORAGE_ENGRAMS ? base : drive] =
			weights;
		for (uint32_t file = 1; file < pack->folder.file_count;
		     file++) {
			drive = drive_of(&drives, pack, copy, file);
			if (drive == SNAPSHOT_DRIVES_MOST ||
			    pack->folder.files[file].byte_count >
				    UINT64_MAX - work.cards[copy][drive])
				return;
			work.cards[copy][drive] +=
				pack->folder.files[file].byte_count;
		}
	}
	pack->preferred = storage_snapshot_roles(&work, pack->copy_count);
}

/* Whole blocks of a file from offset on, of which at least needed bytes exist: a file may end inside its last. */
MUST_CHECK static result_status
blocks_read(const struct storage_reader *reader, uint32_t copy, uint32_t file,
	    uint64_t offset, unsigned char *bytes, uint64_t byte_count,
	    uint64_t needed)
{
	const uint32_t other = copy * reader->pack->folder.file_count + file;
	const bool absent =
		file == 0 &&
		!storage_parts_cover(&reader->original[copy], offset, needed);
	const uint32_t place = reader->descriptors[other] < 0 || absent ? file :
									  other;
	uint64_t delivered = 0;
	TIMER_BEGIN(snapshot_read);
	while (delivered < needed) {
		errno = 0;
		const ssize_t got =
			FAULT_POINT(snapshot_read) ?
				-1 :
				pread(reader->descriptors[place],
				      bytes + delivered,
				      (size_t)(byte_count - delivered),
				      (off_t)(offset + delivered));
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0 || (delivered + (uint64_t)got < needed &&
				 (uint64_t)got % BLOCK_BYTES != 0)) {
			LOG_ERROR("%s: the read of %" PRIu64
				  " bytes at offset %" PRIu64 " failed: %s",
				  file_path(reader->pack, place), needed,
				  offset,
				  got < 0 ? strerror(errno) :
					    "the file ends before them");
			return STATUS_INPUT_OUTPUT_ERROR;
		}
		delivered += (uint64_t)got;
	}
	if (!reader->is_direct[place])
		(void)posix_fadvise(reader->descriptors[place], (off_t)offset,
				    (off_t)byte_count, POSIX_FADV_DONTNEED);
	TIMER_END(snapshot_read);
	COUNTER_ADD(snapshot_read_bytes, byte_count);
	return STATUS_OK;
}

/* Every range of the window from its file, near ones in one read. */
MUST_CHECK static result_status window_read(const struct storage_reader *reader,
					    struct window *window)
{
	uint64_t at = 0;
	if (window->range_count > 1u)
		qsort(window->ranges, window->range_count,
		      sizeof(*window->ranges), range_order);
	for (uint32_t first = 0; first < window->range_count;) {
		const struct source_range *const range = &window->ranges[first];
		const uint64_t begin =
			range->offset / BLOCK_BYTES * BLOCK_BYTES;
		uint64_t end = range->offset + range->byte_count;
		uint32_t next = first + 1u;
		for (; next < window->range_count; next++) {
			const struct source_range *const other =
				&window->ranges[next];
			if (other->file_index != range->file_index ||
			    other->offset > end + GAP_BYTES)
				break;
			const uint64_t other_end =
				other->offset + other->byte_count;
			end = other_end > end ? other_end : end;
		}
		const uint64_t byte_count =
			size_round_up(end - begin, BLOCK_BYTES);
		const result_status status = blocks_read(
			reader, window->copy_index, range->file_index, begin,
			window->bytes + at, byte_count, end - begin);
		if (status != STATUS_OK)
			return status;
		for (; first < next; first++)
			*window->ranges[first].source =
				window->bytes + at +
				(window->ranges[first].offset - begin);
		at += byte_count;
	}
	return STATUS_OK;
}

/* The rows of one block of a table, and the zeros behind them. */
static void rows_lay_out(const struct snapshot_table *table,
			 const unsigned char *values,
			 const unsigned char *scales, uint64_t row_count,
			 unsigned char *block)
{
	unsigned char *to = block;
	for (uint64_t row = 0; row < row_count; row++) {
		memcpy(to, values + row * table->value_bytes,
		       table->value_bytes);
		to += table->value_bytes;
		if (scales != NULL)
			memcpy(to, scales + row * table->scale_bytes,
			       table->scale_bytes);
		to += table->scale_bytes;
	}
	memset(to, 0, (size_t)(block + PACK_BLOCK_BYTES - to));
}

static uint32_t rows_per_block(const struct snapshot_table *table)
{
	return PACK_BLOCK_BYTES / (table->value_bytes + table->scale_bytes);
}

static void signs_lay_out(unsigned char *to, const unsigned char *from)
{
	uint32_t bits = 0;
	memcpy(&bits, from, sizeof(bits));
	for (uint32_t index = 0; index < SIGNS_PER_UNIT; index++) {
		const uint16_t sign =
			(uint16_t)(FLOAT16_ONE | (bits >> index & 1u)
							 << FLOAT16_SIGN_SHIFT);
		memcpy(to + index * sizeof(sign), &sign, sizeof(sign));
	}
}

static bool floats_lay_out(unsigned char *to, const unsigned char *from,
			   float factor)
{
	bool is_whole = true;
	for (uint32_t index = 0; index < FLOATS_PER_UNIT; index++) {
		float value;
		memcpy(&value, from + index * sizeof(value), sizeof(value));
		value *= factor;
		is_whole &= isfinite(value);
		memcpy(to + index * sizeof(value), &value, sizeof(value));
	}
	return is_whole;
}

/* Row `row` of a segment of rows of bytes, from its bytes. */
static void byte_row_lay_out(const struct snapshot_pack *pack,
			     const struct snapshot_segment *segment,
			     uint64_t row, const unsigned char *from,
			     unsigned char *to)
{
	const float *const scales =
		(const void *)(pack->memory + segment->memory_offset);
	const uint64_t rows =
		segment->byte_count / (segment->input_size * sizeof(uint16_t));
	void *const halves = to;
	fitq2_row_from_bytes(from, segment->input_size, scales[row],
			     segment->is_turned ? scales + rows : NULL, halves);
}

static struct fitq2_file_matrix
file_matrix_of(const struct snapshot_segment *segment)
{
	return (struct fitq2_file_matrix){ segment->stored_width,
					   segment->row_bytes };
}

/* Units [first, first + count) of a segment in its file. plain8's rows of cells lie one behind the other; those of a
 * trellis code lie all over the matrix, and each read of some takes it whole, however large it is. */
struct source_span {
	uint64_t offset, byte_count;
};
static bool cells_lie_together(const struct snapshot_segment *segment)
{
	return segment->stored_width == EXL3_FITQ2_PLAIN8;
}
static struct source_span source_span_of(const struct snapshot_segment *segment,
					 struct unit_size size, uint64_t first,
					 uint64_t count)
{
	if (segment->kind != SNAPSHOT_FITQ2_TILES)
		return (struct source_span){ segment->file_offset +
						     first * size.source,
					     count * size.source };
	const struct fitq2_file_matrix matrix = file_matrix_of(segment);
	const bool is_part = cells_lie_together(segment);
	const uint64_t cells = is_part ? count :
					 segment->byte_count / size.stored;
	return (struct source_span){
		segment->file_offset +
			(is_part ? first * EXL3_TRANSFORM * matrix.row_bytes :
				   0u),
		fitq2_file_span(&matrix, (uint32_t)(cells * EXL3_TRANSFORM),
				segment->input_size)
	};
}

/* One whole unit of a part, its number counted from the part's first. */
static bool unit_lay_out(const struct snapshot_pack *pack,
			 const struct part *part, uint64_t unit,
			 struct unit_size size, unsigned char *to)
{
	const struct snapshot_segment *const segment = part->segment;
	const unsigned char *const from = part->sources[0] + unit * size.source;
	switch (segment->kind) {
	case SNAPSHOT_E2M1_CODES:
		checkpoint_e2m1_codes_tile(to, from, segment->input_size);
		return true;
	case SNAPSHOT_E2M1_SCALES:
		return checkpoint_e2m1_scales_tile(to, from,
						   segment->input_size);
	case SNAPSHOT_E4M3_CODES:
		return checkpoint_e4m3_codes_tile(to, from,
						  segment->input_size);
	case SNAPSHOT_SIGN_BITS:
		signs_lay_out(to, from);
		return true;
	case SNAPSHOT_SCALED_FLOATS:
		return floats_lay_out(to, from, segment->factor);
	case SNAPSHOT_BYTE_ROWS:
		byte_row_lay_out(pack, segment,
				 part->unit_begin / size.stored + unit, from,
				 to);
		return true;
	case SNAPSHOT_FITQ2_TILES: {
		const struct fitq2_file_matrix matrix = file_matrix_of(segment);
		fitq2_cells_from_file(
			&matrix, part->sources[0],
			(uint32_t)(unit +
				   (cells_lie_together(segment) ?
					    0u :
					    part->unit_begin / size.stored)),
			segment->input_size / EXL3_TRANSFORM, to);
		return true;
	}
	case SNAPSHOT_FILE_BYTES:
	case SNAPSHOT_FILE_SCALES:
	case SNAPSHOT_MEMORY_BYTES:
	case SNAPSHOT_TABLE_ROWS:
		break;
	}
	const struct snapshot_table *const table =
		&pack->tables[segment->file_index];
	const uint32_t rows = rows_per_block(table);
	const uint64_t first = (part->unit_begin / size.stored + unit) * rows;
	const uint64_t left = table->row_count - first;
	rows_lay_out(table, part->sources[0] + unit * rows * table->value_bytes,
		     part->sources[1] + unit * rows * table->scale_bytes,
		     left < rows ? left : rows, to);
	return true;
}

MUST_CHECK static result_status
part_lay_out(const struct storage_reader *reader, const struct window *window,
	     const struct part *part)
{
	const struct unit_size size = unit_size_of(part->segment);
	if (size.stored == 1u) {
		const size_t byte_count = (size_t)(part->end - part->begin);
		memcpy(part->destination, part->sources[0], byte_count);
		return part->segment->kind == SNAPSHOT_FILE_SCALES &&
				       memchr(part->sources[0],
					      SCALE_NOT_A_NUMBER,
					      byte_count) != NULL ?
			       STATUS_CORRUPT_PACK :
			       STATUS_OK;
	}
	unsigned char *const apart =
		window->bytes + reader->pool->gathered_bytes;
	bool is_whole = true;
	for (uint64_t at = part->unit_begin; at < part->unit_end;
	     at += size.stored) {
		const uint64_t begin = at > part->begin ? at : part->begin;
		const uint64_t end = at + size.stored < part->end ?
					     at + size.stored :
					     part->end;
		unsigned char *const to =
			part->destination + (begin - part->begin);
		/* a row of bytes is stored as 16-bit values: not at an odd address */
		const bool is_direct = end - begin == size.stored &&
				       (uintptr_t)to % sizeof(uint16_t) == 0;
		is_whole = unit_lay_out(reader->pack, part,
					(at - part->unit_begin) / size.stored,
					size, is_direct ? to : apart) &&
			   is_whole;
		if (!is_direct)
			memcpy(to, apart + (begin - at), (size_t)(end - begin));
	}
	return is_whole ? STATUS_OK : STATUS_CORRUPT_PACK;
}

/* Reads and lays out what the window gathered, and empties it. */
MUST_CHECK static result_status
window_deliver(const struct storage_reader *reader, struct window *window)
{
	result_status status = window_read(reader, window);
	TIMER_BEGIN(snapshot_layout);
	for (uint32_t part = 0;
	     status == STATUS_OK && part < window->part_count; part++) {
		status = part_lay_out(reader, window, &window->parts[part]);
		if (status != STATUS_OK)
			LOG_ERROR("a weight or a scale that is no number, at "
				  "byte %" PRIu64 " of the snapshot's pack",
				  window->parts[part].segment->byte_offset);
	}
	TIMER_END(snapshot_layout);
	window->used = 0;
	window->part_count = 0;
	window->range_count = 0;
	return status;
}

/* What a read of these bytes adds to the window's: the halves of a matrix kept by bands lie in one range. */
static uint64_t range_bytes(const struct window *window, uint32_t file_index,
			    uint64_t offset, uint64_t byte_count)
{
	uint64_t most = 0;
	for (uint32_t index = 0; index < window->range_count; index++) {
		const struct source_range *const range = &window->ranges[index];
		const uint64_t range_end = range->offset + range->byte_count;
		const uint64_t end = offset + byte_count;
		const uint64_t first = range->offset > offset ? range->offset :
								offset;
		const uint64_t behind = range_end < end ? range_end : end;
		if (range->file_index == file_index && first < behind &&
		    behind - first > most)
			most = behind - first;
	}
	return byte_count - most + RANGE_EXTRA_BYTES;
}

static void range_add(struct window *window, const unsigned char **source,
		      uint32_t file_index, uint64_t offset, uint64_t byte_count)
{
	window->used += range_bytes(window, file_index, offset, byte_count);
	window->ranges[window->range_count++] =
		(struct source_range){ .offset = offset,
				       .byte_count = byte_count,
				       .source = source,
				       .file_index = file_index };
}

/* The bytes [begin, end) of a segment, in as many windows as they need. */
MUST_CHECK static result_status
segment_read(const struct storage_reader *reader, struct window *window,
	     const struct snapshot_segment *segment, uint64_t begin,
	     uint64_t end, unsigned char *destination)
{
	const struct snapshot_pack *const pack = reader->pack;
	const struct unit_size size = unit_size_of(segment);
	if (segment->kind == SNAPSHOT_MEMORY_BYTES) {
		memcpy(destination, pack->memory + segment->file_offset + begin,
		       (size_t)(end - begin));
		return STATUS_OK;
	}
	while (begin < end) {
		const uint64_t unit_begin = begin / size.stored * size.stored;
		const uint64_t most =
			unit_begin + PART_BYTES / size.source * size.stored;
		const uint64_t part_end = end < most ? end : most;
		const uint64_t unit_end = size_round_up(part_end, size.stored);
		const struct source_span source =
			source_span_of(segment, size, unit_begin / size.stored,
				       (unit_end - unit_begin) / size.stored);
		const uint64_t more =
			segment->kind == SNAPSHOT_TABLE_ROWS ?
				source.byte_count + RANGE_EXTRA_BYTES :
				range_bytes(window, segment->file_index,
					    source.offset, source.byte_count);
		if (window->part_count == WINDOW_PARTS ||
		    window->used + more + RANGE_EXTRA_BYTES >
			    reader->pool->gathered_bytes) {
			const result_status status =
				window_deliver(reader, window);
			if (status != STATUS_OK)
				return status;
		}
		/* no part of a segment is larger than the window (reader_open) */
		if (source.byte_count + RANGE_EXTRA_BYTES >
		    reader->pool->gathered_bytes)
			return STATUS_UNSUPPORTED;
		struct part *const part = &window->parts[window->part_count++];
		*part = (struct part){ .segment = segment,
				       .destination = destination,
				       .begin = begin,
				       .end = part_end,
				       .unit_begin = unit_begin,
				       .unit_end = unit_end };
		if (segment->kind == SNAPSHOT_TABLE_ROWS) {
			const struct snapshot_table *const table =
				&pack->tables[segment->file_index];
			const uint32_t rows = rows_per_block(table);
			const uint64_t first = unit_begin / size.stored * rows;
			const uint64_t behind = unit_end / size.stored * rows;
			const uint64_t count = (behind < table->row_count ?
							behind :
							table->row_count) -
					       first;
			range_add(window, &part->sources[0], table->values_file,
				  table->values_offset +
					  first * table->value_bytes,
				  count * table->value_bytes);
			range_add(window, &part->sources[1], table->scales_file,
				  table->scales_offset +
					  first * table->scale_bytes,
				  count * table->scale_bytes);
		} else {
			range_add(window, &part->sources[0],
				  segment->file_index, source.offset,
				  source.byte_count);
		}
		destination += part_end - begin;
		begin = part_end;
	}
	return STATUS_OK;
}

/* The share of the digests of the blocks [first, end) of one extent, at bytes, that no read has delivered before. */
static void blocks_learn(struct learning *learning, uint32_t extent_index,
			 uint64_t first, uint64_t end,
			 const unsigned char *bytes)
{
	struct pack_extent *const extent = &learning->extents[extent_index];
	struct extent_learning *const left = &learning->left[extent_index];
	const uint64_t extent_first = extent->byte_offset / BLOCK_BYTES;
	uint64_t sum = 0, count = 0;
	for (uint64_t block = first; block < end;) {
		const uint64_t word = block / WORD_BITS;
		const uint64_t word_end = (word + 1u) * WORD_BITS;
		const uint64_t stop = end < word_end ? end : word_end;
		const uint64_t mask = UINT64_MAX >> (word_end - stop) &
				      UINT64_MAX << block % WORD_BITS;
		uint64_t fresh = mask & ~atomic_fetch_or_explicit(
						&learning->delivered[word],
						mask, memory_order_relaxed);
		count += (uint64_t)__builtin_popcountll(fresh);
		while (fresh != 0) {
			const uint32_t skipped =
				(uint32_t)__builtin_ctzll(fresh);
			const uint64_t rest = ~(fresh >> skipped);
			const uint32_t run =
				rest == 0 ? WORD_BITS :
					    (uint32_t)__builtin_ctzll(rest);
			const uint64_t at = word * WORD_BITS + skipped;
			sum += pack_digest_of_piece(
				bytes + (at - first) * BLOCK_BYTES,
				run * BLOCK_BYTES,
				(at - extent_first) *
					(BLOCK_BYTES / PACK_DIGEST_WORD_BYTES));
			fresh &= ~(UINT64_MAX >> (WORD_BITS - run) << skipped);
		}
		block = stop;
	}
	atomic_fetch_add_explicit(&left->sum, sum, memory_order_relaxed);
	/* whoever delivers the last block has every other's share before it */
	if (count != 0 &&
	    atomic_fetch_sub_explicit(&left->blocks_left, count,
				      memory_order_acq_rel) == count)
		extent->digest =
			atomic_load_explicit(&left->sum, memory_order_relaxed);
}

/* What whole blocks of the pack, just delivered, say of their extents' digests. */
static void read_learn(struct learning *learning, uint64_t byte_offset,
		       const unsigned char *bytes, uint64_t byte_count)
{
	const uint64_t read_end = byte_offset + byte_count;
	uint32_t low = 0, high = learning->extent_count;
	if ((byte_offset | byte_count) % BLOCK_BYTES != 0)
		return;
	while (low < high) {
		const uint32_t middle = low + ((high - low) >> 1u);
		const struct pack_extent *const extent =
			&learning->extents[middle];
		if (extent->byte_offset + extent->byte_count <= byte_offset)
			low = middle + 1u;
		else
			high = middle;
	}
	for (uint32_t index = low; index < learning->extent_count; index++) {
		const struct pack_extent *const extent =
			&learning->extents[index];
		const uint64_t extent_end =
			extent->byte_offset + extent->byte_count;
		const uint64_t begin = byte_offset > extent->byte_offset ?
					       byte_offset :
					       extent->byte_offset;
		const uint64_t end = read_end < extent_end ? read_end :
							     extent_end;
		if (extent->byte_offset >= read_end)
			break;
		if (atomic_load_explicit(&learning->left[index].blocks_left,
					 memory_order_relaxed) != 0)
			blocks_learn(learning, index, begin / BLOCK_BYTES,
				     end / BLOCK_BYTES,
				     bytes + (begin - byte_offset));
	}
}

static void learning_free(struct learning *learning)
{
	if (learning != NULL) {
		free(learning->left);
		free(learning->delivered);
		free(learning);
	}
}

result_status storage_snapshot_learn(struct storage_reader *reader,
				     struct pack_record *pack)
{
	struct pack_extent *const extents = pack_extents_to_learn(pack);
	if (reader == NULL || pack == NULL || reader->learning != NULL)
		return STATUS_INVALID_ARGUMENT;
	if (extents == NULL)
		return STATUS_OK;
	const uint32_t extent_count = pack_header_of(pack)->extent_count;
	struct learning *const learning = FAULT_POINT(snapshot_memory) ?
						  NULL :
						  calloc(1, sizeof(*learning));
	if (learning == NULL)
		return STATUS_OUT_OF_MEMORY;
	learning->extents = extents;
	learning->extent_count = extent_count;
	learning->left = calloc(extent_count, sizeof(*learning->left));
	learning->delivered = calloc(
		(size_t)(reader->pack->byte_count / BLOCK_BYTES / WORD_BITS +
			 1u),
		sizeof(*learning->delivered));
	if (learning->left == NULL || learning->delivered == NULL) {
		learning_free(learning);
		return STATUS_OUT_OF_MEMORY;
	}
	for (uint32_t extent = 0; extent < extent_count; extent++)
		atomic_init(&learning->left[extent].blocks_left,
			    extents[extent].digest != 0 ?
				    0 :
				    extents[extent].byte_count / BLOCK_BYTES);
	reader->learning = learning;
	return STATUS_OK;
}

MUST_CHECK static result_status
snapshot_read(const struct storage_reader *reader, uint32_t copy_index,
	      uint64_t byte_offset, void *destination, uint64_t byte_count)
{
	if (reader != NULL && copy_index != 0 && reader->flat != NULL)
		return storage_direct.reader_read(reader->flat, copy_index - 1u,
						  byte_offset, destination,
						  byte_count);
	if (reader == NULL || destination == NULL ||
	    copy_index >= reader->copy_count || byte_count == 0 ||
	    byte_offset > reader->pack->byte_count ||
	    byte_count > reader->pack->byte_count - byte_offset)
		return STATUS_INVALID_ARGUMENT;
	const struct snapshot_pack *const pack = reader->pack;
	/* a converted copy states the digests this copy's tables lack */
	if (reader->flat != NULL &&
	    byte_offset + byte_count <= pack->segments[0].byte_count)
		return storage_direct.reader_read(reader->flat, 0, byte_offset,
						  destination, byte_count);
	struct window *const window = window_take(reader->pool, copy_index);
	if (window == NULL)
		return STATUS_OUT_OF_MEMORY;
	uint32_t low = 0, high = pack->segment_count;
	while (low < high) {
		const uint32_t middle = low + ((high - low) >> 1u);
		const struct snapshot_segment *const segment =
			&pack->segments[middle];
		if (segment->byte_offset + segment->byte_count <= byte_offset)
			low = middle + 1u;
		else
			high = middle;
	}
	unsigned char *const bytes = destination;
	const uint64_t wanted_end = byte_offset + byte_count;
	uint64_t filled_to = byte_offset;
	result_status status = STATUS_OK;
	for (uint32_t index = low;
	     status == STATUS_OK && index < pack->segment_count; index++) {
		const struct snapshot_segment *const segment =
			&pack->segments[index];
		const uint64_t segment_end =
			segment->byte_offset + segment->byte_count;
		if (segment->byte_offset >= wanted_end)
			break;
		const uint64_t begin = byte_offset > segment->byte_offset ?
					       byte_offset :
					       segment->byte_offset;
		const uint64_t end = wanted_end < segment_end ? wanted_end :
								segment_end;
		memset(bytes + (filled_to - byte_offset), 0,
		       (size_t)(begin - filled_to));
		status = segment_read(reader, window, segment,
				      begin - segment->byte_offset,
				      end - segment->byte_offset,
				      bytes + (begin - byte_offset));
		filled_to = end;
	}
	if (status == STATUS_OK)
		status = window_deliver(reader, window);
	if (status == STATUS_OK)
		memset(bytes + (filled_to - byte_offset), 0,
		       (size_t)(wanted_end - filled_to));
	if (status == STATUS_OK && reader->learning != NULL)
		read_learn(reader->learning, byte_offset, bytes, byte_count);
	window_give(reader->pool, window);
	return status;
}

static void snapshot_close(struct storage_reader *reader)
{
	if (reader == NULL)
		return;
	struct window_pool *const pool = reader->pool;
	while (pool != NULL && pool->free != NULL) {
		struct window *const window = pool->free;
		pool->free = window->next;
		(void)munmap(window->bytes, pool->window_bytes);
		free(window);
	}
	if (pool != NULL)
		(void)pthread_mutex_destroy(&pool->lock);
	free(pool);
	learning_free(reader->learning);
	for (uint32_t file = 0; file < reader->opened_count; file++)
		if (reader->descriptors[file] >= 0)
			(void)close(reader->descriptors[file]);
	storage_direct.reader_close(reader->flat);
	free(reader->descriptors);
	free(reader->is_direct);
	free(reader);
}

/* The file at place copy * files + file for direct reads, or for buffered ones where its file system has no direct
 * ones; the one whose header was read, or that was given as its copy. */
MUST_CHECK static result_status file_open(struct storage_reader *reader,
					  uint32_t place)
{
	const struct snapshot_pack *const pack = reader->pack;
	const uint32_t file_count = pack->folder.file_count;
	const struct safetensors_file *const file =
		&pack->folder.files[place % file_count];
	const struct snapshot_location *const other =
		place < file_count ? NULL :
				     &pack->locations[place - file_count];
	const char *const path = other == NULL ? file->path : other->path;
	struct stat status;
	reader->descriptors[place] = -1;
	reader->opened_count = place + 1u;
	if (path == NULL)
		return STATUS_OK;
	int descriptor = FAULT_POINT(snapshot_open) ?
				 -1 :
				 open(path, O_RDONLY | O_DIRECT | O_CLOEXEC |
						    O_NONBLOCK);
	reader->is_direct[place] = descriptor >= 0;
	if (descriptor < 0)
		descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	reader->descriptors[place] = descriptor;
	if (descriptor >= 0 && place % file_count == 0 &&
	    !storage_parts_read(descriptor,
				&reader->original[place / file_count]))
		return STATUS_CORRUPT_PACK;
	if (descriptor < 0 || fstat(descriptor, &status) != 0 ||
	    status.st_dev != (other == NULL ? file->device : other->device) ||
	    status.st_ino != (other == NULL ? file->inode : other->inode) ||
	    (uint64_t)status.st_size != file->byte_count) {
		LOG_ERROR("%s is gone or changed since its header was read",
			  path);
		return STATUS_INPUT_OUTPUT_ERROR;
	}
	return storage_drive_read_bound_milliseconds(
		       (uint32_t)major(status.st_dev),
		       (uint32_t)minor(status.st_dev)) >
			       STORAGE_READ_LIMIT_SECONDS *
				       MILLISECONDS_PER_SECOND ?
		       STATUS_UNSUPPORTED :
		       STATUS_OK;
}

MUST_CHECK static result_status
snapshot_open(const char *const *copy_paths, uint32_t copy_count,
	      struct storage_reader **reader_out)
{
	const struct snapshot_pack *const pack = pack_in_use;
	if (copy_paths == NULL || copy_count == 0 ||
	    copy_count > STORAGE_MAXIMUM_COPIES || reader_out == NULL ||
	    pack == NULL || !storage_snapshot_is(copy_paths[0]) ||
	    (copy_count > 1u && pack->copy_count > 1u))
		return STATUS_INVALID_ARGUMENT;
	struct storage_reader *const reader =
		FAULT_POINT(snapshot_memory) ? NULL :
					       calloc(1, sizeof(*reader));
	if (reader == NULL)
		return STATUS_OUT_OF_MEMORY;
	result_status status = STATUS_OK;
	reader->pack = pack;
	reader->copy_count = pack->copy_count > 1u ? pack->copy_count : 1u;
	const uint32_t place_count =
		reader->copy_count * pack->folder.file_count;
	reader->pool = calloc(1, sizeof(*reader->pool));
	if (reader->pool == NULL ||
	    pthread_mutex_init(&reader->pool->lock, NULL) != 0) {
		free(reader->pool);
		free(reader);
		return STATUS_OUT_OF_MEMORY;
	}
	reader->descriptors = calloc(place_count, sizeof(*reader->descriptors));
	reader->is_direct = calloc(place_count, sizeof(*reader->is_direct));
	if (reader->descriptors == NULL || reader->is_direct == NULL) {
		snapshot_close(reader);
		return STATUS_OUT_OF_MEMORY;
	}
	for (uint32_t place = 0; status == STATUS_OK && place < place_count;
	     place++)
		status = file_open(reader, place);
	/* a window, no smaller than a part's largest source with what is read beside it, and behind it the largest
	 * unit: one that a read wants only a part of is laid out there */
	uint64_t unit_most = PACK_BLOCK_BYTES, source_most = 0;
	for (uint32_t index = 0; index < pack->segment_count; index++) {
		const struct snapshot_segment *const segment =
			&pack->segments[index];
		const struct unit_size size = unit_size_of(segment);
		unit_most = size.stored > unit_most ? size.stored : unit_most;
		unit_most = size.source > unit_most ? size.source : unit_most;
		if (segment->kind == SNAPSHOT_FITQ2_TILES && size.source != 0) {
			const uint64_t units = segment->byte_count /
					       size.stored,
				       most = PART_BYTES / size.source + 1u,
				       bytes = source_span_of(segment, size, 0,
							      units < most ?
								      units :
								      most)
						       .byte_count;
			source_most = bytes > source_most ? bytes : source_most;
		}
	}
	reader->pool->gathered_bytes = SNAPSHOT_WINDOW_BYTES;
	if (source_most + ALONE_EXTRA_BYTES > SNAPSHOT_WINDOW_BYTES)
		reader->pool->gathered_bytes = size_round_up(
			source_most + ALONE_EXTRA_BYTES, BLOCK_BYTES);
	reader->pool->window_bytes = reader->pool->gathered_bytes + unit_most;
	if (status == STATUS_OK && unit_most > PART_BYTES)
		status = STATUS_UNSUPPORTED;
	if (status == STATUS_OK && copy_count > 1u) {
		status = storage_direct.reader_open(
			copy_paths + 1, copy_count - 1u, &reader->flat);
		if (status == STATUS_OK)
			status = storage_direct.reader_describe(
				reader->flat, &reader->flat_description);
		if (status == STATUS_OK &&
		    (reader->flat_description.byte_count != pack->byte_count ||
		     PACK_BLOCK_BYTES % reader->flat_description
						.block_alignment_bytes !=
			     0))
			status = STATUS_CORRUPT_PACK;
	}
	if (status != STATUS_OK) {
		snapshot_close(reader);
		return status;
	}
	*reader_out = reader;
	return STATUS_OK;
}

MUST_CHECK static result_status
snapshot_describe(const struct storage_reader *reader,
		  struct storage_description *description_out)
{
	if (reader == NULL || description_out == NULL)
		return STATUS_INVALID_ARGUMENT;
	*description_out = (struct storage_description){
		.preferred = reader->pack->preferred,
		.byte_count = reader->pack->byte_count,
		.copy_count = reader->copy_count +
			      (reader->flat != NULL ?
				       reader->flat_description.copy_count :
				       0u),
		.block_alignment_bytes = PACK_BLOCK_BYTES,
		.first_device = reader->pack->folder.files[0].device,
		.first_inode = reader->pack->folder.files[0].inode,
		.lacks_digests = reader->flat == NULL
	};
	return STATUS_OK;
}

const struct storage_operations_record storage_snapshot = {
	.name = "safetensors",
	.reader_open = snapshot_open,
	.reader_close = snapshot_close,
	.reader_describe = snapshot_describe,
	.reader_read = snapshot_read
};
