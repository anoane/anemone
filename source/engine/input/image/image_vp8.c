/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* WebP lossy frames (RFC 9649, VP8 key frames in RFC 6386).
 * Only the preceding macroblock row's entropy contexts survive reconstruction.
 * Deferred loop filtering needs the padded YUV planes and one control byte per macroblock. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common/hooks.h"
#include "image_vp8.h"

enum {
	VP8_TAG_BYTES = 3,
	VP8_SIGNATURE_BYTES = 3,
	VP8_HEADER_BYTES = 10,
	VP8_WIDTH_OFFSET = 6,
	VP8_HEIGHT_OFFSET = 8,
	VP8_DIMENSION_MASK = 0x3fff,
	VP8_INTER_FRAME = 1,
	VP8_VERSION_RESERVED = 8,
	VP8_SHOW_FRAME = 16,
	VP8_SIZE_SHIFT = 5,
	VP8_BYTE_BITS = 8,
	VP8_WORD_BITS = 16,
	VP8_SIZE_HIGH = 2,
	VP8_EQUAL = 128,
	VP8_SEGMENTS = 4,
	VP8_PARTITION_BITS = 2,
	VP8_PARTITIONS = 8,
	VP8_QUANTIZER_BITS = 7,
	VP8_LEVEL_BITS = 6,
	VP8_LEVEL_MAX = 63,
	VP8_SHARPNESS_BITS = 3,
	VP8_DELTA_BITS = 4,
	VP8_REFERENCE_DELTAS = 4,
	VP8_MODE_DELTAS = 4,
	VP8_QUANTIZER_MAX = 127,
	VP8_CHROMA_DC_MAX = 132,
	VP8_Y2_AC_NUMERATOR = 31,
	VP8_Y2_AC_DENOMINATOR = 20,
	VP8_Y2_AC_MIN = 8,
	VP8_PIXEL_CENTER = 128,
	VP8_ABOVE = 127,
	VP8_LEFT = 129,
	VP8_PAIR = 2,
	VP8_BLOCK = 4,
	VP8_BLOCK_PIXELS = VP8_BLOCK * VP8_BLOCK,
	VP8_LUMA_SIZE = 16,
	VP8_CHROMA_SIZE = 8,
	VP8_LUMA_BLOCKS = VP8_LUMA_SIZE / VP8_BLOCK,
	VP8_CHROMA_BLOCKS = VP8_CHROMA_SIZE / VP8_BLOCK,
	VP8_RGB_BYTES = 3,
	VP8_CONTEXT_COUNT = VP8_LUMA_BLOCKS + VP8_PAIR * VP8_CHROMA_BLOCKS + 1,
	VP8_Y2_CONTEXT = VP8_CONTEXT_COUNT - 1,
	VP8_SMOOTH_INNER = 128
};
enum vp8_prediction {
	VP8_MEAN,
	VP8_GRADIENT,
	VP8_VERTICAL,
	VP8_HORIZONTAL,
	VP8_DOWN_LEFT,
	VP8_DOWN_RIGHT,
	VP8_VERTICAL_RIGHT,
	VP8_VERTICAL_LEFT,
	VP8_HORIZONTAL_DOWN,
	VP8_HORIZONTAL_UP,
	VP8_SPLIT
};
enum { VP8_LUMA, VP8_CB, VP8_CR, VP8_PLANES };
enum { VP8_LUMA_AC, VP8_WALSH, VP8_CHROMA, VP8_LUMA_FULL, VP8_TRANSFORMS };
enum {
	VP8_BANDS = 8,
	VP8_CONTEXTS = 3,
	VP8_TOKEN_NODES = 11,
	VP8_PROBABILITIES = VP8_TRANSFORMS * VP8_BANDS * VP8_CONTEXTS *
		VP8_TOKEN_NODES,
	VP8_PREDICTION_NODES = VP8_SPLIT - 1
};

struct vp8_range {
	const uint8_t *data;
	size_t bit, limit;
	unsigned range, code;
	bool failed;
};
struct vp8_scale {
	int dc, ac;
};
struct vp8_segment {
	int level;
	struct vp8_scale scale[VP8_TRANSFORMS];
};
struct vp8_header {
	struct vp8_segment segment[VP8_SEGMENTS];
	uint8_t probability[VP8_PROBABILITIES];
	unsigned segment_probability[VP8_SEGMENTS - 1];
	unsigned partitions, skip_probability;
	int sharpness, reference_delta, split_delta;
	bool segment_map, simple, filter, skip_flag;
};
struct vp8_context {
	uint8_t mode[VP8_LUMA_BLOCKS];
	bool residual[VP8_CONTEXT_COUNT];
};
struct vp8_plane {
	uint8_t *data;
	int stride, size;
};
struct vp8_frame {
	int columns, rows;
	struct vp8_header header;
	struct vp8_range control, tokens[VP8_PARTITIONS];
	struct vp8_plane planes[VP8_PLANES];
	struct vp8_context *above;
	uint8_t *filters;
};

/* Fixed numerical data from RFC 6386 sections 11.5, 13.4, 13.5 and 14.1.
 * Mode index is above then left. Token index is transform, frequency band, context, node. */
static const uint8_t vp8_mode_probability[VP8_SPLIT * VP8_SPLIT *
					  VP8_PREDICTION_NODES] = {
	231, 120, 48,  89,  115, 113, 120, 152, 112, 152, 179, 64,  126, 170,
	118, 46,  70,  95,  175, 69,  143, 80,	85,  82,  72,  155, 103, 56,
	58,  10,  171, 218, 189, 17,  13,  152, 144, 71,  10,  38,  171, 213,
	144, 34,  26,  114, 26,	 17,  163, 44,	195, 21,  10,  173, 121, 24,
	80,  195, 26,  62,  44,	 64,  85,  170, 46,  55,  19,  136, 160, 33,
	206, 71,  63,  20,  8,	 114, 114, 208, 12,  9,	  226, 81,  40,	 11,
	96,  182, 84,  29,  16,	 36,  134, 183, 89,  137, 98,  101, 106, 165,
	148, 72,  187, 100, 130, 157, 111, 32,	75,  80,  66,  102, 167, 99,
	74,  62,  40,  234, 128, 41,  53,  9,	178, 241, 141, 26,  8,	 107,
	104, 79,  12,  27,  217, 255, 87,  17,	7,   74,  43,  26,  146, 73,
	166, 49,  23,  157, 65,	 38,  105, 160, 51,  52,  31,  115, 128, 87,
	68,  71,  44,  114, 51,	 15,  186, 23,	47,  41,  14,  110, 182, 183,
	21,  17,  194, 66,  45,	 25,  102, 197, 189, 23,  18,  22,  88,	 88,
	147, 150, 42,  46,  45,	 196, 205, 43,	97,  183, 117, 85,  38,	 35,
	179, 61,  39,  53,  200, 87,  26,  21,	43,  232, 171, 56,  34,	 51,
	104, 114, 102, 29,  93,	 77,  107, 54,	32,  26,  51,  1,   81,	 43,
	31,  39,  28,  85,  171, 58,  165, 90,	98,  64,  34,  22,  116, 206,
	23,  34,  43,  166, 73,	 68,  25,  106, 22,  64,  171, 36,  225, 114,
	34,  19,  21,  102, 132, 188, 16,  76,	124, 62,  18,  78,  95,	 85,
	57,  50,  48,  51,  193, 101, 35,  159, 215, 111, 89,  46,  111, 60,
	148, 31,  172, 219, 228, 21,  18,  111, 112, 113, 77,  85,  179, 255,
	38,  120, 114, 40,  42,	 1,   196, 245, 209, 10,  25,  109, 100, 80,
	8,   43,  154, 1,   51,	 26,  71,  88,	43,  29,  140, 166, 213, 37,
	43,  154, 61,  63,  30,	 155, 67,  45,	68,  1,	  209, 142, 78,	 78,
	16,  255, 128, 34,  197, 171, 41,  40,	5,   102, 211, 183, 4,	 1,
	221, 51,  50,  17,  168, 209, 192, 23,	25,  82,  125, 98,  42,	 88,
	104, 85,  117, 175, 82,	 95,  84,  53,	89,  128, 100, 113, 101, 45,
	75,  79,  123, 47,  51,	 128, 81,  171, 1,   57,  17,  5,   71,	 102,
	57,  53,  41,  49,  115, 21,  2,   10,	102, 255, 166, 23,  6,	 38,
	33,  13,  121, 57,  73,	 26,  1,   85,	41,  10,  67,  138, 77,	 110,
	90,  47,  114, 101, 29,	 16,  10,  85,	128, 101, 196, 26,  57,	 18,
	10,  102, 102, 213, 34,	 20,  43,  117, 20,  15,  36,  163, 128, 68,
	1,   26,  138, 31,  36,	 171, 27,  166, 38,  44,  229, 67,  87,	 58,
	169, 82,  115, 26,  59,	 179, 63,  59,	90,  180, 59,  166, 93,	 73,
	154, 40,  40,  21,  116, 143, 209, 34,	39,  175, 57,  46,  22,	 24,
	128, 1,	  54,  17,  37,	 47,  15,  16,	183, 34,  223, 49,  45,	 183,
	46,  17,  33,  183, 6,	 98,  15,  32,	183, 65,  32,  73,  115, 28,
	128, 23,  128, 205, 40,	 3,   9,   115, 51,  192, 18,  6,   223, 87,
	37,  9,	  115, 59,  77,	 64,  21,  47,	104, 55,  44,  218, 9,	 54,
	53,  130, 226, 64,  90,	 70,  205, 40,	41,  23,  26,  57,  54,	 57,
	112, 184, 5,   41,  38,	 166, 213, 30,	34,  26,  133, 152, 116, 10,
	32,  134, 75,  32,  12,	 51,  192, 255, 160, 43,  51,  39,  19,	 53,
	221, 26,  114, 32,  73,	 255, 31,  9,	65,  234, 2,   15,  1,	 118,
	73,  88,  31,  35,  67,	 102, 85,  55,	186, 85,  56,  21,  23,	 111,
	59,  205, 45,  37,  192, 55,  38,  70,	124, 73,  102, 1,   34,	 98,
	102, 61,  71,  37,  34,	 53,  31,  243, 192, 69,  60,  71,  38,	 73,
	119, 28,  222, 37,  68,	 45,  128, 34,	1,   47,  11,  245, 171, 62,
	17,  19,  70,  146, 85,	 55,  62,  70,	75,  15,  9,   9,   64,	 255,
	184, 119, 16,  37,  43,	 37,  154, 100, 163, 85,  160, 1,   63,	 9,
	92,  136, 28,  64,  32,	 201, 85,  86,	6,   28,  5,   64,  255, 25,
	248, 1,	  56,  8,   17,	 132, 137, 255, 55,  116, 128, 58,  15,	 20,
	82,  135, 57,  26,  121, 40,  164, 50,	31,  137, 154, 133, 25,	 35,
	218, 51,  103, 44,  131, 131, 123, 31,	6,   158, 86,  40,  64,	 135,
	148, 224, 45,  183, 128, 22,  26,  17,	131, 240, 154, 14,  1,	 209,
	83,  12,  13,  54,  192, 255, 68,  47,	28,  45,  16,  21,  91,	 64,
	222, 7,	  1,   197, 56,	 21,  39,  155, 60,  138, 23,  102, 213, 85,
	26,  85,  85,  128, 128, 32,  146, 171, 18,  11,  7,   63,  144, 171,
	4,   4,	  246, 35,  27,	 10,  146, 174, 171, 12,  26,  128, 190, 80,
	35,  99,  180, 80,  126, 54,  45,  85,	126, 47,  87,  176, 51,	 41,
	20,  32,  101, 75,  128, 139, 118, 146, 116, 128, 85,  56,  41,	 15,
	176, 236, 85,  37,  9,	 62,  146, 36,	19,  30,  171, 255, 97,	 27,
	20,  71,  30,  17,  119, 118, 255, 17,	18,  138, 101, 38,  60,	 138,
	55,  70,  43,  26,  142, 138, 45,  61,	62,  219, 1,   81,  188, 64,
	32,  41,  20,  117, 151, 142, 20,  21,	163, 112, 19,  12,  61,	 195,
	128, 48,  4,   24
};
static const uint8_t vp8_update_probability[VP8_PROBABILITIES] = {
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 176, 246, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255, 249,
	253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 252, 255,
	255, 255, 255, 255, 255, 255, 255, 234, 254, 254, 255, 255, 255, 255,
	255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253,
	254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255, 255, 255,
	255, 255, 255, 251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 254,
	255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 254, 255, 255, 255,
	255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255, 250,
	255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 217, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 225, 252, 241, 253, 255,
	255, 254, 255, 255, 255, 255, 234, 250, 241, 250, 253, 255, 253, 254,
	255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238, 253, 254,
	254, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255,
	255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 247, 254, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255,
	255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 255, 255,
	255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 186, 251, 250, 255,
	255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255, 255, 255,
	255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255,
	255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253,
	254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254,
	255, 255, 255, 255, 255, 255, 255, 254, 254, 255, 255, 255, 255, 255,
	255, 255, 255, 254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255,
	255, 255, 248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255, 255,
	253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 246, 253, 253, 255,
	255, 255, 255, 255, 255, 255, 255, 252, 254, 251, 254, 254, 255, 255,
	255, 255, 255, 255, 255, 254, 252, 255, 255, 255, 255, 255, 255, 255,
	255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255,
	254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 255, 255,
	255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255,
	255, 255, 255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252, 253, 254,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255,
	255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255,
	255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
	255, 255, 255, 255, 255, 255
};
static const uint8_t vp8_default_probability[VP8_PROBABILITIES] = {
	128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
	128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
	128, 128, 128, 128, 128, 253, 136, 254, 255, 228, 219, 128, 128, 128,
	128, 128, 189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128, 106,
	126, 227, 252, 214, 209, 255, 255, 128, 128, 128, 1,   98,  248, 255,
	236, 226, 255, 255, 128, 128, 128, 181, 133, 238, 254, 221, 234, 255,
	154, 128, 128, 128, 78,	 134, 202, 247, 198, 180, 255, 219, 128, 128,
	128, 1,	  185, 249, 255, 243, 255, 128, 128, 128, 128, 128, 184, 150,
	247, 255, 236, 224, 128, 128, 128, 128, 128, 77,  110, 216, 255, 236,
	230, 128, 128, 128, 128, 128, 1,   101, 251, 255, 241, 255, 128, 128,
	128, 128, 128, 170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128,
	37,  116, 196, 243, 228, 255, 255, 255, 128, 128, 128, 1,   204, 254,
	255, 245, 255, 128, 128, 128, 128, 128, 207, 160, 250, 255, 238, 128,
	128, 128, 128, 128, 128, 102, 103, 231, 255, 211, 171, 128, 128, 128,
	128, 128, 1,   152, 252, 255, 240, 255, 128, 128, 128, 128, 128, 177,
	135, 243, 255, 234, 225, 128, 128, 128, 128, 128, 80,  129, 211, 255,
	194, 224, 128, 128, 128, 128, 128, 1,	1,   255, 128, 128, 128, 128,
	128, 128, 128, 128, 246, 1,   255, 128, 128, 128, 128, 128, 128, 128,
	128, 255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 198, 35,
	237, 223, 193, 187, 162, 160, 145, 155, 62,  131, 45,  198, 221, 172,
	176, 220, 157, 252, 221, 1,   68,  47,	146, 208, 149, 167, 221, 162,
	255, 223, 128, 1,   149, 241, 255, 221, 224, 255, 255, 128, 128, 128,
	184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128, 81,  99,	 181,
	242, 176, 190, 249, 202, 255, 255, 128, 1,   129, 232, 253, 214, 197,
	242, 196, 255, 255, 128, 99,  121, 210, 250, 201, 198, 255, 202, 128,
	128, 128, 23,  91,  163, 242, 170, 187, 247, 210, 255, 255, 128, 1,
	200, 246, 255, 234, 255, 128, 128, 128, 128, 128, 109, 178, 241, 255,
	231, 245, 255, 255, 128, 128, 128, 44,	130, 201, 253, 205, 192, 255,
	255, 128, 128, 128, 1,	 132, 239, 251, 219, 209, 255, 165, 128, 128,
	128, 94,  136, 225, 251, 218, 190, 255, 255, 128, 128, 128, 22,	 100,
	174, 245, 186, 161, 255, 199, 128, 128, 128, 1,	  182, 249, 255, 232,
	235, 128, 128, 128, 128, 128, 124, 143, 241, 255, 227, 234, 128, 128,
	128, 128, 128, 35,  77,	 181, 251, 193, 211, 255, 205, 128, 128, 128,
	1,   157, 247, 255, 236, 231, 255, 255, 128, 128, 128, 121, 141, 235,
	255, 225, 227, 255, 255, 128, 128, 128, 45,  99,  188, 251, 195, 217,
	255, 224, 128, 128, 128, 1,   1,   251, 255, 213, 255, 128, 128, 128,
	128, 128, 203, 1,   248, 255, 255, 128, 128, 128, 128, 128, 128, 137,
	1,   177, 255, 224, 255, 128, 128, 128, 128, 128, 253, 9,   248, 251,
	207, 208, 255, 192, 128, 128, 128, 175, 13,  224, 243, 193, 185, 249,
	198, 255, 255, 128, 73,	 17,  171, 221, 161, 179, 236, 167, 255, 234,
	128, 1,	  95,  247, 253, 212, 183, 255, 255, 128, 128, 128, 239, 90,
	244, 250, 211, 209, 255, 255, 128, 128, 128, 155, 77,  195, 248, 188,
	195, 255, 255, 128, 128, 128, 1,   24,	239, 251, 218, 219, 255, 205,
	128, 128, 128, 201, 51,	 219, 255, 196, 186, 128, 128, 128, 128, 128,
	69,  46,  190, 239, 201, 218, 255, 228, 128, 128, 128, 1,   191, 251,
	255, 255, 128, 128, 128, 128, 128, 128, 223, 165, 249, 255, 213, 255,
	128, 128, 128, 128, 128, 141, 124, 248, 255, 255, 128, 128, 128, 128,
	128, 128, 1,   16,  248, 255, 255, 128, 128, 128, 128, 128, 128, 190,
	36,  230, 255, 236, 255, 128, 128, 128, 128, 128, 149, 1,   255, 128,
	128, 128, 128, 128, 128, 128, 128, 1,	226, 255, 128, 128, 128, 128,
	128, 128, 128, 128, 247, 192, 255, 128, 128, 128, 128, 128, 128, 128,
	128, 240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128, 1,	 134,
	252, 255, 255, 128, 128, 128, 128, 128, 128, 213, 62,  250, 255, 255,
	128, 128, 128, 128, 128, 128, 55,  93,	255, 128, 128, 128, 128, 128,
	128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
	128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
	128, 128, 128, 128, 128, 128, 128, 128, 202, 24,  213, 235, 186, 191,
	220, 160, 240, 175, 255, 126, 38,  182, 232, 169, 184, 228, 174, 255,
	187, 128, 61,  46,  138, 219, 151, 178, 240, 170, 255, 216, 128, 1,
	112, 230, 250, 199, 191, 247, 159, 255, 255, 128, 166, 109, 228, 252,
	211, 215, 255, 174, 128, 128, 128, 39,	77,  162, 232, 172, 180, 245,
	178, 255, 255, 128, 1,	 52,  220, 246, 198, 199, 249, 220, 255, 255,
	128, 124, 74,  191, 243, 183, 193, 250, 221, 255, 255, 128, 24,	 71,
	130, 219, 154, 170, 243, 182, 255, 255, 128, 1,	  182, 225, 249, 219,
	240, 255, 224, 128, 128, 128, 149, 150, 226, 252, 216, 205, 255, 171,
	128, 128, 128, 28,  108, 170, 242, 183, 194, 254, 223, 255, 255, 128,
	1,   81,  230, 252, 204, 203, 255, 192, 128, 128, 128, 123, 102, 209,
	247, 188, 196, 255, 233, 128, 128, 128, 20,  95,  153, 243, 164, 173,
	255, 203, 128, 128, 128, 1,   222, 248, 255, 216, 213, 128, 128, 128,
	128, 128, 168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128, 47,
	116, 215, 255, 211, 212, 255, 255, 128, 128, 128, 1,   121, 236, 253,
	212, 214, 255, 255, 128, 128, 128, 141, 84,  213, 252, 201, 202, 255,
	219, 128, 128, 128, 42,	 80,  160, 240, 162, 185, 255, 205, 128, 128,
	128, 1,	  1,   255, 128, 128, 128, 128, 128, 128, 128, 128, 244, 1,
	255, 128, 128, 128, 128, 128, 128, 128, 128, 238, 1,   255, 128, 128,
	128, 128, 128, 128, 128, 128
};
static const uint8_t vp8_dc_factor[VP8_QUANTIZER_MAX + 1] = {
	4,   5,	  6,   7,   8,	 9,   10,  10,	11,  12,  13,  14,  15,
	16,  17,  17,  18,  19,	 20,  20,  21,	21,  22,  22,  23,  23,
	24,  25,  25,  26,  27,	 28,  29,  30,	31,  32,  33,  34,  35,
	36,  37,  37,  38,  39,	 40,  41,  42,	43,  44,  45,  46,  46,
	47,  48,  49,  50,  51,	 52,  53,  54,	55,  56,  57,  58,  59,
	60,  61,  62,  63,  64,	 65,  66,  67,	68,  69,  70,  71,  72,
	73,  74,  75,  76,  76,	 77,  78,  79,	80,  81,  82,  83,  84,
	85,  86,  87,  88,  89,	 91,  93,  95,	96,  98,  100, 101, 102,
	104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
	132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157
};
static const uint16_t vp8_ac_factor[VP8_QUANTIZER_MAX + 1] = {
	4,   5,	  6,   7,   8,	 9,   10,  11,	12,  13,  14,  15,  16,
	17,  18,  19,  20,  21,	 22,  23,  24,	25,  26,  27,  28,  29,
	30,  31,  32,  33,  34,	 35,  36,  37,	38,  39,  40,  41,  42,
	43,  44,  45,  46,  47,	 48,  49,  50,	51,  52,  53,  54,  55,
	56,  57,  58,  60,  62,	 64,  66,  68,	70,  72,  74,  76,  78,
	80,  82,  84,  86,  88,	 90,  92,  94,	96,  98,  100, 102, 104,
	106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137,
	140, 143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177,
	181, 185, 189, 193, 197, 201, 205, 209, 213, 217, 221, 225, 229,
	234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284
};

static int vp8_clip(int value, int lower, int upper)
{
	return value < lower ? lower : (value > upper ? upper : value);
}
static uint8_t vp8_pixel(int value)
{
	return (uint8_t)vp8_clip(value, 0, UINT8_MAX);
}
static unsigned vp8_u16(const uint8_t *bytes)
{
	return bytes[0] | ((unsigned)bytes[1] << VP8_BYTE_BITS);
}
static unsigned vp8_u24(const uint8_t *bytes)
{
	return vp8_u16(bytes) |
	       ((unsigned)bytes[VP8_SIZE_HIGH] << VP8_WORD_BITS);
}
static struct vp8_range vp8_partition(const uint8_t *bytes, size_t count)
{
	return (struct vp8_range){ .data = bytes,
				   .limit = count * VP8_BYTE_BITS,
				   .range = UINT8_MAX };
}

/* The prefix is an eight-bit coordinate inside a normalized interval.
 * Refill only when another decision is requested, never across partitions. */
static unsigned vp8_bit(struct vp8_range *input, unsigned probability)
{
	if (input->failed)
		return 0;
	if (input->bit == 0) {
		if (input->limit == 0 || input->data[0] == UINT8_MAX) {
			input->failed = true;
			return 0;
		}
		input->code = input->data[0];
		input->bit = VP8_BYTE_BITS;
	}
	while (input->range < VP8_EQUAL) {
		if (input->bit == input->limit) {
			input->failed = true;
			return 0;
		}
		unsigned shift = VP8_BYTE_BITS - 1u -
				 (unsigned)(input->bit % VP8_BYTE_BITS);
		input->code =
			input->code * VP8_PAIR +
			(((unsigned)input->data[input->bit / VP8_BYTE_BITS] >>
			  shift) &
			 1u);
		++input->bit;
		input->range *= VP8_PAIR;
	}
	unsigned boundary =
		1u + (((input->range - 1u) * probability) >> VP8_BYTE_BITS);
	if (input->code < boundary) {
		input->range = boundary;
		return 0;
	}
	input->range -= boundary;
	input->code -= boundary;
	return 1;
}
static unsigned vp8_bits(struct vp8_range *input, unsigned width)
{
	unsigned value = 0;
	for (unsigned index = 0; index < width; ++index)
		value = value * VP8_PAIR + vp8_bit(input, VP8_EQUAL);
	return value;
}
static int vp8_adjustment(struct vp8_range *input, unsigned width)
{
	if (!vp8_bit(input, VP8_EQUAL))
		return 0;
	int magnitude = (int)vp8_bits(input, width);
	return vp8_bit(input, VP8_EQUAL) ? -magnitude : magnitude;
}
static int vp8_dc(int index)
{
	return vp8_dc_factor[vp8_clip(index, 0, VP8_QUANTIZER_MAX)];
}
static int vp8_ac(int index)
{
	return vp8_ac_factor[vp8_clip(index, 0, VP8_QUANTIZER_MAX)];
}
static bool vp8_header_read(struct vp8_header *header, struct vp8_range *input)
{
	int quantizer[VP8_SEGMENTS] = { 0 };
	bool absolute = false;
	if (vp8_bit(input, VP8_EQUAL))
		return false; /* reserved color space */
	(void)vp8_bit(input, VP8_EQUAL); /* pixels are always clamped */
	if (vp8_bit(input, VP8_EQUAL)) {
		header->segment_map = vp8_bit(input, VP8_EQUAL) != 0;
		if (vp8_bit(input, VP8_EQUAL)) {
			/* RFC 6386 section 19.2 uses one for absolute values. */
			absolute = vp8_bit(input, VP8_EQUAL) != 0;
			for (unsigned index = 0; index < VP8_SEGMENTS; ++index)
				quantizer[index] = vp8_adjustment(
					input, VP8_QUANTIZER_BITS);
			for (unsigned index = 0; index < VP8_SEGMENTS; ++index)
				header->segment[index].level =
					vp8_adjustment(input, VP8_LEVEL_BITS);
		}
		if (header->segment_map)
			for (unsigned index = 0; index < VP8_SEGMENTS - 1;
			     ++index)
				header->segment_probability[index] =
					vp8_bit(input, VP8_EQUAL) ?
						vp8_bits(input, VP8_BYTE_BITS) :
						UINT8_MAX;
	}
	header->simple = vp8_bit(input, VP8_EQUAL) != 0;
	int level = (int)vp8_bits(input, VP8_LEVEL_BITS);
	header->filter = level != 0;
	header->sharpness = (int)vp8_bits(input, VP8_SHARPNESS_BITS);
	if (vp8_bit(input, VP8_EQUAL)) {
		if (vp8_bit(input, VP8_EQUAL)) {
			/* A key frame uses the intra reference and only the split mode delta. */
			for (unsigned index = 0;
			     index < VP8_REFERENCE_DELTAS + VP8_MODE_DELTAS;
			     ++index) {
				int delta =
					vp8_adjustment(input, VP8_LEVEL_BITS);
				if (index == 0)
					header->reference_delta = delta;
				if (index == VP8_REFERENCE_DELTAS)
					header->split_delta = delta;
			}
		}
	}
	header->partitions = 1u << vp8_bits(input, VP8_PARTITION_BITS);
	int base = (int)vp8_bits(input, VP8_QUANTIZER_BITS);
	int luma_dc = vp8_adjustment(input, VP8_DELTA_BITS);
	int walsh_dc = vp8_adjustment(input, VP8_DELTA_BITS);
	int walsh_ac = vp8_adjustment(input, VP8_DELTA_BITS);
	int chroma_dc = vp8_adjustment(input, VP8_DELTA_BITS);
	int chroma_ac = vp8_adjustment(input, VP8_DELTA_BITS);
	for (unsigned index = 0; index < VP8_SEGMENTS; ++index) {
		struct vp8_segment *segment = &header->segment[index];
		int current = quantizer[index] + (absolute ? 0 : base);
		segment->level += absolute ? 0 : level;
		int walsh = vp8_ac(current + walsh_ac) * VP8_Y2_AC_NUMERATOR /
			    VP8_Y2_AC_DENOMINATOR;
		segment->scale[VP8_WALSH] = (struct vp8_scale){
			vp8_dc(current + walsh_dc) * VP8_PAIR,
			walsh < VP8_Y2_AC_MIN ? VP8_Y2_AC_MIN : walsh
		};
		segment->scale[VP8_CHROMA] = (struct vp8_scale){
			vp8_clip(vp8_dc(current + chroma_dc), 0,
				 VP8_CHROMA_DC_MAX),
			vp8_ac(current + chroma_ac)
		};
		segment->scale[VP8_LUMA_FULL] =
			(struct vp8_scale){ vp8_dc(current + luma_dc),
					    vp8_ac(current) };
		segment->scale[VP8_LUMA_AC] = segment->scale[VP8_LUMA_FULL];
	}
	(void)vp8_bit(input, VP8_EQUAL); /* no following frame to refresh */
	for (unsigned index = 0; index < VP8_PROBABILITIES; ++index)
		header->probability[index] =
			vp8_bit(input, vp8_update_probability[index]) ?
				(uint8_t)vp8_bits(input, VP8_BYTE_BITS) :
				vp8_default_probability[index];
	header->skip_flag = vp8_bit(input, VP8_EQUAL) != 0;
	if (header->skip_flag)
		header->skip_probability = vp8_bits(input, VP8_BYTE_BITS);
	return !input->failed;
}

static bool vp8_partitions(struct vp8_frame *frame, const uint8_t *bytes,
			   size_t count)
{
	size_t parts = frame->header.partitions;
	size_t sizes = (parts - 1u) * VP8_TAG_BYTES;
	if (sizes >= count)
		return false;
	size_t offset = sizes;
	for (size_t index = 0; index < parts; ++index) {
		size_t length = index + 1 == parts ?
					count - offset :
					vp8_u24(bytes + index * VP8_TAG_BYTES);
		if (length > count - offset)
			return false;
		frame->tokens[index] = vp8_partition(bytes + offset, length);
		offset += length;
	}
	return true;
}

/* Each branch is the next probability index, or the complement of a leaf. */
enum { VP8_BRANCHES = 2 };
static int vp8_symbol(struct vp8_range *input,
		      const int16_t tree[][VP8_BRANCHES],
		      const uint8_t *probability, int start)
{
	int node = start;
	do {
		unsigned direction = vp8_bit(input, probability[node]);
		node = tree[node][direction];
	} while (node >= 0);
	return ~node;
}
static int vp8_predictions(struct vp8_range *input, struct vp8_context *above,
			   struct vp8_context *left,
			   int modes[VP8_BLOCK_PIXELS], int *chroma)
{
	static const uint8_t luma_probability[] = { 145, 156, 163, 128 };
	static const uint8_t chroma_probability[] = { 142, 114, 183 };
	static const int16_t luma_tree[][VP8_BRANCHES] = {
		{ ~VP8_SPLIT, 1 },
		{ 2, 3 },
		{ ~VP8_MEAN, ~VP8_VERTICAL },
		{ ~VP8_HORIZONTAL, ~VP8_GRADIENT }
	};
	static const int16_t chroma_tree[][VP8_BRANCHES] = {
		{ ~VP8_MEAN, 1 },
		{ ~VP8_VERTICAL, 2 },
		{ ~VP8_HORIZONTAL, ~VP8_GRADIENT }
	};
	static const int16_t subblock_tree[][VP8_BRANCHES] = {
		{ ~VP8_MEAN, 1 },
		{ ~VP8_GRADIENT, 2 },
		{ ~VP8_VERTICAL, 3 },
		{ 4, 6 },
		{ ~VP8_HORIZONTAL, 5 },
		{ ~VP8_DOWN_RIGHT, ~VP8_VERTICAL_RIGHT },
		{ ~VP8_DOWN_LEFT, 7 },
		{ ~VP8_VERTICAL_LEFT, 8 },
		{ ~VP8_HORIZONTAL_DOWN, ~VP8_HORIZONTAL_UP }
	};
	int luma = vp8_symbol(input, luma_tree, luma_probability, 0);
	if (luma == VP8_SPLIT) {
		for (int row = 0; row < VP8_LUMA_BLOCKS; ++row) {
			for (int column = 0; column < VP8_LUMA_BLOCKS;
			     ++column) {
				int context = above->mode[column] * VP8_SPLIT +
					      left->mode[row];
				int mode = vp8_symbol(
					input, subblock_tree,
					vp8_mode_probability +
						(size_t)context *
							VP8_PREDICTION_NODES,
					0);
				modes[row * VP8_LUMA_BLOCKS + column] = mode;
				above->mode[column] = (uint8_t)mode;
				left->mode[row] = (uint8_t)mode;
			}
		}
	} else {
		memset(above->mode, luma, sizeof(above->mode));
		memset(left->mode, luma, sizeof(left->mode));
	}
	*chroma = vp8_symbol(input, chroma_tree, chroma_probability, 0);
	return luma;
}

enum {
	VP8_FIRST_CATEGORY = 5,
	VP8_CATEGORIES = 6,
	VP8_END = 11,
	VP8_MAX_EXTRA = 11,
	VP8_BIG = 2,
	VP8_TRANSFORM_BITS = 16,
	VP8_COSINE = 85627,
	VP8_SINE = 35468,
	VP8_SECOND_FREQUENCY = 2,
	VP8_LAST_FREQUENCY = 3,
	VP8_TRANSFORM_SHIFT = 3,
	VP8_WALSH_BIAS = 3,
	VP8_DCT_BIAS = 4
};
static int vp8_magnitude(struct vp8_range *input, int token)
{
	static const uint8_t bases[VP8_CATEGORIES] = { 5, 7, 11, 19, 35, 67 };
	static const uint8_t extra[VP8_CATEGORIES][VP8_MAX_EXTRA] = {
		{ 159 },
		{ 165, 145 },
		{ 173, 148, 140 },
		{ 176, 155, 140, 135 },
		{ 180, 157, 141, 134, 130 },
		{ 254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129 }
	};
	if (token < VP8_FIRST_CATEGORY)
		return token;
	int category = token - VP8_FIRST_CATEGORY;
	int offset = 0;
	for (int index = 0;
	     index < VP8_MAX_EXTRA && extra[category][index] != 0; ++index)
		offset = offset * VP8_PAIR +
			 (int)vp8_bit(input, extra[category][index]);
	return bases[category] + offset;
}
static bool vp8_coefficients(struct vp8_range *input,
			     const struct vp8_header *header,
			     const struct vp8_segment *segment, int transform,
			     bool skip, bool *above, bool *left, int *block)
{
	static const uint8_t band[VP8_BLOCK_PIXELS] = {
		0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7
	};
	static const uint8_t scan[VP8_BLOCK_PIXELS] = { 0, 1,  4,  8,  5,  2,
							3, 6,  9,  12, 13, 10,
							7, 11, 14, 15 };
	static const int16_t tree[][VP8_BRANCHES] = {
		{ ~VP8_END, 1 }, { ~0, 2 },  { ~1, 3 },	 { 4, 6 },
		{ ~2, 5 },	 { ~3, ~4 }, { 7, 8 },	 { ~5, ~6 },
		{ 9, 10 },	 { ~7, ~8 }, { ~9, ~10 }
	};
	int context = (int)*above + (int)*left;
	int first = transform == VP8_LUMA_AC ? 1 : 0;
	bool nonempty = false;
	for (int position = first; !skip && position < VP8_BLOCK_PIXELS;
	     ++position) {
		int selector = (transform * VP8_BANDS + band[position]) *
				       VP8_CONTEXTS +
			       context;
		/* Immediately after a zero the end marker cannot occur. */
		int root = position > first && context == 0 ? 1 : 0;
		int token =
			vp8_symbol(input, tree,
				   header->probability +
					   (size_t)selector * VP8_TOKEN_NODES,
				   root);
		if (token == VP8_END)
			break;
		context = token > 1 ? VP8_BIG : token;
		if (token != 0) {
			int magnitude = vp8_magnitude(input, token);
			int factor = position == 0 ?
					     segment->scale[transform].dc :
					     segment->scale[transform].ac;
			int signed_value = vp8_bit(input, VP8_EQUAL) ?
						   -magnitude :
						   magnitude;
			int dequantized = signed_value * factor;
			/* Legal coefficients and intermediate samples fit signed 16-bit. */
			if (dequantized < INT16_MIN ||
			    dequantized > INT16_MAX) {
				input->failed = true;
				break;
			}
			block[scan[position]] = dequantized;
			nonempty = true;
		}
	}
	*above = nonempty;
	*left = nonempty;
	return nonempty;
}
static int vp8_fixed(int value, int factor)
{
	return (int)(((int64_t)value * factor) >> VP8_TRANSFORM_BITS);
}
/* Columns then rows, transposing between passes. Both transforms share the
 * four output butterflies. Keep the Walsh DC output in an int because
 * malformed data can produce values beyond 16 bits before the next transform. */
static void vp8_inverse(int *block, bool walsh)
{
	int temporary[VP8_BLOCK_PIXELS] = { 0 };
	for (int pass = 0; pass < VP8_PAIR; ++pass) {
		int *target = pass == 0 ? temporary : block;
		const int *source = pass == 0 ? block : temporary;
		for (int column = 0; column < VP8_BLOCK; ++column) {
			int constant = source[column];
			int first = source[column + VP8_BLOCK];
			int second = source[column +
					    VP8_SECOND_FREQUENCY * VP8_BLOCK];
			int last =
				source[column + VP8_LAST_FREQUENCY * VP8_BLOCK];
			int even_sum = constant + (walsh ? last : second);
			int even_difference =
				constant - (walsh ? last : second);
			int odd_sum = walsh ? first + second :
					      vp8_fixed(first, VP8_COSINE) +
						      vp8_fixed(last, VP8_SINE);
			int odd_difference =
				walsh ? first - second :
					vp8_fixed(first, VP8_SINE) -
						vp8_fixed(last, VP8_COSINE);
			int *row = target + (size_t)column * VP8_BLOCK;
			row[0] = even_sum + odd_sum;
			row[1] = even_difference + odd_difference;
			row[walsh ? VP8_SECOND_FREQUENCY : VP8_LAST_FREQUENCY] =
				even_sum - odd_sum;
			row[walsh ? VP8_LAST_FREQUENCY : VP8_SECOND_FREQUENCY] =
				even_difference - odd_difference;
		}
	}
	int bias = walsh ? VP8_WALSH_BIAS : VP8_DCT_BIAS;
	for (int index = 0; index < VP8_BLOCK_PIXELS; ++index)
		block[index] = (block[index] + bias) >> VP8_TRANSFORM_SHIFT;
}

enum {
	VP8_EDGE_EXTENT = VP8_PAIR * VP8_BLOCK,
	VP8_EDGE_WIDTH = VP8_PAIR * VP8_EDGE_EXTENT + 1,
	VP8_EDGE_WEIGHT = 2,
	VP8_AVERAGE_BIAS = 2,
	VP8_AVERAGE_SHIFT = 2
};
static uint8_t *vp8_address(const struct vp8_plane *plane, int column, int row)
{
	return plane->data + (ptrdiff_t)row * plane->stride + column;
}
static int vp8_neighbor(const struct vp8_plane *plane, int column, int row)
{
	if (row < 0)
		return VP8_ABOVE;
	if (column < 0)
		return VP8_LEFT;
	if (column >= plane->stride)
		column = plane->stride - 1;
	return *vp8_address(plane, column, row);
}
static void vp8_predict_large(const struct vp8_plane *plane, int start_column,
			      int start_row, int mode)
{
	int sum = 0, count = 0;
	int corner = vp8_neighbor(plane, start_column - 1, start_row - 1);
	int left[VP8_LUMA_SIZE], above[VP8_LUMA_SIZE];
	for (int index = 0; index < plane->size; ++index) {
		left[index] = vp8_neighbor(plane, start_column - 1,
					   start_row + index);
		above[index] = vp8_neighbor(plane, start_column + index,
					    start_row - 1);
		if (start_column != 0) {
			sum += left[index];
			++count;
		}
		if (start_row != 0) {
			sum += above[index];
			++count;
		}
	}
	int mean = count == 0 ? VP8_PIXEL_CENTER :
				(sum + count / VP8_PAIR) / count;
	for (int row = 0; row < plane->size; ++row) {
		uint8_t *destination =
			vp8_address(plane, start_column, start_row + row);
		for (int column = 0; column < plane->size; ++column) {
			int value = mean;
			if (mode == VP8_GRADIENT)
				value = left[row] + above[column] - corner;
			else if (mode == VP8_VERTICAL)
				value = above[column];
			else if (mode == VP8_HORIZONTAL)
				value = left[row];
			destination[column] = vp8_pixel(value);
		}
	}
}

/* Directional predictions index a single edge running from the bottom
 * left through the corner (zero) to the top right. Odd positions use two
 * samples and even positions use a three-sample kernel. */
static int vp8_directional(const int *edge, int mode, int index)
{
	static const int16_t positions[VP8_SPLIT -
				       VP8_VERTICAL][VP8_BLOCK_PIXELS] = {
		{ 2, 4, 6, 8, 2, 4, 6, 8, 2, 4, 6, 8, 2, 4, 6, 8 },
		{ -2, -2, -2, -2, -4, -4, -4, -4, -6, -6, -6, -6, -8, -8, -8,
		  -8 },
		{ 4, 6, 8, 10, 6, 8, 10, 12, 8, 10, 12, 14, 10, 12, 14, 16 },
		{ 0, 2, 4, 6, -2, 0, 2, 4, -4, -2, 0, 2, -6, -4, -2, 0 },
		{ 1, 3, 5, 7, 0, 2, 4, 6, -2, 1, 3, 5, -4, 0, 2, 4 },
		{ 3, 5, 7, 9, 4, 6, 8, 10, 5, 7, 9, 12, 6, 8, 10, 14 },
		{ -1, 0, 2, 4, -3, -2, -1, 0, -5, -4, -3, -2, -7, -6, -5, -4 },
		{ -3, -4, -5, -6, -5, -6, -7, -8, -7, -8, -9, -9, -9, -9, -9,
		  -9 }
	};
	int position = positions[mode - VP8_VERTICAL][index];
	int sample = position >> 1;
	if (position % VP8_PAIR != 0)
		return (edge[sample] + edge[sample + 1] + 1) / VP8_PAIR;
	return (edge[sample - 1] + VP8_EDGE_WEIGHT * edge[sample] +
		edge[sample + 1] + VP8_AVERAGE_BIAS) >>
	       VP8_AVERAGE_SHIFT;
}
static void vp8_predict_small(const struct vp8_plane *plane, int start_column,
			      int start_row, int mode)
{
	int neighbors[VP8_EDGE_WIDTH + 1];
	int *edge = neighbors + VP8_EDGE_EXTENT;
	edge[0] = vp8_neighbor(plane, start_column - 1, start_row - 1);
	int sum = 0;
	for (int index = 0; index < VP8_BLOCK; ++index) {
		edge[-1 - index] = vp8_neighbor(plane, start_column - 1,
						start_row + index);
		edge[1 + index] = vp8_neighbor(plane, start_column + index,
					       start_row - 1);
		sum += edge[-1 - index] + edge[1 + index];
	}
	/* Rightmost blocks in this macroblock share the row above the entire
	 * macroblock for the extra four predictors. */
	int top = start_row - 1;
	if ((start_column + VP8_BLOCK) % VP8_LUMA_SIZE == 0)
		top -= start_row % VP8_LUMA_SIZE;
	for (int index = VP8_BLOCK; index < VP8_EDGE_EXTENT; ++index)
		edge[index + 1] =
			vp8_neighbor(plane, start_column + index, top);
	edge[-VP8_BLOCK - 1] = edge[-VP8_BLOCK];
	edge[VP8_EDGE_EXTENT + 1] = edge[VP8_EDGE_EXTENT];
	for (int row = 0; row < VP8_BLOCK; ++row) {
		uint8_t *destination =
			vp8_address(plane, start_column, start_row + row);
		for (int column = 0; column < VP8_BLOCK; ++column) {
			int value;
			if (mode == VP8_MEAN)
				value = (sum + VP8_BLOCK) /
					(VP8_PAIR * VP8_BLOCK);
			else if (mode == VP8_GRADIENT)
				value = edge[-1 - row] + edge[1 + column] -
					edge[0];
			else
				value = vp8_directional(
					edge, mode, row * VP8_BLOCK + column);
			destination[column] = vp8_pixel(value);
		}
	}
}

static void vp8_add_block(const struct vp8_plane *plane, int start_column,
			  int start_row, int *block)
{
	vp8_inverse(block, false);
	for (int row = 0; row < VP8_BLOCK; ++row) {
		uint8_t *destination =
			vp8_address(plane, start_column, start_row + row);
		for (int column = 0; column < VP8_BLOCK; ++column)
			destination[column] =
				vp8_pixel(destination[column] +
					  block[row * VP8_BLOCK + column]);
	}
}
static bool vp8_macroblock(struct vp8_frame *frame, struct vp8_context *left,
			   int column, int row)
{
	struct vp8_context *above = &frame->above[column];
	const struct vp8_header *header = &frame->header;
	struct vp8_range *input = &frame->control;
	struct vp8_range *tokens =
		&frame->tokens[(unsigned)row % header->partitions];
	unsigned segment_index = 0;
	if (header->segment_map) {
		unsigned half = vp8_bit(input, header->segment_probability[0]);
		segment_index =
			VP8_PAIR * half +
			vp8_bit(input, header->segment_probability[1 + half]);
	}
	const struct vp8_segment *segment = &header->segment[segment_index];
	bool skip = false;
	if (header->skip_flag)
		skip = vp8_bit(input, header->skip_probability) != 0;
	int modes[VP8_BLOCK_PIXELS] = { 0 }, chroma;
	int luma = vp8_predictions(input, above, left, modes, &chroma);
	if (input->failed)
		return false;
	int constants[VP8_BLOCK_PIXELS] = { 0 };
	bool nonempty = false;
	if (luma != VP8_SPLIT) {
		nonempty = vp8_coefficients(tokens, header, segment, VP8_WALSH,
					    skip,
					    &above->residual[VP8_Y2_CONTEXT],
					    &left->residual[VP8_Y2_CONTEXT],
					    constants);
		if (nonempty)
			vp8_inverse(constants, true);
	}
	int base = 0;
	for (int channel = 0; channel < VP8_PLANES; ++channel) {
		const struct vp8_plane *plane = &frame->planes[channel];
		int size = plane->size;
		int side = size / VP8_BLOCK;
		int prediction = channel == VP8_LUMA ? luma : chroma;
		int transform = channel == VP8_LUMA ?
					(luma == VP8_SPLIT ? VP8_LUMA_FULL :
							     VP8_LUMA_AC) :
					VP8_CHROMA;
		if (prediction != VP8_SPLIT)
			vp8_predict_large(plane, column * size, row * size,
					  prediction);
		for (int vertical = 0; vertical < side; ++vertical) {
			for (int horizontal = 0; horizontal < side;
			     ++horizontal) {
				int block_index = vertical * side + horizontal;
				int start_column =
					column * size + horizontal * VP8_BLOCK;
				int start_row =
					row * size + vertical * VP8_BLOCK;
				int block[VP8_BLOCK_PIXELS] = { 0 };
				if (transform == VP8_LUMA_AC)
					block[0] = constants[block_index];
				bool coded = vp8_coefficients(
					tokens, header, segment, transform,
					skip,
					&above->residual[base + horizontal],
					&left->residual[base + vertical],
					block);
				if (tokens->failed)
					return false;
				if (coded)
					nonempty = true;
				if (prediction == VP8_SPLIT)
					vp8_predict_small(plane, start_column,
							  start_row,
							  modes[block_index]);
				if (coded || block[0] != 0)
					vp8_add_block(plane, start_column,
						      start_row, block);
			}
		}
		base += side;
	}
	int level = segment->level + header->reference_delta;
	if (luma == VP8_SPLIT)
		level += header->split_delta;
	int mask = luma == VP8_SPLIT || nonempty ? VP8_SMOOTH_INNER : 0;
	frame->filters[row * frame->columns + column] =
		(uint8_t)(vp8_clip(level, 0, VP8_LEVEL_MAX) | mask);
	return true;
}

enum {
	VP8_SHARPNESS_SPLIT = 4,
	VP8_SHARPNESS_BASE = 9,
	VP8_VARIANCE_LOW = 15,
	VP8_VARIANCE_HIGH = 40,
	VP8_OUTER_BONUS = 4,
	VP8_FILTER_WEIGHT = 3,
	VP8_FILTER_BEFORE_BIAS = 3,
	VP8_FILTER_AFTER_BIAS = 4,
	VP8_FILTER_SHIFT = 3,
	VP8_WIDE_PAIRS = 3,
	VP8_WIDE_BIAS = 63,
	VP8_WIDE_SHIFT = 7
};
struct vp8_filter {
	int interior, boundary, variance;
	bool simple;
};
static int vp8_signed_pixel(int value)
{
	return vp8_clip(value, INT8_MIN, INT8_MAX);
}
/* Exactly four pixels exist on either side of every eligible edge,
 * including edges in the padding of the final partial macroblock. */
static void vp8_filter_pair(uint8_t *after, int step,
			    const struct vp8_filter *filter, bool outer)
{
	uint8_t *before = after - step;
	int jump = after[0] - before[0];
	int shoulders = before[-step] - after[step];
	int limit = filter->boundary + (outer ? VP8_OUTER_BONUS : 0);
	if (VP8_PAIR * abs(jump) + abs(shoulders) / VP8_PAIR > limit)
		return;
	if (!filter->simple) {
		for (int index = 1; index < VP8_BLOCK; ++index) {
			int near = (index - 1) * step, far = index * step;
			if (abs(before[-near] - before[-far]) >
				    filter->interior ||
			    abs(after[near] - after[far]) > filter->interior)
				return;
		}
	}
	bool narrow = filter->simple ||
		      abs(before[-step] - before[0]) > filter->variance ||
		      abs(after[step] - after[0]) > filter->variance;
	int taps = narrow || outer ? vp8_signed_pixel(shoulders) : 0;
	int delta = vp8_signed_pixel(VP8_FILTER_WEIGHT * jump + taps);
	if (outer && !narrow) {
		static const int weights[VP8_WIDE_PAIRS] = { 27, 18, 9 };
		for (int index = 0; index < VP8_WIDE_PAIRS; ++index) {
			int adjustment =
				(weights[index] * delta + VP8_WIDE_BIAS) >>
				VP8_WIDE_SHIFT;
			int offset = index * step;
			before[-offset] =
				vp8_pixel(before[-offset] + adjustment);
			after[offset] = vp8_pixel(after[offset] - adjustment);
		}
		return;
	}
	int raise = vp8_signed_pixel(delta + VP8_FILTER_BEFORE_BIAS) >>
		    VP8_FILTER_SHIFT;
	int lower = vp8_signed_pixel(delta + VP8_FILTER_AFTER_BIAS) >>
		    VP8_FILTER_SHIFT;
	before[0] = vp8_pixel(before[0] + raise);
	after[0] = vp8_pixel(after[0] - lower);
	if (!narrow) {
		int half = (lower + 1) >> 1;
		before[-step] = vp8_pixel(before[-step] + half);
		after[step] = vp8_pixel(after[step] - half);
	}
}
static void vp8_filter_macroblock(const struct vp8_frame *frame, int column,
				  int row)
{
	int control = frame->filters[row * frame->columns + column];
	int level = control & VP8_LEVEL_MAX;
	if (!level)
		return;
	int sharpness = frame->header.sharpness;
	int interior = level;
	if (sharpness)
		interior = vp8_clip(level >> (sharpness > VP8_SHARPNESS_SPLIT ?
						      VP8_PAIR :
						      1),
				    1, VP8_SHARPNESS_BASE - sharpness);
	struct vp8_filter filter = {
		.interior = interior,
		.boundary = VP8_PAIR * level + interior,
		.simple = frame->header.simple,
		.variance = (int)(level >= VP8_VARIANCE_LOW) +
			    (int)(level >= VP8_VARIANCE_HIGH)
	};
	for (int channel = 0; channel < (filter.simple ? 1 : VP8_PLANES);
	     ++channel) {
		const struct vp8_plane *plane = &frame->planes[channel];
		uint8_t *origin = vp8_address(plane, column * plane->size,
					      row * plane->size);
		int end = (control & VP8_SMOOTH_INNER) ? plane->size :
							 VP8_BLOCK;
		for (int axis = 0; axis < VP8_PAIR; ++axis) {
			int step = axis == 0 ? 1 : plane->stride;
			ptrdiff_t tangent = axis == 0 ? plane->stride : 1;
			int start =
				(axis == 0 ? column : row) == 0 ? VP8_BLOCK : 0;
			for (int edge = start; edge < end; edge += VP8_BLOCK)
				for (int index = 0; index < plane->size;
				     ++index)
					vp8_filter_pair(
						origin +
							(ptrdiff_t)edge * step +
							index * tangent,
						step, &filter, edge == 0);
		}
	}
}

enum {
	VP8_NEAR_WEIGHT = 3,
	VP8_CHROMA_BIAS = 8,
	VP8_CHROMA_SHIFT = 4,
	VP8_COLOR_SHIFT = 6,
	VP8_LUMA_WEIGHT = 19077,
	VP8_CB_GREEN = 6419,
	VP8_CB_BLUE = 33050,
	VP8_CR_RED = 26149,
	VP8_CR_GREEN = 13320,
	VP8_RED_OFFSET = 14234,
	VP8_GREEN_OFFSET = 8708,
	VP8_BLUE_OFFSET = 17685
};
enum { VP8_RED, VP8_GREEN, VP8_BLUE };
/* Centered 4:2:0 samples. The second sample is a quarter step away
 * in each direction and folds onto the first at the visible border. */
static int vp8_chroma(const uint8_t *plane, int center, int horizontal,
		      int vertical)
{
	int near = VP8_NEAR_WEIGHT * plane[center] + plane[center + horizontal];
	int far = VP8_NEAR_WEIGHT * plane[center + vertical] +
		  plane[center + vertical + horizontal];
	return (VP8_NEAR_WEIGHT * near + far + VP8_CHROMA_BIAS) >>
	       VP8_CHROMA_SHIFT;
}
static void vp8_rgb(const struct vp8_frame *frame, int width, int height,
		    uint8_t *pixels)
{
	const uint8_t *luma = frame->planes[VP8_LUMA].data;
	int stride = frame->planes[VP8_CB].stride;
	for (int row = 0; row < height; ++row) {
		int vertical = (row % VP8_PAIR ? stride : -stride);
		if (row == 0 || (row + 1 == height && row % VP8_PAIR != 0))
			vertical = 0;
		for (int column = 0; column < width; ++column) {
			int horizontal = column % VP8_PAIR ? 1 : -1;
			if (column == 0 ||
			    (column + 1 == width && column % VP8_PAIR != 0))
				horizontal = 0;
			int center =
				row / VP8_PAIR * stride + column / VP8_PAIR;
			int blue = vp8_chroma(frame->planes[VP8_CB].data,
					      center, horizontal, vertical);
			int red = vp8_chroma(frame->planes[VP8_CR].data, center,
					     horizontal, vertical);
			/* Limited-range BT.601 with 14 fractional bits, retaining six for the sum. */
			int light = (VP8_LUMA_WEIGHT * luma[column]) >>
				    VP8_BYTE_BITS;
			pixels[VP8_RED] = vp8_pixel(
				(light + ((VP8_CR_RED * red) >> VP8_BYTE_BITS) -
				 VP8_RED_OFFSET) >>
				VP8_COLOR_SHIFT);
			pixels[VP8_GREEN] = vp8_pixel(
				(light -
				 ((VP8_CB_GREEN * blue) >> VP8_BYTE_BITS) -
				 ((VP8_CR_GREEN * red) >> VP8_BYTE_BITS) +
				 VP8_GREEN_OFFSET) >>
				VP8_COLOR_SHIFT);
			pixels[VP8_BLUE] = vp8_pixel(
				(light +
				 ((VP8_CB_BLUE * blue) >> VP8_BYTE_BITS) -
				 VP8_BLUE_OFFSET) >>
				VP8_COLOR_SHIFT);
			pixels += VP8_RGB_BYTES;
		}
		luma += frame->planes[VP8_LUMA].stride;
	}
}

MUST_CHECK result_status image_vp8_decode(const uint8_t *bytes,
					  size_t byte_count,
					  struct image_rgb *image_out)
{
	static const uint8_t signature[VP8_SIGNATURE_BYTES] = { 0x9d, 1, 0x2a };
	if (!bytes || !image_out || byte_count <= VP8_HEADER_BYTES ||
	    byte_count > IMAGE_MAX_BYTES)
		return STATUS_INVALID_ARGUMENT;
	unsigned tag = vp8_u24(bytes);
	unsigned control_bytes = tag >> VP8_SIZE_SHIFT;
	unsigned width = vp8_u16(bytes + VP8_WIDTH_OFFSET) & VP8_DIMENSION_MASK;
	unsigned height = vp8_u16(bytes + VP8_HEIGHT_OFFSET) &
			  VP8_DIMENSION_MASK;
	if ((tag & (VP8_INTER_FRAME | VP8_VERSION_RESERVED | VP8_SHOW_FRAME)) !=
		    VP8_SHOW_FRAME ||
	    memcmp(bytes + VP8_TAG_BYTES, signature, sizeof(signature)) != 0 ||
	    width > IMAGE_MAX_DIMENSION || height > IMAGE_MAX_DIMENSION ||
	    width * height > IMAGE_MAX_PIXELS ||
	    control_bytes >= byte_count - VP8_HEADER_BYTES)
		return STATUS_INVALID_ARGUMENT;
	struct vp8_frame frame = {
		.columns = ((int)width + VP8_LUMA_SIZE - 1) / VP8_LUMA_SIZE,
		.rows = ((int)height + VP8_LUMA_SIZE - 1) / VP8_LUMA_SIZE,
		.control =
			vp8_partition(bytes + VP8_HEADER_BYTES, control_bytes)
	};
	if (!vp8_header_read(&frame.header, &frame.control))
		return STATUS_INVALID_ARGUMENT;
	size_t start = VP8_HEADER_BYTES + control_bytes;
	if (!vp8_partitions(&frame, bytes + start, byte_count - start) ||
	    frame.columns <= 0 || frame.rows <= 0)
		return STATUS_INVALID_ARGUMENT;

	/* Fourteen-bit dimensions bound row and column counts at 1024.
	 * At most 32 Mi visible pixels plus < 0.5 Mi padding. Each padded
	 * macroblock holds 384 plane bytes and a byte of loop-filter data.
	 * With the RGB result and the context row, peak is under 146 MiB. */
	size_t blocks = (size_t)frame.columns * (size_t)frame.rows;
	size_t samples = blocks * VP8_LUMA_SIZE * VP8_LUMA_SIZE;
	size_t chroma = blocks * VP8_CHROMA_SIZE * VP8_CHROMA_SIZE;
	size_t scratch = samples + VP8_PAIR * chroma + blocks;
	size_t visible = (size_t)width * height * VP8_RGB_BYTES;
	if (scratch + visible > IMAGE_MAX_DECOMPRESSED_BYTES)
		return STATUS_INVALID_ARGUMENT;
	uint8_t *planes = FAULT_POINT(vp8_planes) ? NULL : malloc(scratch);
	frame.above = FAULT_POINT(vp8_contexts) ? NULL :
						  calloc((size_t)frame.columns,
							 sizeof(*frame.above));
	result_status status = STATUS_OUT_OF_MEMORY;
	if (!planes || !frame.above)
		goto finish;
	frame.planes[VP8_LUMA] =
		(struct vp8_plane){ planes, frame.columns * VP8_LUMA_SIZE,
				    VP8_LUMA_SIZE };
	frame.planes[VP8_CB] =
		(struct vp8_plane){ planes + samples,
				    frame.columns * VP8_CHROMA_SIZE,
				    VP8_CHROMA_SIZE };
	frame.planes[VP8_CR] =
		(struct vp8_plane){ planes + samples + chroma,
				    frame.columns * VP8_CHROMA_SIZE,
				    VP8_CHROMA_SIZE };
	frame.filters = planes + samples + VP8_PAIR * chroma;
	for (int row = 0; row < frame.rows; ++row) {
		struct vp8_context left = { 0 };
		for (int column = 0; column < frame.columns; ++column) {
			if (!vp8_macroblock(&frame, &left, column, row)) {
				status = STATUS_INVALID_ARGUMENT;
				goto finish;
			}
		}
	}
	if (frame.header.filter)
		for (int row = 0; row < frame.rows; ++row)
			for (int column = 0; column < frame.columns; ++column)
				vp8_filter_macroblock(&frame, column, row);
	uint8_t *pixels = FAULT_POINT(vp8_rgb) ? NULL : malloc(visible);
	if (!pixels)
		goto finish;
	vp8_rgb(&frame, (int)width, (int)height, pixels);
	*image_out = (struct image_rgb){ pixels, width, height };
	status = STATUS_OK;
finish:
	free(frame.above);
	free(planes);
	return status;
}
