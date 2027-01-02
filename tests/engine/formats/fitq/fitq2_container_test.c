/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * fitq2_container_test: a FITQ 2.0 folder's reader (fitq2_container.h) on a small folder of our own: a record of each
 * kind, two shards of which the second is not there. The texts, their digests and what the changed records' digest
 * becomes come from a writer of ours in Python (26 Dec 2026), whose reader agrees with every folder of the format's
 * conformance vectors; the test signs each manifest itself. Shown:
 *   - every field of every record, every part's place in its shard, the shards and the meta values the engine reads;
 *   - each rule's refusal, by one change of the manifest or of the first shard's header, with its status and its line,
 *     and the changes that stay legal (another A8 block, none, no input sign for a matrix without a rotation);
 *   - a folder without a manifest, a shard that is a folder, one of another size;
 *   - a read and an allocation that fail, one after the other (the checking builds' fault points), after which the
 *     container is as it was.
 * A failure is one line on the standard error.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine/storage/replicas/replicas.h"
#include "engine/storage/replicas/storage_prepare.h"
#include "support/engram_pack.h"
#include "common/hooks.h"
#include "common/sha256.h"
#include "engine/formats/fitq/fitq2_container.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define TEXT_BYTES 4096u /* of a manifest or a header with a change in it */
#define FOLDER_BYTES 1024u
#define PATH_BYTES (FOLDER_BYTES + 64u) /* and a file's name */
#define SHARD_BYTES 16384u
#define DATA_START 768u /* the first shard's, behind its header */
#define HEADER_LENGTH_BYTES 8u
#define DIGEST_DIGITS 64u
#define NOWHERE UINT64_MAX /* a part's offset in the absent shard */
#define MOST_CALLS 64u /* of a fault point while a folder opens */
#define LEAST_READS 3u /* the manifest, the header's length, the header */
#define LEAST_ALLOCATIONS 7u /* two texts, five tables */
#define FOLDER_MODE 0700
#define MANIFEST_FILE "fitq_manifest.json"
#define FIRST_SHARD "model-00001-of-00002.safetensors"
#define SECOND_SHARD "model-00002-of-00002.safetensors"
#define SIGNATURE_KEY "\"signature\":\""
#define UNTOUCHED 77u
#define FIRST_SHARD_BYTE 0x11u /* of the shards' digests */
#define SECOND_SHARD_BYTE 0x22u
#define WEIGHTS_BYTE 0xe5u /* the first of STATED_WEIGHTS */

static const char manifest_text[] =
	"{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"model\":{\"config_sha256\":\"00\","
	"\"model_type\":\"small\"},\"names\":{\"embedding\":\"table.a\",\"experts\":\"mlp.experts\","
	"\"head\":\"head\",\"layers\":\"layers.\"},\"partial\":null,\"shards\":[{\"bytes\":16384,"
	"\"data_offset\":768,\"file\":\"model-00001-of-00002.safetensors\",\"group\":\"core\","
	"\"sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\"},"
	"{\"bytes\":16384,\"data_offset\":512,\"file\":\"model-00002-of-00002.safetensors\","
	"\"sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\"}],"
	"\"signature\":\"0000000000000000000000000000000000000000000000000000000000000000\","
	"\"snapshot\":\"2.0\","
	"\"tensor_sha256\":{\"L0.in.a\":\"a72a9a32d56aff33de9c83d19e52ae6da1f6ea1bfc7da9dbd36cbfef34f24a0d\","
	"\"head\":\"9f2e6d33a3717ee826353a404ba4618d1aeeb6879ad7936bce8ed5f46814924d\","
	"\"layers.0.w\":\"a737963adb3032eebc832221c1000f5976befc3259737e3ffdf2c24fd3117851\","
	"\"norm\":\"733859c1fc6b9331793b2952dde66f89cdd4d513d04d59d7b07bd3912098e79b\","
	"\"table.a\":\"3ce1e07785b0c8ec071b8598a902b4240991ec91b8a2538928b09c4477e90a2a\","
	"\"table.b\":\"a60fe8ec1f61a11ad123365ffe6433ffea0d27bd80f311acba4c4ed30433e882\"},"
	"\"weights_sha256\":\"e54378904efb5e77c51856a15865db4511b85e3f113e12eecc9e1e544dca29aa\"},"
	"\"tensors\":{\"L0.in.a\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":48,"
	"\"parts\":{\"bits\":\"L0.in.a.signs\"},\"role\":\"signs\",\"shape\":[48],\"shard\":0},"
	"\"head\":{\"kind\":\"plain8\",\"layer\":-1,\"parts\":{\"s_row\":\"head.s_row\",\"u8\":\"head.q\"},"
	"\"role\":\"head\",\"rot_in\":1,\"rot_out\":1,\"shape\":[32,16],\"shard\":0,\"sign_in\":null},"
	"\"layers.0.w\":{\"code\":\"fq3\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
	"\"parts\":{\"out_signs\":\"layers.0.w.out_signs\",\"s_row\":\"layers.0.w.s_row\","
	"\"streams\":\"layers.0.w.streams\"},\"role\":\"attn\",\"rot_in\":16,\"rot_out\":32,\"shape\":[32,"
	"48],\"shard\":0,\"sign_in\":\"L0.in.a\",\"tile_order\":\"input_major\","
	"\"unit\":0.14904826879501343},\"norm\":{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,"
	"\"parts\":{\"data\":\"norm\"},\"role\":\"norm\",\"shape\":[2,3,4],\"shard\":0},"
	"\"table.a\":{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{\"scale\":\"table.a.scales\","
	"\"u8\":\"table.a.q\"},\"role\":\"embedding\",\"shape\":[5,48],\"shard\":0},"
	"\"table.b\":{\"code\":\"fq6\",\"effort\":\"1x\",\"kind\":\"packedrow\",\"layer\":1,"
	"\"parts\":{\"scale\":\"table.b.scales\",\"streams\":\"table.b.streams\"},\"role\":\"table\","
	"\"shape\":[3,288],\"shard\":1,\"unit\":0.0354977548122406}},\"tile_order\":\"input_major\","
	"\"version\":2}";
static const char header_text[] =
	"{\"__metadata__\":{\"format\":\"fitq\"},\"L0.in.a.signs\":{\"dtype\":\"U32\",\"shape\":[2],"
	"\"data_offsets\":[1834,1842]},\"head.q\":{\"dtype\":\"U8\",\"shape\":[32,16],"
	"\"data_offsets\":[768,1280]},\"head.s_row\":{\"dtype\":\"F32\",\"shape\":[32],"
	"\"data_offsets\":[1280,1408]},\"layers.0.w.out_signs\":{\"dtype\":\"U32\",\"shape\":[1],"
	"\"data_offsets\":[1842,1846]},\"layers.0.w.s_row\":{\"dtype\":\"F32\",\"shape\":[32],"
	"\"data_offsets\":[1648,1776]},\"layers.0.w.streams\":{\"dtype\":\"U32\",\"shape\":[3,2,24],"
	"\"data_offsets\":[0,576]},\"norm\":{\"dtype\":\"BF16\",\"shape\":[2,3,4],\"data_offsets\":[1776,"
	"1824]},\"table.a.q\":{\"dtype\":\"U8\",\"shape\":[5,48],\"data_offsets\":[1408,1648]},"
	"\"table.a.scales\":{\"dtype\":\"F16\",\"shape\":[5],\"data_offsets\":[1824,1834]}}";

struct record_case {
	struct fitq2_record
		record; /* its parts' offsets from the data's start; its digest not here */
	unsigned char first_digest_byte;
};
static const struct record_case records[] = {
	{ { "L0.in.a",
	    NULL,
	    FITQ2_SIGNS,
	    FITQ2_CODES,
	    0,
	    0,
	    1,
	    48,
	    16,
	    1,
	    1.0f,
	    FITQ2_NO_RECORD,
	    { [FITQ2_PART_VALUES] = { 1834, 8 } },
	    { 0 } },
	  0xa7 },
	{ { "head",
	    NULL,
	    FITQ2_PLAIN8,
	    FITQ2_CODES,
	    FITQ2_NO_LAYER,
	    0,
	    32,
	    16,
	    1,
	    1,
	    1.0f,
	    FITQ2_NO_RECORD,
	    { [FITQ2_PART_VALUES] = { 768, 512 },
	      [FITQ2_PART_SCALES] = { 1280, 128 } },
	    { 0 } },
	  0x9f },
	{ { "layers.0.w",
	    NULL,
	    FITQ2_PACKED,
	    FITQ2_FQ3,
	    0,
	    0,
	    32,
	    48,
	    16,
	    32,
	    0x1.314038p-3f,
	    0,
	    { { 0, 576 }, { 1648, 128 }, { 1842, 4 } },
	    { 0 } },
	  0xa7 },
	{ { "norm",
	    "BF16",
	    FITQ2_EXACT,
	    FITQ2_CODES,
	    FITQ2_NO_LAYER,
	    0,
	    2,
	    12,
	    1,
	    1,
	    1.0f,
	    FITQ2_NO_RECORD,
	    { [FITQ2_PART_VALUES] = { 1776, 48 } },
	    { 0 } },
	  0x73 },
	{ { "table.a",
	    NULL,
	    FITQ2_INT8ROW,
	    FITQ2_CODES,
	    FITQ2_NO_LAYER,
	    0,
	    5,
	    48,
	    1,
	    1,
	    1.0f,
	    FITQ2_NO_RECORD,
	    { [FITQ2_PART_VALUES] = { 1408, 240 },
	      [FITQ2_PART_SCALES] = { 1824, 10 } },
	    { 0 } },
	  0x3c },
	{ { "table.b",
	    NULL,
	    FITQ2_PACKEDROW,
	    FITQ2_FQ6,
	    1,
	    1,
	    3,
	    288,
	    1,
	    1,
	    0x1.22cc3p-5f,
	    FITQ2_NO_RECORD,
	    { [FITQ2_PART_VALUES] = { NOWHERE, 648 },
	      [FITQ2_PART_SCALES] = { NOWHERE, 6 } },
	    { 0 } },
	  0xa6 },
};

#define PACKED_MILLIBITS \
	3000u /* layers.0.w alone: 576 bytes of 32 x 48 values */

/* One change: the first place of a text, in the manifest or in the first shard's header, becomes another. weights: the
 * digest of the records after it, where the change is to come past that check. */
struct change_case {
	const char *from, *to;
	result_status status;
	const char *line; /* what the refusal's line holds */
	const char *weights;
	bool in_header, is_unsigned;
	uint32_t a8_block_size; /* of a folder that stays legal */
};
#define WEIGHTS_KEY "\"weights_sha256\":\""
#define STATED_WEIGHTS \
	"e54378904efb5e77c51856a15865db4511b85e3f113e12eecc9e1e544dca29aa"
static const struct change_case changes[] = {
	/* legal */
	{ .from = "\"a8_block_size\":128", .to = "\"a8_block_size\":null" },
	{ .from = "\"a8_block_size\":128,", .to = "", .a8_block_size = 128 },
	{ .from = "\"a8_block_size\":128",
	  .to = "\"a8_block_size\":16",
	  .a8_block_size = 16 },
	{ .from = "\"partial\":null,",
	  .to = "\"partial\":null,\"required_features\":[],",
	  .a8_block_size = 128 },
	{ .from = ",\"sign_in\":null",
	  .to = "",
	  .a8_block_size = 128,
	  .weights =
		  "4d6c3388a2ccac59dcc4404b6ac90dce7e039deae808f5ee8798eb52e443551f" },
	{ .from = "{\"__metadata__\":{\"format\":\"fitq\"},\"L0.in.a.signs\":{\"dtype\":\"U32\",\"shape\":[2],"
		  "\"data_offsets\":[1834,1842]},",
	  .to = "{\"L0.in.a.signs\":{\"shape\":[2],\"data_offsets\":[1834,1842],\"dtype\":\"U32\"},"
		"\"__metadata__\":{\"format\":\"fitq\"},",
	  .in_header = true,
	  .a8_block_size = 128 },
	{ .from = "\"head.q\":{\"dtype\":\"U8\",\"shape\":[32,16],\"data_offsets\":[768,1280]},"
		  "\"head.s_row\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}",
	  .to = "\"head.s_row\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},"
		"\"head.q\":{\"dtype\":\"U8\",\"shape\":[32,16],\"data_offsets\":[768,1280]}",
	  .in_header = true,
	  .a8_block_size = 128 },
	/* the manifest */
	{ .from = "\"snapshot\":\"2.0\"",
	  .to = "\"snapshot\":\"2.1\"",
	  .is_unsigned = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "signature does not hold" },
	{ .from = "\"version\":2}",
	  .to = "\"version\":2",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "is no JSON text" },
	{ .from = "\"version\":2",
	  .to = "\"version\":1",
	  .status = STATUS_UNSUPPORTED,
	  .line = "container version 2" },
	{ .from = "\"tile_order\":\"input_major\",\"version\"",
	  .to = "\"tile_order\":\"output_major\",\"version\"",
	  .status = STATUS_UNSUPPORTED,
	  .line = "container version 2" },
	{ .from = "\"tile_order\":\"input_major\",\"version\":2",
	  .to = "\"tile_order\":\"input_major\",\"version\":2,\"x\":1",
	  .status = STATUS_UNSUPPORTED,
	  .line = "holds the key x" },
	{ .from = "\"partial\":null",
	  .to = "\"partial\":{\"of\":2}",
	  .status = STATUS_UNSUPPORTED,
	  .line = "a part of a model" },
	{ .from = ",\"weights_sha256\"",
	  .to = ",\"trim\":{\"layers\":1},\"weights_sha256\"",
	  .status = STATUS_UNSUPPORTED,
	  .line = "a part of a model" },
	{ .from = "\"partial\":null,",
	  .to = "\"partial\":null,\"required_features\":[\"x\"],",
	  .status = STATUS_UNSUPPORTED,
	  .line = "meta.required_features" },
	{ .from = "\"snapshot\"",
	  .to = "\"sizes\":{},\"snapshot\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "holds sizes or stats" },
	{ .from = "\"partial\":null,",
	  .to = "",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "lacks a key of version 2" },
	{ .from = "\"head\":\"head\",",
	  .to = "",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "meta.names lacks head" },
	{ .from = "\"a8_block_size\":128",
	  .to = "\"a8_block_size\":24",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "a8_block_size is no power of two" },
	{ .from = "\"a8_block_size\":128",
	  .to = "\"a8_block_size\":8",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "a8_block_size is no power of two" },
	{ .from = "\"file\":\"model-00001",
	  .to = "\"file\":\"../model-00001",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 0" },
	{ .from = "\"file\":\"model-00002",
	  .to = "\"file\":\"other/model-00002",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 1" },
	{ .from = "\"data_offset\":768",
	  .to = "\"data_offset\":700",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 0" },
	{ .from = "\"sha256\":\"11",
	  .to = "\"sha256\":\"1x",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 0" },
	{ .from = "\"bytes\":16384",
	  .to = "\"bytes\":16000",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 0" },
	{ .from = "\"bytes\":16384",
	  .to = "\"bytes\":32768",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "holds 16384 bytes, the manifest gives it 32768" },
	{ .from = "\"data_offset\":768",
	  .to = "\"data_offset\":1024",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "does not end at the manifest's data_offset" },
	{ .from = "\"file\":\"model-00001",
	  .to = "\"file\":\".model-00001",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "shard 0" },
	/* the records */
	{ .from = "\"kind\":\"packed\"",
	  .to = "\"kind\":\"packed4row\"",
	  .status = STATUS_UNSUPPORTED,
	  .line = "layers.0.w: the kind packed4row" },
	{ .from = "\"code\":\"fq3\"",
	  .to = "\"code\":\"t3\"",
	  .status = STATUS_UNSUPPORTED,
	  .line = "layers.0.w: the code t3" },
	{ .from = "\"kind\":\"plain8\"",
	  .to = "\"group\":\"x\",\"kind\":\"plain8\"",
	  .status = STATUS_UNSUPPORTED,
	  .line = "holds the key group" },
	{ .from = "\"kind\":\"plain8\"",
	  .to = "\"code\":\"fq3\",\"kind\":\"plain8\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "has not the keys of the kind plain8" },
	{ .from = "\"tile_order\":\"input_major\",\"unit\"",
	  .to = "\"unit\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "has not the keys of the kind packed" },
	{ .from = "\"tile_order\":\"input_major\",\"unit\"",
	  .to = "\"tile_order\":\"output_major\",\"unit\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "tile_order is not input_major" },
	{ .from = "\"layer\":1,",
	  .to = "\"layer\":1,\"layer\":1,",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "the key layer is out of the canonical order" },
	{ .from = "\"norm\":{\"dtype\"",
	  .to = "\"able\":{\"dtype\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "able: out of the canonical order" },
	{ .from = ",\"table.b\":\"a60fe8ec1f61a11ad123365ffe6433ffea0d27bd80f311acba4c4ed30433e882\"",
	  .to = "",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "table.b: out of the canonical order, or without a digest" },
	{ .from = "\"tensor_sha256\":{",
	  .to = "\"tensor_sha256\":{\"A\":\"\",",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "L0.in.a: out of the canonical order, or without a digest" },
	{ .from = "\"shape\":[32,16]",
	  .to = "\"shape\":[32,24]",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "head: its shape is not whole tiles" },
	{ .from = "\"shape\":[32,16]",
	  .to = "\"shape\":[32,16,1]",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "head: its layer, shape" },
	{ .from = "\"shape\":[32,16]",
	  .to = "\"shape\":[32]",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "head: its shape has not two dimensions" },
	{ .from = "\"rot_out\":32",
	  .to = "\"rot_out\":64",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "a rotation does not divide its shape" },
	{ .from = "\"rot_in\":16",
	  .to = "\"rot_in\":1",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "a sign_in goes with an input rotation" },
	{ .from = "\"n\":48",
	  .to = "\"n\":32",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "none of a sign vector" },
	{ .from = "\"shape\":[3,288]",
	  .to = "\"shape\":[3,264]",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "table.b: its rows make no rings" },
	{ .from = "\"shard\":1",
	  .to = "\"shard\":2",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "table.b: its layer, shape, shard" },
	{ .from = "\"out_signs\":\"layers.0.w.out_signs\",",
	  .to = "",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "its part out_signs is missing or unknown" },
	{ .from = "{\"s_row\":\"head.s_row\"",
	  .to = "{\"out_signs\":\"x\",\"s_row\":\"head.s_row\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "head: its part out_signs is missing or unknown" },
	{ .from = "0.14904826879501343",
	  .to = "0.149048268795",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: its layer, shape, shard, dtype, unit" },
	{ .from = "0.14904826879501343",
	  .to = "-0.14904826879501343",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: its layer, shape, shard, dtype, unit" },
	{ .from = "0.14904826879501343",
	  .to = "1.401298464324817e-45",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: its layer, shape, shard, dtype, unit" },
	{ .from = "0.14904826879501343",
	  .to = "0.14904828369617462",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "weights_sha256 does not hold" },
	{ .from = "\"effort\":\"1x\"",
	  .to = "\"effort\":\"2x\"",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "weights_sha256 does not hold" },
	{ .from = "\"sign_in\":\"L0.in.a\"",
	  .to = "\"sign_in\":\"table.a\"",
	  .status = STATUS_CORRUPT_PACK,
	  .weights =
		  "fb927e8159a68c216ad8286dea43054a6f23b83dffd5be862477113acb3ef5bb",
	  .line = "layers.0.w: its sign_in names no sign vector" },
	{ .from = "\"rot_in\":16",
	  .to = "\"rot_in\":8",
	  .status = STATUS_CORRUPT_PACK,
	  .weights =
		  "84453069b7080b88008ab9f983ac1dd4e49329dbaddc66ddb079bafa75274b64",
	  .line = "layers.0.w: its sign_in names no sign vector" },
	{ .from = "\"rot_out\":32,\"shape\":[32,48]",
	  .to = "\"rot_out\":32,\"shape\":[32,64]",
	  .status = STATUS_CORRUPT_PACK,
	  .weights =
		  "c96af7840bd1b275ce65b05f214a45410252697f0f9c6f48c39c172d370aea2a",
	  .line = "layers.0.w: its sign_in names no sign vector" },
	{ .from = "\"head\":\"9f2e",
	  .to = "\"hear\":\"9f2e",
	  .status = STATUS_CORRUPT_PACK,
	  .line = "head: out of the canonical order, or without a digest" },
	{ .from = "80f311acba4c4ed30433e882\"",
	  .to = "80f311acba4c4ed30433e882\",\"table.c\":\""
		"a60fe8ec1f61a11ad123365ffe6433ffea0d27bd80f311acba4c4ed30433e882\"",
	  .status = STATUS_CORRUPT_PACK,
	  .weights =
		  "0b863e8eee12143d136773fddad598526953ae9eae0cd8eb54b83466d89b3a39",
	  .line = "weights_sha256 does not hold" },
	/* the first shard's header */
	{ .from = "\"BF16\"",
	  .to = "\"F16\"",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "norm: norm in " FIRST_SHARD
		  " has not the dtype, shape and place" },
	{ .from = "[3,2,24]",
	  .to = "[2,3,24]",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: layers.0.w.streams in " },
	{ .from = "[1834,1842]",
	  .to = "[1834,1850]",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "L0.in.a: L0.in.a.signs in " },
	{ .from = "[0,576]",
	  .to = "[64,640]",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: layers.0.w.streams in " },
	{ .from = "[1842,1846]",
	  .to = "[15616,15620]",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "layers.0.w: layers.0.w.out_signs in " },
	{ .from = "\"table.a.q\"",
	  .to = "\"table.a.p\"",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "table.a: table.a.q in " },
	{ .from = "\"head.s_row\"",
	  .to = "\"head.q\"",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "tensor head.q is stored twice" },
	{ .from = "{\"__metadata__\"",
	  .to = "[\"__metadata__\"",
	  .in_header = true,
	  .status = STATUS_CORRUPT_PACK,
	  .line = "its header is no JSON object" },
};

static int failures = 0;

static bool expect(bool condition, const char *what, const char *which)
{
	if (!condition) {
		failures++;
		(void)fprintf(stderr, "fitq2_container_test FAILED: %s: %s\n",
			      which, what);
	}
	return condition;
}

/* ---- the folder ---- */

/* text with the first place of from made to */
static bool changed_text(const char *text, const char *from, const char *to,
			 char changed[TEXT_BYTES])
{
	const char *const at = strstr(text, from);
	const int bytes = at == NULL ? -1 :
				       snprintf(changed, TEXT_BYTES, "%.*s%s%s",
						(int)(at - text), text, to,
						at + strlen(from));
	return bytes >= 0 && (size_t)bytes < TEXT_BYTES;
}

/* The digest of a manifest whose signature is zeros, written there */
static bool sign(char manifest[TEXT_BYTES])
{
	unsigned char digest[SHA256_DIGEST_BYTES];
	char *const at = strstr(manifest, SIGNATURE_KEY);
	if (at == NULL ||
	    sha256_of(manifest, strlen(manifest), digest) != STATUS_OK)
		return false;
	for (uint32_t byte = 0; byte < SHA256_DIGEST_BYTES; byte++) {
		char digits[sizeof("00")];
		(void)snprintf(digits, sizeof(digits), "%02x", digest[byte]);
		memcpy(at + sizeof(SIGNATURE_KEY) - 1u +
			       (size_t)byte * (sizeof(digits) - 1u),
		       digits, sizeof(digits) - 1u);
	}
	return true;
}

static bool file_write(const char *folder, const char *name, const void *bytes,
		       size_t count)
{
	char path[PATH_BYTES];
	(void)snprintf(path, sizeof(path), "%s/%s", folder, name);
	FILE *const file = fopen(path, "wb");
	if (file == NULL)
		return false;
	const bool is_written = fwrite(bytes, 1, count, file) == count;
	return fclose(file) == 0 && is_written;
}

/* The two files: the manifest as given, the first shard with its header filled up with spaces to the data */
static bool folder_write(const char *folder, const char *manifest,
			 const char *header)
{
	static unsigned char shard[SHARD_BYTES];
	const uint64_t header_bytes = DATA_START - HEADER_LENGTH_BYTES;
	const size_t text_bytes = strlen(header);
	if (text_bytes > header_bytes)
		return false;
	memset(shard, 0, sizeof(shard));
	memcpy(shard, &header_bytes, sizeof(header_bytes));
	for (size_t at = 0; at < header_bytes; at++)
		shard[HEADER_LENGTH_BYTES + at] =
			at < text_bytes ? (unsigned char)header[at] : ' ';
	return file_write(folder, MANIFEST_FILE, manifest, strlen(manifest)) &&
	       file_write(folder, FIRST_SHARD, shard, sizeof(shard));
}

/* ---- the checks ---- */

/* An open that is to fail: its status, its line, and a container left as it was */
static void expect_refusal(const char *folder, const char *which,
			   result_status status, const char *line)
{
	struct fitq2_container container = { .record_count = UNTOUCHED };
	char problem[FITQ2_PROBLEM_BYTES] = "";
	const result_status found =
		fitq2_container_open(folder, NULL, &container, problem);
	if (!expect(found == status, "its status", which) ||
	    !expect(strstr(problem, line) != NULL, "its line", which))
		(void)fprintf(stderr, "\t%s, \"%s\"\n\twanted %s, \"%s\"\n",
			      status_text(found), problem, status_text(status),
			      line);
	expect(container.record_count == UNTOUCHED &&
		       container.manifest == NULL,
	       "the container is untouched", which);
	if (found == STATUS_OK)
		fitq2_container_close(&container);
}

#define SMALL_WIDTH 32u
/* One layer of one expert, down and gate_up sharing the input signs. The same signed manifest must fail
 * when the model expects another layer or another expert. */
static void check_experts(const char *folder)
{
	static const char header[] =
		"{\"d\":{\"data_offsets\":[256,768],\"dtype\":\"U32\",\"shape\":[2,2,32]},\"ds\":{\"data_offsets"
		"\":[768,896],\"dtype\":\"F32\",\"shape\":[32]},\"g\":{\"data_offsets\":[1024,2048],\"dtype\":\"U"
		"32\",\"shape\":[2,4,32]},\"gs\":{\"data_offsets\":[2048,2304],\"dtype\":\"F32\",\"shape\":[64]}"
		",\"sg\":{\"data_offsets\":[0,4],\"dtype\":\"U32\",\"shape\":[1]}}";
	char manifest[TEXT_BYTES] =
		"{\"format\":\"FITQ\",\"meta\":{\"names\":{\"embedding\":\"embed\",\"experts\":\"mlp.experts\",\"hea"
		"d\":\"head\",\"layers\":\"layers.\"},\"partial\":{\"layers\":[0]},\"shards\":[{\"bytes\":16384,\"d"
		"ata_offset\":768,\"file\":\"model-00001-of-00002.safetensors\",\"sha256\":\"00000000000000"
		"00000000000000000000000000000000000000000000000000\"}],\"signature\":\"000000000000000"
		"0000000000000000000000000000000000000000000000000\",\"snapshot\":\"2.0\",\"tensor_sha256"
		"\":{\"L0.in\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"lay"
		"ers.0.mlp.experts.0.down\":\"0000000000000000000000000000000000000000000000000000000"
		"000000000\",\"layers.0.mlp.experts.0.gate_up\":\"0000000000000000000000000000000000000"
		"000000000000000000000000000\"},\"weights_sha256\":\"727847acd9703dc578fe5d8ccf6ddc4ae6"
		"32d8d642fcd2deede520de97157261\"},\"tensors\":{\"L0.in\":{\"block\":32,\"kind\":\"signs\",\"la"
		"yer\":0,\"n\":32,\"parts\":{\"bits\":\"sg\"},\"role\":\"signs\",\"shape\":[32],\"shard\":0},\"layers"
		".0.mlp.experts.0.down\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"part"
		"s\":{\"s_row\":\"ds\",\"streams\":\"d\"},\"role\":\"experts\",\"rot_in\":32,\"rot_out\":1,\"shape\":["
		"32,32],\"shard\":0,\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":0.25},\"layers"
		".0.mlp.experts.0.gate_up\":{\"code\":\"fq4\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"p"
		"arts\":{\"s_row\":\"gs\",\"streams\":\"g\"},\"role\":\"experts\",\"rot_in\":32,\"rot_out\":1,\"shape"
		"\":[64,32],\"shard\":0,\"sign_in\":\"L0.in\",\"tile_order\":\"input_major\",\"unit\":0.25}},\"ti"
		"le_order\":\"input_major\",\"version\":2}";
	struct fitq2_expert_shape shape = { .module = "mlp.experts",
					    .layers = 1,
					    .per_layer = 1,
					    .hidden = SMALL_WIDTH,
					    .inner = SMALL_WIDTH };
	struct fitq2_container container = { 0 };
	char problem[FITQ2_PROBLEM_BYTES] = "";
	expect(sign(manifest) && folder_write(folder, manifest, header),
	       "signed files", "experts");
	expect_refusal(folder, "without a model", STATUS_UNSUPPORTED,
		       "meta.partial");
	if (expect(fitq2_container_open(folder, &shape, &container, problem) ==
			   STATUS_OK,
		   "complete experts", problem))
		fitq2_container_close(&container);
	shape.layers++;
	expect(fitq2_container_open(folder, &shape, &container, problem) ==
			       STATUS_UNSUPPORTED &&
		       strstr(problem, "expected layer 1") != NULL,
	       "missing layer", problem);
	shape.layers--;
	shape.per_layer++;
	expect(fitq2_container_open(folder, &shape, &container, problem) ==
			       STATUS_CORRUPT_PACK &&
		       strstr(problem, "layers.0.mlp.experts.1.down") != NULL,
	       "missing tensor", problem);
	shape.per_layer--;
	shape.inner++;
	expect(fitq2_container_open(folder, &shape, &container, problem) ==
			       STATUS_CORRUPT_PACK &&
		       strstr(problem, "layers.0.mlp.experts.0.down") != NULL,
	       "wrong shape", problem);
}

static bool same_text(const char *first, const char *second)
{
	return first == NULL || second == NULL ? first == second :
						 strcmp(first, second) == 0;
}

static void check_record(const struct fitq2_container *container,
			 uint32_t index)
{
	const struct fitq2_record *const wanted = &records[index].record,
					 *const found =
						 &container->records[index];
	const char *const name = wanted->name;
	expect(same_text(found->name, name) &&
		       same_text(found->dtype, wanted->dtype),
	       "its name and dtype", name);
	expect(found->kind == wanted->kind && found->code == wanted->code,
	       "its kind and code", name);
	expect(found->layer == wanted->layer && found->shard == wanted->shard,
	       "its layer and shard", name);
	expect(found->outputs == wanted->outputs &&
		       found->inputs == wanted->inputs,
	       "its shape", name);
	expect(found->rot_in == wanted->rot_in &&
		       found->rot_out == wanted->rot_out &&
		       found->sign_in == wanted->sign_in,
	       "its rotations and input signs", name);
	expect(found->unit >= wanted->unit && found->unit <= wanted->unit,
	       "its unit", name);
	expect(found->sha256[0] == records[index].first_digest_byte,
	       "its digest", name);
	for (uint32_t part = 0; part < FITQ2_PARTS; part++) {
		const struct fitq2_place place = wanted->parts[part];
		const uint64_t offset = place.byte_offset == NOWHERE ||
							place.byte_count == 0 ?
						0 :
						DATA_START + place.byte_offset;
		expect(found->parts[part].byte_count == place.byte_count &&
			       found->parts[part].byte_offset == offset,
		       "a part's place", name);
	}
	expect(fitq2_container_find(container, name) == found,
	       "found by its name", name);
}

static void check_folder(const char *folder)
{
	static const char *const none[] = { "", "L0.in", "head.q", "table.c" };
	struct fitq2_container container = { 0 };
	char problem[FITQ2_PROBLEM_BYTES] = "";
	if (!expect(fitq2_container_open(folder, NULL, &container, problem) ==
			    STATUS_OK,
		    problem, "the folder"))
		return;
	if (expect(container.record_count == COUNT_OF(records), "its records",
		   "the folder"))
		for (uint32_t index = 0; index < COUNT_OF(records); index++)
			check_record(&container, index);
	if (expect(container.shard_count == 1u + 1u, "its shards",
		   "the folder")) {
		const struct fitq2_shard *const shards = container.shards;
		expect(same_text(shards[0].file_name, FIRST_SHARD) &&
			       same_text(shards[1].file_name, SECOND_SHARD) &&
			       shards[0].is_present && !shards[1].is_present &&
			       shards[0].byte_count == SHARD_BYTES &&
			       shards[0].sha256[0] == FIRST_SHARD_BYTE &&
			       shards[1].sha256[SHA256_DIGEST_BYTES - 1u] ==
				       SECOND_SHARD_BYTE,
		       "the shards' files, sizes, digests and presence",
		       "the folder");
	}
	expect(container.a8_block_size == changes[1].a8_block_size &&
		       same_text(container.model_type, "small") &&
		       container.weights_sha256[0] == WEIGHTS_BYTE,
	       "the meta values", "the folder");
	expect(fitq2_container_millibits(&container) == PACKED_MILLIBITS &&
		       fitq2_container_millibits(&(struct fitq2_container){
			       .record_count = 0 }) == 0,
	       "the bits a weight of its matrices in a code", "the folder");
	for (uint32_t index = 0; index < COUNT_OF(none); index++)
		expect(fitq2_container_find(&container, none[index]) == NULL,
		       "no record", none[index]);
	fitq2_container_close(&container);
	expect(container.manifest == NULL && container.records == NULL,
	       "closed", "the folder");
	fitq2_container_close(&container);
	fitq2_container_close(NULL);
}

static void check_change(const char *folder, const struct change_case *change)
{
	char changed[TEXT_BYTES], weighed[TEXT_BYTES];
	const char *manifest = manifest_text;
	if (!expect(changed_text(change->in_header ? header_text :
						     manifest_text,
				 change->from, change->to, changed),
		    "the change's place", change->from))
		return;
	if (!change->in_header)
		manifest = changed;
	const char *const weights = change->weights != NULL ? change->weights :
							      STATED_WEIGHTS;
	if (!expect(changed_text(manifest, STATED_WEIGHTS, weights, weighed) &&
			    (change->is_unsigned || sign(weighed)) &&
			    folder_write(folder, weighed,
					 change->in_header ? changed :
							     header_text),
		    "the folder's files", change->to))
		return;
	if (change->status != STATUS_OK) {
		expect_refusal(folder, change->to, change->status,
			       change->line);
		return;
	}
	struct fitq2_container container = { 0 };
	char problem[FITQ2_PROBLEM_BYTES] = "";
	if (expect(fitq2_container_open(folder, NULL, &container, problem) ==
			   STATUS_OK,
		   problem, change->to))
		expect(container.a8_block_size == change->a8_block_size,
		       "its A8 block", change->to);
	fitq2_container_close(&container);
}

#if CHECKING_HOOKS_ENABLED
/* Every call of a fault point in turn, until an open reaches it no more */
static void check_faults(const char *folder, const char *point,
			 result_status status, uint32_t least_calls)
{
	uint32_t call = 1;
	for (; call < MOST_CALLS; call++) {
		struct fitq2_container container = { .record_count =
							     UNTOUCHED };
		char problem[FITQ2_PROBLEM_BYTES] = "";
		expect(fault_arm(point, call), "a fault is armed", point);
		const result_status found =
			fitq2_container_open(folder, NULL, &container, problem);
		if (fault_disarm() < call) {
			expect(found == STATUS_OK, "an open without the fault",
			       point);
			fitq2_container_close(&container);
			break;
		}
		expect(found == status && problem[0] != '\0' &&
			       container.record_count == UNTOUCHED &&
			       container.manifest == NULL,
		       "a refusal with its line, the container untouched",
		       point);
	}
	expect(call > least_calls && call < MOST_CALLS,
	       "the calls of the fault point", point);
}
#endif

static void check_files(const char *folder)
{
	char path[PATH_BYTES], manifest[TEXT_BYTES],
		problem[FITQ2_PROBLEM_BYTES];
	struct fitq2_container container = { 0 };
	expect(fitq2_container_open(NULL, NULL, &container, problem) ==
			       STATUS_INVALID_ARGUMENT &&
		       fitq2_container_open(folder, NULL, NULL, problem) ==
			       STATUS_INVALID_ARGUMENT &&
		       fitq2_container_open(folder, NULL, &container, NULL) ==
			       STATUS_INVALID_ARGUMENT,
	       "no argument may be absent", "open");
	(void)snprintf(manifest, sizeof(manifest), "%s", manifest_text);
	expect(sign(manifest) && folder_write(folder, manifest, header_text),
	       "the folder's files", "the folder");
	check_folder(folder);
#if CHECKING_HOOKS_ENABLED
	check_faults(folder, "fitq2_container_read", STATUS_INPUT_OUTPUT_ERROR,
		     LEAST_READS);
	check_faults(folder, "fitq2_container_memory", STATUS_OUT_OF_MEMORY,
		     LEAST_ALLOCATIONS);
#endif
	(void)snprintf(path, sizeof(path), "%s/" FIRST_SHARD, folder);
	expect(unlink(path) == 0 && mkdir(path, FOLDER_MODE) == 0,
	       "a folder at a shard's place", "the shard");
	expect_refusal(folder, "a folder at a shard's place",
		       STATUS_INPUT_OUTPUT_ERROR, "cannot be opened as a file");
	expect(rmdir(path) == 0, "the folder removed", "the shard");
	(void)snprintf(path, sizeof(path), "%s/" MANIFEST_FILE, folder);
	expect(unlink(path) == 0, "the manifest removed", "the folder");
	expect_refusal(folder, "no manifest", STATUS_INPUT_OUTPUT_ERROR,
		       "holds no " MANIFEST_FILE);
}

/* Re-sign the existing fixture with the actual shard digest. The absent second shard
 * holds its only packed table. It must not be copied or advertised as available. */
#define CREATE_ONLY_WORDS 2
#define PLAN_EXIT 2
static bool folder_command(const char *mount, char *folder, const char *action,
			   const char *option, int expected)
{
	char tool[] = "anemone", command[] = "replicas",
	     floor[] = "--replica_floor_percent=0",
	     workers[] = "--copy_workers=1";
	char verb[TEXT_BYTES], flag[TEXT_BYTES];
	(void)snprintf(verb, sizeof(verb), "%s", action);
	(void)snprintf(flag, sizeof(flag), "%s", option);
	char *words[] = { tool, command, verb, folder, flag, floor, workers };
	FILE *mounts = tmpfile();
	if (mounts == NULL)
		return false;
	(void)fprintf(mounts, "/dev/fixture %s ext4 rw 0 0\n", mount);
	int argc = (int)COUNT_OF(words);
	if (strcmp(action, "create") != 0)
		argc -= CREATE_ONLY_WORDS;
	bool good = fseek(mounts, 0, SEEK_SET) == 0 &&
		    replicas_command(argc, words, mounts) == expected;
	(void)fclose(mounts);
	return expect(good, action, option);
}
static void search_copy(const char *mount, const char *folder,
			uint32_t expected)
{
	char digest[SHA256_HEX_BYTES], paths[1][REPLICA_PATH_CAPACITY];
	const char *at = strstr(manifest_text, WEIGHTS_KEY);
	memcpy(digest, at + sizeof(WEIGHTS_KEY) - 1u, DIGEST_DIGITS);
	digest[DIGEST_DIGITS] = '\0';
	FILE *stream = tmpfile();
	if (stream == NULL) {
		(void)expect(false, "mount search", "copies");
		return;
	}
	(void)fprintf(stream, "/dev/fixture %s ext4 rw 0 0\n", mount);
	expect(fseek(stream, 0, SEEK_SET) == 0 &&
		       replicas_find_folders(stream, folder, digest, false,
					     paths, 1) == expected,
	       "startup search", "copies");
	(void)fclose(stream);
}
static void mixed_models(const char *mount, char *folder)
{
	char path[] = "/dev/shm/fitq-pack-XXXXXX";
	int descriptor = mkstemp(path);
	unsigned char *bytes = NULL;
	struct engram_record *tables = NULL;
	bool good = descriptor >= 0 &&
		    test_engram_pack_open(&bytes, &tables) == STATUS_OK;
	if (good) {
		struct pack_header header;
		memcpy(&header, bytes, sizeof(header));
		good = write(descriptor, bytes,
			     (size_t)header.file_byte_count) ==
		       (ssize_t)header.file_byte_count;
	}
	if (descriptor >= 0)
		good = close(descriptor) == 0 && good;
	if (expect(good, "pack beside folder", "copies")) {
		(void)folder_command(mount, folder, "create", path, 0);
		(void)folder_command(mount, path, "verify", folder, 0);
		(void)folder_command(mount, path, "delete", "--yes=1", 0);
		search_copy(mount, folder, 1);
	}
	if (descriptor >= 0)
		(void)unlink(path);
	engram_close(tables);
	free(bytes);
}
static void check_replica_folder(void)
{
	char folder[] = "/dev/shm/fitq-source-XXXXXX",
	     mount[] = "/var/tmp/fitq-copy-XXXXXX";
	if (!expect(mkdtemp(folder) != NULL && mkdtemp(mount) != NULL &&
			    setenv("HOME", "/dev/shm", 1) == 0,
		    "scratch", "copies"))
		return;
	char text[TEXT_BYTES] = { 0 }, path[PATH_BYTES];
	unsigned char shard[SHARD_BYTES], digest[SHA256_DIGEST_BYTES];
	char hex[SHA256_HEX_BYTES];
	(void)snprintf(path, sizeof(path), "%s/" FIRST_SHARD, folder);
	FILE *file = folder_write(folder, manifest_text, header_text) ?
			     fopen(path, "rb") :
			     NULL;
	bool good = file != NULL &&
		    fread(shard, 1, sizeof(shard), file) == sizeof(shard);
	if (file != NULL)
		(void)fclose(file);
	(void)snprintf(text, sizeof(text), "%s", manifest_text);
	char *at = strstr(text, "11111111");
	good = good && at != NULL &&
	       sha256_of(shard, sizeof(shard), digest) == STATUS_OK;
	if (good) {
		prepare_digest_text(digest, hex);
		memcpy(at, hex, DIGEST_DIGITS);
		good = sign(text) &&
		       file_write(folder, MANIFEST_FILE, text, strlen(text));
	}
	if (expect(good, "signed source", "copies")) {
		(void)folder_command(mount, folder, "create", "--parts=engrams",
				     EXIT_FAILURE);
		(void)folder_command(mount, folder, "create", "--plan=1", 0);
		mixed_models(mount, folder);
		(void)folder_command(mount, folder, "create", "--parts=weights",
				     0);
		(void)folder_command(mount, folder, "create", "--parts=all", 0);
		search_copy(mount, folder, 1);
		(void)folder_command(mount, folder, "list", "--json=1", 0);
		(void)folder_command(mount, folder, "verify", "--parts=weights",
				     0);
		(void)folder_command(mount, folder, "delete", "--yes=0",
				     PLAN_EXIT);
		(void)folder_command(mount, folder, "delete", "--yes=1", 0);
		search_copy(mount, folder, 0);
	}
	(void)unlink(path);
	(void)snprintf(path, sizeof(path), "%s/" MANIFEST_FILE, folder);
	(void)unlink(path);
	expect(rmdir(folder) == 0 && rmdir(mount) == 0, "cleaned", "copies");
}

int main(void)
{
	check_replica_folder();
	const char *const base = getenv("TMPDIR");
	char folder[FOLDER_BYTES], path[PATH_BYTES];
	(void)snprintf(folder, sizeof(folder), "%s/fitq2_container_XXXXXX",
		       base != NULL ? base : "/tmp");
	if (mkdtemp(folder) == NULL) {
		(void)fprintf(
			stderr,
			"fitq2_container_test FAILED: no folder for its files\n");
		return 1;
	}
	for (uint32_t index = 0; index < COUNT_OF(changes); index++)
		check_change(folder, &changes[index]);
	check_experts(folder);
	check_files(folder);
	(void)snprintf(path, sizeof(path), "%s/" FIRST_SHARD, folder);
	(void)unlink(path);
	expect(rmdir(folder) == 0, "its folder removed", "the folder");
	if (failures == 0)
		(void)printf(
			"fitq2_container_test passed: %zu records, %zu changes\n",
			COUNT_OF(records), COUNT_OF(changes));
	return failures == 0 ? 0 : 1;
}
