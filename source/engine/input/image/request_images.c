/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Bounded data URL admission and request-owned image preparation. Contract: request_images.h. */
#include "request_images.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "image_fetch.h"

#include "common/hooks.h"
#include "common/json.h"

#define JSON_QUOTES 2u
#define BASE64_GROUP_BYTES 4u
#define BASE64_MAX_PADDING 2u
#define BASE64_DIGIT_BITS 6u
#define BYTE_BITS 8u
#define BASE64_LOWER_START 26u
#define BASE64_NUMBER_START 52u
#define BASE64_PLUS 62u
#define BASE64_SLASH 63u
#define IMAGE_REFUSED 1u
#define IMAGE_FAILED 2u
#define IMAGE_MEMORY_REFUSAL \
	"a request's images exceed 2 GiB of host memory, originals and patches (IMAGE_MAX_REQUEST_BYTES)"

static uint32_t image_internal_failure(struct image_refusal *refusal)
{
	if (refusal != NULL)
		*refusal = (struct image_refusal){ .internal = true };
	return IMAGE_FAILED;
}

static uint32_t image_refuse(struct image_refusal *refusal, const char *code,
			     const char *message)
{
	*refusal = (struct image_refusal){ false, message, code };
	return IMAGE_REFUSED;
}

/* Return false only for a different part type. A recognized image without a usable source has no span, and a
 * refusal when its source names one (file IDs). Of the other members only detail is read, beside the URL (Chat) or on
 * the part (Responses); format, media_type and cache_control are ignored hints. Admission and rendering use the same
 * selection, including after the template sorts tool results. */
bool chat_image_part_read(struct json_scratch *scratch, struct json_value part,
			  struct json_value type,
			  struct chat_image_source *source)
{
	const bool typed = json_string_is(scratch, type, "image");
	if (!typed && !json_string_is(scratch, type, "image_url") &&
	    !json_string_is(scratch, type, "input_image"))
		return false;
	*source = (struct chat_image_source){ 0 };
	struct json_value key = { 0 }, value = { 0 }, container = { 0 },
			  url = { 0 }, data = { 0 }, kind = { 0 }, file = { 0 },
			  detail = { 0 };
	for (size_t cursor = part.begin;
	     json_next(part, &cursor, &key, &value);) {
		if (json_string_is(scratch, key,
				   typed ? "source" : "image_url"))
			container = value;
		else if (json_string_is(scratch, key, "file_id"))
			file = value;
		else if (json_string_is(scratch, key, "detail"))
			detail = value;
	}
	if (container.text != NULL && container.text[container.begin] == '{') {
		for (size_t cursor = container.begin;
		     json_next(container, &cursor, &key, &value);) {
			if (json_string_is(scratch, key, "url"))
				url = value;
			else if (json_string_is(scratch, key, "data"))
				data = value;
			else if (json_string_is(scratch, key, "type"))
				kind = value;
			else if (json_string_is(scratch, key, "file_id"))
				file = value;
			else if (json_string_is(scratch, key, "detail"))
				detail = value;
		}
	} else if (!typed) {
		url = container;
	}
	/* A typed source is base64 data (its type may be omitted), a URL, or a file this engine does not hold */
	const bool linked = typed && json_string_is(scratch, kind, "url");
	if (typed && !linked) {
		const bool held = json_string_is(scratch, kind, "file");
		url = data;
		if (held)
			url.text = NULL;
	}
	if (url.text != NULL && url.text[url.begin] == '"' &&
	    url.end - url.begin > JSON_QUOTES)
		*source = (struct chat_image_source){
			.url_begin = url.begin,
			.url_end = url.end,
			.raw_base64 = typed && !linked,
			.low_detail = detail.text != NULL &&
				      json_string_is(scratch, detail, "low")
		};
	else if (file.text != NULL || json_string_is(scratch, kind, "file"))
		source->refusal =
			"file image sources are not supported: send the image as base64 data or an HTTP(S) URL";
	return true;
}

static uint32_t base64_digit(char letter)
{
	if (letter >= 'A' && letter <= 'Z')
		return (uint32_t)(letter - 'A');
	if (letter >= 'a' && letter <= 'z')
		return (uint32_t)(letter - 'a') + BASE64_LOWER_START;
	if (letter >= '0' && letter <= '9')
		return (uint32_t)(letter - '0') + BASE64_NUMBER_START;
	if (letter == '+' || letter == '-')
		return BASE64_PLUS;
	if (letter == '/' || letter == '_')
		return BASE64_SLASH;
	return UINT32_MAX;
}

static bool white(char letter)
{
	return letter == ' ' || (letter >= '\t' && letter <= '\r');
}

static bool data_prefix(const char *url, size_t count, size_t *prefix)
{
	static const char scheme[] = "data:";
	static const char marker[] = ";base64";
	if (count < sizeof(scheme) ||
	    strncasecmp(url, scheme, strlen(scheme)) != 0)
		return false;
	const char *comma = memchr(url, ',', count);
	if (comma == NULL)
		return false;
	size_t end = (size_t)(comma - url);

	while (end != 0 && white(url[end - 1]))
		end--;
	if (end < strlen(scheme) + strlen(marker) ||
	    strncasecmp(url + end - strlen(marker), marker, strlen(marker)) !=
		    0)
		return false;
	/* RFC 2397 media types and parameters are hints. Only decoded bytes select a codec. */
	for (size_t index = strlen(scheme); index < end - strlen(marker);
	     index++)
		if ((unsigned char)url[index] < ' ' ||
		    (url[index] == ';' && url[index - 1] == ';'))
			return false;
	*prefix = (size_t)(comma - url) + 1u;
	return true;
}

uint32_t chat_image_source_decode(const char *url, size_t url_bytes, bool raw,
				  uint8_t *decoded, size_t decoded_capacity,
				  size_t *byte_count_out,
				  struct image_refusal *refusal_out)
{
	if (url == NULL || byte_count_out == NULL || refusal_out == NULL)
		return image_internal_failure(refusal_out);
	size_t prefix = 0;
	/* Typed base64 may also arrive as a whole data URL */
	if (!data_prefix(url, url_bytes, &prefix) && !raw) {
		if (decoded == NULL && image_remote_url(url, url_bytes)) {
			*byte_count_out = 0;
			return 0;
		}
		return image_refuse(
			refusal_out, CHAT_IMAGE_URL_INVALID,
			"expected a base64 data URI or an HTTP(S) image URL");
	}
	uint32_t carry = 0, bits = 0, padding = 0;
	size_t count = 0, digits = 0;
	for (size_t cursor = prefix; cursor < url_bytes; cursor++) {
		const char letter = url[cursor];
		if (white(letter))
			continue;
		if (letter == '=' && padding < BASE64_MAX_PADDING) {
			padding++;
			continue;
		}
		const uint32_t digit = base64_digit(letter);
		if (digit == UINT32_MAX || padding != 0)
			return image_refuse(refusal_out, CHAT_IMAGE_URL_INVALID,
					    "malformed image base64");
		digits++;
		carry = (carry << BASE64_DIGIT_BITS) | digit;
		bits += BASE64_DIGIT_BITS;
		if (bits >= BYTE_BITS) {
			bits -= BYTE_BITS;
			if (count == IMAGE_MAX_BYTES)
				return image_refuse(
					refusal_out, CHAT_IMAGE_BYTES_LIMIT,
					"an image exceeds 16 MiB (IMAGE_MAX_BYTES)");
			if (decoded != NULL) {
				if (count >= decoded_capacity)
					return image_internal_failure(
						refusal_out);
				decoded[count] = (uint8_t)(carry >> bits);
			}
			count++;
		}
	}
	/* Padding can be omitted. If present it must complete exactly one quartet. */
	if (count == 0 || bits == BASE64_DIGIT_BITS ||
	    (carry & ((1u << bits) - 1u)) != 0 ||
	    (padding != 0 && (digits + padding) % BASE64_GROUP_BYTES != 0))
		return image_refuse(refusal_out, CHAT_IMAGE_URL_INVALID,
				    "invalid image base64 length or padding");
	*byte_count_out = count;
	return 0;
}

void chat_images_destroy(struct chat_images *images)
{
	if (images != NULL) {
		for (uint32_t index = 0;
		     index < images->count && index < IMAGE_MAX_IMAGES;
		     index++) {
			free(images->images[index].bytes);
			free(images->images[index].patches);
		}
		*images = (struct chat_images){ 0 };
	}
}

size_t chat_images_bytes(const struct chat_images *images)
{
	size_t held = 0;
	for (uint32_t index = 0; images != NULL && index < images->count &&
				 index < IMAGE_MAX_IMAGES;
	     index++)
		held += images->images[index].byte_count +
			(images->images[index].patches != NULL ?
				 images->images[index].plan.patch_elements *
					 sizeof(*images->images[index].patches) :
				 0u);
	return held;
}

uint32_t chat_images_load(const char *messages_json, size_t messages_byte_count,
			  const struct chat_image_source *sources,
			  uint32_t source_count, bool allow_private,
			  struct chat_images *images_out,
			  struct image_refusal *refusal_out)
{
	return chat_images_load_through(image_fetch, messages_json,
					messages_byte_count, sources,
					source_count, allow_private, images_out,
					refusal_out);
}

uint32_t chat_images_load_through(image_fetch_function fetch,
				  const char *messages_json,
				  size_t messages_byte_count,
				  const struct chat_image_source *sources,
				  uint32_t source_count, bool allow_private,
				  struct chat_images *images_out,
				  struct image_refusal *refusal_out)
{
	if (messages_json == NULL || sources == NULL || images_out == NULL ||
	    refusal_out == NULL || source_count > IMAGE_MAX_IMAGES) {
		return image_internal_failure(refusal_out);
	}
	struct chat_images images = { 0 };
	struct timespec deadline = { 0 };
	uint32_t result = 0;
	/* Validate every URL before allocating a decoded image or invoking a decoder. */
	struct json_bytes urls[IMAGE_MAX_IMAGES] = { { 0 } };
	size_t byte_counts[IMAGE_MAX_IMAGES] = { 0 };
	char *const scratch_bytes =
		source_count == 0	 ? NULL :
		FAULT_POINT(chat_memory) ? NULL :
					   malloc(messages_byte_count);
	if (source_count != 0 && scratch_bytes == NULL) {
		return image_internal_failure(refusal_out);
	}
	struct json_scratch scratch = { scratch_bytes, messages_byte_count, 0,
					false };
	for (uint32_t index = 0; index < source_count && result == 0; index++) {
		const struct chat_image_source source = sources[index];
		if (source.url_begin >= source.url_end ||
		    source.url_end > messages_byte_count ||
		    messages_json[source.url_begin] != '"') {
			result = IMAGE_FAILED;
			break;
		}
		urls[index] = json_unescape(
			&scratch,
			(struct json_value){ messages_json, source.url_begin,
					     source.url_end });
		if (scratch.is_short) {
			result = IMAGE_FAILED;
			break;
		}
		result = chat_image_source_decode(
			urls[index].data, urls[index].count, source.raw_base64,
			NULL, 0, &byte_counts[index], refusal_out);
	}
	size_t held = 0;
	for (uint32_t index = 0; index < source_count && result == 0; index++) {
		struct chat_image_input *const input = &images.images[index];
		images.count++;
		input->low_detail = sources[index].low_detail;
		input->byte_count = byte_counts[index];
		if (input->byte_count == 0) {
			const result_status fetched =
				fetch(urls[index].data, urls[index].count,
				      allow_private, &deadline, &input->bytes,
				      &input->byte_count);
			if (fetched != STATUS_OK) {
				result =
					fetched == STATUS_OUT_OF_MEMORY ?
						IMAGE_FAILED :
						image_refuse(
							refusal_out,
							CHAT_IMAGE_URL_REMOTE,
							fetched == STATUS_TIMED_OUT ?
								"image download timed out" :
							fetched == STATUS_UNSUPPORTED ?
								"image URL destination is blocked" :
								"image download failed or exceeded its bounds");
				break;
			}
		} else {
			input->bytes = FAULT_POINT(chat_memory) ?
					       NULL :
					       malloc(input->byte_count);
			if (input->bytes == NULL) {
				result = IMAGE_FAILED;
				break;
			}
			result = chat_image_source_decode(
				urls[index].data, urls[index].count,
				sources[index].raw_base64, input->bytes,
				input->byte_count, &input->byte_count,
				refusal_out);
			if (result != 0)
				break;
		}
		held += input->byte_count;
		if (held > IMAGE_MAX_REQUEST_BYTES)
			result = image_refuse(refusal_out,
					      CHAT_IMAGE_MEMORY_LIMIT,
					      IMAGE_MEMORY_REFUSAL);
	}
	free(scratch_bytes);
	if (result != 0) {
		chat_images_destroy(&images);
		return result == IMAGE_FAILED ?
			       image_internal_failure(refusal_out) :
			       result;
	}
	*images_out = images;
	return 0;
}

uint32_t chat_images_process(struct chat_images *images,
			     const struct image_processor *processor,
			     uint32_t most_tokens,
			     struct image_refusal *refusal_out)
{
	if (!images || !refusal_out || images->count > IMAGE_MAX_IMAGES)
		return image_internal_failure(refusal_out);
	uint32_t result = 0;
	/* The request's host memory: its originals, then each image's patches as its plan names them */
	size_t held = 0;
	for (uint32_t index = 0; index < images->count; index++)
		held += images->images[index].byte_count;
	if (held > IMAGE_MAX_REQUEST_BYTES)
		return image_refuse(refusal_out, CHAT_IMAGE_MEMORY_LIMIT,
				    IMAGE_MEMORY_REFUSAL);
	for (uint32_t index = 0; index < images->count && result == 0;
	     index++) {
		struct chat_image_input *const input = &images->images[index];
		if (input->patches)
			return image_internal_failure(refusal_out);
		struct image_rgb rgb = { 0 };
		result_status status =
			image_decode(input->bytes, input->byte_count, &rgb);
		const bool decoded = status == STATUS_OK;
		if (decoded) {
			const struct image_limits limits = {
				input->low_detail ? IMAGE_LOW_DETAIL_SIDE : 0u,
				most_tokens
			};
			status = processor == NULL ?
					 STATUS_UNSUPPORTED :
					 processor->plan(rgb.width, rgb.height,
							 limits, &input->plan);
		}
		if (status == STATUS_OK &&
		    input->plan.patch_elements >
			    (IMAGE_MAX_REQUEST_BYTES - held) /
				    sizeof(*input->patches)) {
			image_rgb_destroy(&rgb);
			result = image_refuse(refusal_out,
					      CHAT_IMAGE_MEMORY_LIMIT,
					      IMAGE_MEMORY_REFUSAL);
			break;
		}
		held += status == STATUS_OK ? input->plan.patch_elements *
						      sizeof(*input->patches) :
					      0u;
		if (status == STATUS_OK) {
			input->patches =
				FAULT_POINT(chat_memory) ?
					NULL :
					malloc(input->plan.patch_elements *
					       sizeof(*input->patches));
			status = input->patches == NULL ?
					 STATUS_OUT_OF_MEMORY :
					 processor->preprocess(
						 &rgb, &input->plan,
						 input->patches,
						 input->plan.patch_elements);
		}
		image_rgb_destroy(&rgb);
		if (status == STATUS_OUT_OF_MEMORY) {
			result = IMAGE_FAILED;
		} else if (status != STATUS_OK) {
			result = image_refuse(
				refusal_out,
				decoded ? CHAT_IMAGE_DATA_INVALID :
				image_oversized(input->bytes,
						input->byte_count) ?
					  CHAT_IMAGE_PIXELS_LIMIT :
				image_over_scans(input->bytes,
						 input->byte_count) ?
					  CHAT_IMAGE_SCANS_LIMIT :
				status == STATUS_UNSUPPORTED ?
					  CHAT_IMAGE_FORMAT_UNSUPPORTED :
					  CHAT_IMAGE_DATA_INVALID,
				decoded ?
					"the model cannot prepare this image" :
					image_decode_error(input->bytes,
							   input->byte_count,
							   status));
		}
	}

	return result == IMAGE_FAILED ? image_internal_failure(refusal_out) :
					result;
}

uint32_t chat_images_prepare(const char *messages_json,
			     size_t messages_byte_count,
			     const struct chat_image_source *sources,
			     uint32_t source_count, bool allow_private,
			     const struct image_processor *processor,
			     uint32_t most_tokens,
			     struct chat_images *images_out,
			     struct image_refusal *refusal_out)
{
	if (!images_out)
		return image_internal_failure(refusal_out);
	struct chat_images images = { 0 };
	uint32_t result = chat_images_load(messages_json, messages_byte_count,
					   sources, source_count, allow_private,
					   &images, refusal_out);
	if (!result)
		result = chat_images_process(&images, processor, most_tokens,
					     refusal_out);
	if (result)
		chat_images_destroy(&images);
	else
		*images_out = images;
	return result;
}

result_status chat_images_expand(struct chat_images *images,
				 uint32_t image_token, uint32_t *tokens,
				 uint32_t token_capacity, uint32_t *token_count)
{
	if (images == NULL || tokens == NULL || token_count == NULL ||
	    *token_count > token_capacity || images->count > IMAGE_MAX_IMAGES) {
		return STATUS_INVALID_ARGUMENT;
	}
	uint32_t found = 0, expanded_count = *token_count;
	uint32_t placeholder_positions[IMAGE_MAX_IMAGES] = { 0 };
	for (uint32_t index = 0; index < *token_count; index++) {
		if (tokens[index] == image_token) {
			if (found >= images->count ||
			    found >= IMAGE_MAX_IMAGES ||
			    images->images[found].plan.token_count == 0 ||
			    images->images[found].plan.token_count - 1u >
				    token_capacity - expanded_count) {
				return STATUS_UNSUPPORTED;
			}
			placeholder_positions[found] = index;
			expanded_count +=
				images->images[found].plan.token_count - 1u;
			found++;
		}
	}
	if (found != images->count) {
		return STATUS_INVALID_ARGUMENT;
	}
	uint32_t source = *token_count, destination = expanded_count;
	for (uint32_t remaining = images->count;
	     remaining > 0 && remaining <= IMAGE_MAX_IMAGES; remaining--) {
		const uint32_t image_index = remaining - 1u;
		struct chat_image_input *const image =
			&images->images[image_index];
		const uint32_t position = placeholder_positions[image_index];
		const uint32_t trailing = source - position - 1u;
		destination -= trailing;
		memmove(tokens + destination, tokens + position + 1u,
			(size_t)trailing * sizeof(*tokens));
		const uint32_t begin = destination - image->plan.token_count;
		while (destination > begin) {
			tokens[--destination] = image_token;
		}
		image->token_begin = begin;
		source = position;
	}
	*token_count = expanded_count;
	return STATUS_OK;
}

#define SHA_WORD_BYTES 4u
#define SHA_BLOCK_BYTES 64u
#define SHA_STATE_WORDS 8u
#define SHA_BLOCK_WORDS 16u
#define SHA_ROUNDS 64u
#define SHA_WORD_BITS 32u
#define SHA_BYTE_BITS 8u
#define SHA_LENGTH_BYTES 8u
#define SHA_LENGTH_OFFSET 56u
#define SHA_PAD_BYTE 0x80u
#define SHA_BYTE_MASK 0xffu
#define SHA_SMALL_FIRST_ROTATE 7u
#define SHA_SMALL_SECOND_ROTATE 18u
#define SHA_SMALL_SHIFT 3u
#define SHA_SMALL_THIRD_ROTATE 17u
#define SHA_SMALL_FOURTH_ROTATE 19u
#define SHA_SMALL_SECOND_SHIFT 10u
#define SHA_LARGE_FIRST_ROTATE 6u
#define SHA_LARGE_SECOND_ROTATE 11u
#define SHA_LARGE_THIRD_ROTATE 25u
#define SHA_LARGE_FOURTH_ROTATE 2u
#define SHA_LARGE_FIFTH_ROTATE 13u
#define SHA_LARGE_SIXTH_ROTATE 22u
#define SHA_SCHEDULE_FIRST_OFFSET 2u
#define SHA_SCHEDULE_SECOND_OFFSET 7u
#define SHA_SCHEDULE_THIRD_OFFSET 15u
#define SHA_STATE_LAST 7u
#define SHA_STATE_CHOOSE 4u
#define SHA_STATE_CHOOSE_SECOND 5u
#define SHA_STATE_CHOOSE_THIRD 6u
#define SHA_STATE_MAJORITY_SECOND 2u
/* Increment the encoder revision whenever image preprocessing or vision math can change cached LLM state.
 * Text-only identities return the unchanged all-zero key before hashing this revisioned domain. */
#define IMAGE_IDENTITY_DOMAIN "anemone-image-prefix-v3"

static const uint32_t sha_round_constants[SHA_ROUNDS] = {
	0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
	0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
	0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
	0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
	0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
	0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
	0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
	0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
	0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
	0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
	0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
	0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
	0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};
static const uint32_t sha_initial_state[SHA_STATE_WORDS] = {
	0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
	0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

struct image_sha {
	uint32_t state[SHA_STATE_WORDS];
	uint8_t block[SHA_BLOCK_BYTES];
	size_t used;
	uint64_t byte_count;
};

static uint32_t sha_rotate(uint32_t word, uint32_t shift)
{
	return (word >> shift) | (word << (SHA_WORD_BITS - shift));
}

static void sha_block(struct image_sha *hash)
{
	uint32_t schedule[SHA_ROUNDS] = { 0 }, state[SHA_STATE_WORDS] = { 0 };
	for (uint32_t index = 0; index < SHA_BLOCK_WORDS; index++) {
		for (uint32_t byte = 0; byte < SHA_WORD_BYTES; byte++) {
			schedule[index] =
				(schedule[index] << SHA_BYTE_BITS) |
				hash->block[index * SHA_WORD_BYTES + byte];
		}
	}
	for (uint32_t index = SHA_BLOCK_WORDS; index < SHA_ROUNDS; index++) {
		const uint32_t first =
			schedule[index - SHA_SCHEDULE_THIRD_OFFSET];
		const uint32_t second =
			schedule[index - SHA_SCHEDULE_FIRST_OFFSET];
		const uint32_t first_sigma =
			sha_rotate(first, SHA_SMALL_FIRST_ROTATE) ^
			sha_rotate(first, SHA_SMALL_SECOND_ROTATE) ^
			(first >> SHA_SMALL_SHIFT);
		const uint32_t second_sigma =
			sha_rotate(second, SHA_SMALL_THIRD_ROTATE) ^
			sha_rotate(second, SHA_SMALL_FOURTH_ROTATE) ^
			(second >> SHA_SMALL_SECOND_SHIFT);
		schedule[index] = schedule[index - SHA_BLOCK_WORDS] +
				  first_sigma +
				  schedule[index - SHA_SCHEDULE_SECOND_OFFSET] +
				  second_sigma;
	}
	memcpy(state, hash->state, sizeof(state));
	for (uint32_t round = 0; round < SHA_ROUNDS; round++) {
		const uint32_t choose_word = state[SHA_STATE_CHOOSE];
		const uint32_t choose =
			(choose_word & state[SHA_STATE_CHOOSE_SECOND]) ^
			(~choose_word & state[SHA_STATE_CHOOSE_THIRD]);
		const uint32_t large_first =
			sha_rotate(choose_word, SHA_LARGE_FIRST_ROTATE) ^
			sha_rotate(choose_word, SHA_LARGE_SECOND_ROTATE) ^
			sha_rotate(choose_word, SHA_LARGE_THIRD_ROTATE);
		const uint32_t first = state[SHA_STATE_LAST] + large_first +
				       choose + sha_round_constants[round] +
				       schedule[round];
		const uint32_t large_second =
			sha_rotate(state[0], SHA_LARGE_FOURTH_ROTATE) ^
			sha_rotate(state[0], SHA_LARGE_FIFTH_ROTATE) ^
			sha_rotate(state[0], SHA_LARGE_SIXTH_ROTATE);
		const uint32_t majority =
			(state[0] & state[1]) ^
			(state[0] & state[SHA_STATE_MAJORITY_SECOND]) ^
			(state[1] & state[SHA_STATE_MAJORITY_SECOND]);
		for (uint32_t index = SHA_STATE_LAST; index > 0; index--) {
			state[index] = state[index - 1u];
		}
		state[SHA_STATE_CHOOSE] += first;
		state[0] = first + large_second + majority;
	}
	for (uint32_t index = 0; index < SHA_STATE_WORDS; index++) {
		hash->state[index] += state[index];
	}
	hash->used = 0;
}

static void sha_update(struct image_sha *hash, const uint8_t *bytes,
		       size_t byte_count)
{
	hash->byte_count += byte_count;
	while (byte_count > 0) {
		const size_t available = SHA_BLOCK_BYTES - hash->used;
		const size_t count = byte_count < available ? byte_count :
							      available;
		memcpy(hash->block + hash->used, bytes, count);
		hash->used += count;
		bytes += count;
		byte_count -= count;
		if (hash->used == SHA_BLOCK_BYTES) {
			sha_block(hash);
		}
	}
}

static void sha_integer(struct image_sha *hash, uint64_t value)
{
	uint8_t bytes[SHA_LENGTH_BYTES] = { 0 };
	for (uint32_t index = 0; index < SHA_LENGTH_BYTES; index++) {
		bytes[index] = (uint8_t)(value & SHA_BYTE_MASK);
		value >>= SHA_BYTE_BITS;
	}
	sha_update(hash, bytes, sizeof(bytes));
}

static void sha_digest(struct image_sha hash,
		       uint8_t digest_out[CHAT_IMAGE_IDENTITY_BYTES])
{
	const uint64_t bit_count = hash.byte_count * SHA_BYTE_BITS;
	hash.block[hash.used++] = SHA_PAD_BYTE;
	if (hash.used > SHA_LENGTH_OFFSET) {
		memset(hash.block + hash.used, 0, SHA_BLOCK_BYTES - hash.used);
		sha_block(&hash);
	}
	memset(hash.block + hash.used, 0, SHA_LENGTH_OFFSET - hash.used);
	for (uint32_t index = 0; index < SHA_LENGTH_BYTES; index++) {
		hash.block[SHA_BLOCK_BYTES - 1u - index] =
			(uint8_t)(bit_count >> (index * SHA_BYTE_BITS));
	}
	sha_block(&hash);
	for (uint32_t index = 0; index < CHAT_IMAGE_IDENTITY_BYTES; index++) {
		digest_out[index] =
			(uint8_t)(hash.state[index / SHA_WORD_BYTES] >>
				  ((SHA_WORD_BYTES - 1u -
				    index % SHA_WORD_BYTES) *
				   SHA_BYTE_BITS));
	}
}

result_status
chat_images_identity(struct chat_images *images, uint64_t math_identity,
		     uint8_t identity_out[CHAT_IMAGE_IDENTITY_BYTES])
{
	if (images == NULL || identity_out == NULL ||
	    images->count > IMAGE_MAX_IMAGES) {
		return STATUS_INVALID_ARGUMENT;
	}
	for (uint32_t index = 0; index < images->count; index++) {
		if (images->images[index].bytes == NULL ||
		    images->images[index].byte_count == 0 ||
		    images->images[index].byte_count >
			    (size_t)IMAGE_MAX_BYTES) {
			return STATUS_INVALID_ARGUMENT;
		}
	}
	memset(identity_out, 0, CHAT_IMAGE_IDENTITY_BYTES);
	struct image_sha hash = { 0 };
	memcpy(hash.state, sha_initial_state, sizeof(hash.state));
	sha_update(&hash, (const uint8_t *)IMAGE_IDENTITY_DOMAIN,
		   strlen(IMAGE_IDENTITY_DOMAIN));
	sha_integer(&hash, math_identity);
	for (uint32_t index = 0; index < images->count; index++) {
		struct chat_image_input *const image = &images->images[index];
		sha_integer(&hash, image->token_begin);
		sha_integer(&hash, image->plan.width);
		sha_integer(&hash, image->plan.height);
		sha_integer(&hash, image->plan.limits.most_side);
		sha_integer(&hash, image->plan.limits.most_tokens);
		sha_integer(&hash, image->byte_count);
		sha_update(&hash, image->bytes, image->byte_count);
		sha_digest(hash, image->identity);
		memcpy(identity_out, image->identity, sizeof(image->identity));
	}
	return STATUS_OK;
}

const uint8_t *chat_images_lineage(const struct chat_images *images,
				   const uint8_t *identity, const uint8_t *held,
				   uint32_t *token_count)
{
	static const uint8_t no_image[CHAT_IMAGE_IDENTITY_BYTES] = { 0 };
	const uint8_t *before = no_image;
	for (uint32_t index = 0; images != NULL && !images->is_whole &&
				 index < images->count &&
				 index < IMAGE_MAX_IMAGES;
	     index++) {
		const struct chat_image_input *const image =
			&images->images[index];
		if (memcmp(before, held, CHAT_IMAGE_IDENTITY_BYTES) == 0) {
			const uint32_t most = image->token_begin + 1u;
			*token_count = most < *token_count ? most :
							     *token_count;
			return before;
		}
		before = image->identity;
	}
	return identity;
}

uint32_t chat_images_cut(const struct chat_images *images, uint32_t kept,
			 uint32_t granule)
{
	for (uint32_t index =
		     images != NULL && images->count <= IMAGE_MAX_IMAGES ?
			     images->count :
			     0;
	     index > 0; index--) {
		const struct chat_image_input *const image =
			&images->images[index - 1u];
		if (kept > image->token_begin &&
		    kept - image->token_begin < image->plan.token_count)
			kept = image->token_begin & ~(granule - 1u);
	}
	return kept;
}

uint32_t chat_images_first(const struct chat_images *images)
{
	if (images == NULL || images->count == 0)
		return UINT32_MAX;
	return images->is_whole ? 0 : images->images[0].token_begin;
}
