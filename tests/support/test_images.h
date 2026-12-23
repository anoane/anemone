/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* test_images.h: what chat_images_process adds to an image that a test makes itself, for chat_images_identity. */
#ifndef TEST_IMAGES_H
#define TEST_IMAGES_H

#include "common/sha256.h"
#include "engine/input/image/request_images.h"

/* Every original's digest, from its bytes as they are now. */
MUST_CHECK static inline result_status
test_images_digest(struct chat_images *images)
{
	result_status status = STATUS_OK;
	for (uint32_t index = 0; index < images->count && status == STATUS_OK;
	     index++) {
		struct chat_image_input *const image = &images->images[index];
		status = sha256_of(image->bytes, image->byte_count,
				   image->digest);
	}
	return status;
}

/* The identity of the images with their bytes as they are now. */
MUST_CHECK static inline result_status
test_images_identity(struct chat_images *images, uint64_t math_identity,
		     uint8_t identity_out[CHAT_IMAGE_IDENTITY_BYTES])
{
	const result_status status = test_images_digest(images);
	return status == STATUS_OK ? chat_images_identity(images, math_identity,
							  identity_out) :
				     status;
}

#endif
