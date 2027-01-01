/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Image work belongs to the engine worker's prefill. Attach is load-only and never opens a card.
 * Begin borrows immutable request buffers until final TAKEN, resets the slot's typed spans and its window (none
 * resident), and validates the complete request before any upload. Advance refills the slot's window (step_images.c)
 * from position, the session's next row: at most one encoder-layer quantum a call, then it returns so other sessions
 * may decode; finished once the window is complete and its record written. One image owns shared scratch until it
 * ends. Call only with no pipeline flights; BUSY means another slot owns scratch (no image of this slot started).
 * Attach_queued puts images on queues of their own (backend_seam.h's queue_open, BACKEND_QUEUE_IMAGES) on the
 * encoder's card and on those its rows go to. There begin and advance wait for no image, and only the slot's own steps
 * have to have landed: advance queues the next image whole, all layers of it, and answers BUSY until it has landed,
 * whichever slot's it is, as begin does while an image of the slot's last request is queued; finished as above. Idle:
 * no image is queued (always so without image queues); whoever wants the cards to himself asks it first.
 * Short: whether the session's rows next .. next + rows - 1 reach an image not yet encoded (a refill is due); a row
 * of an image outside the window is STEP_IMAGE_ABSENT, which the step refuses. End: where the first of them begins,
 * past the position of the advance that finished (a window always takes the image the position is in or before);
 * a window of the most resident images can hold fewer rows than a step takes. UINT32_MAX: every image is encoded.
 * All driver waits retain its deadline and poison/quarantine rules. No allocation on advancement.
 * Attach receives the encoder card's selected arithmetic class, after the caller's native/emulation choice.
 * An absent tower (or a model without an encoder) is a no-op and performs no numerical-policy or device queries.
 */
#ifndef STEP_IMAGES_H
#define STEP_IMAGES_H
#include <stdbool.h>
#include <stdint.h>
#include "common/status.h"

struct step_driver;
struct execution_program;
struct model_plan;
struct model_encoder_operations;
struct chat_images;
MUST_CHECK result_status
step_images_attach(struct step_driver *driver,
		   const struct model_encoder_operations *encoder,
		   const struct model_plan *plan, uint32_t arithmetic_class);
MUST_CHECK result_status step_images_attach_queued(
	struct step_driver *driver,
	const struct model_encoder_operations *encoder,
	const struct model_plan *plan, uint32_t arithmetic_class);
bool step_images_supported(const struct step_driver *driver);
bool step_images_queued(const struct step_driver *driver);
bool step_images_idle(struct step_driver *driver);
/* A request without images: true when the slot's record on the card already holds none, and from here on the slot has
 * none: nothing to write, so the request needs no turn of its own (begin) and no flight has to land before it. False
 * when begin has a record to write: the first request of all (its begin writes every slot's), or one behind images. */
bool step_images_none(struct step_driver *driver, uint32_t slot);
MUST_CHECK result_status step_images_begin(struct step_driver *driver,
					   uint32_t slot,
					   const struct chat_images *images);
MUST_CHECK result_status step_images_advance(struct step_driver *driver,
					     uint32_t slot, uint32_t position,
					     bool *finished_out);
bool step_images_short(const struct step_driver *driver, uint32_t slot,
		       uint32_t next, uint32_t rows);
uint32_t step_images_end(const struct step_driver *driver, uint32_t slot);
void step_images_cancel(struct step_driver *driver, uint32_t slot);
/* A session position's kind: text, a row of a resident image, or of one outside the window */
enum step_image_row { STEP_IMAGE_TEXT, STEP_IMAGE_RESIDENT, STEP_IMAGE_ABSENT };
enum step_image_row step_image_row(const struct step_driver *driver,
				   uint32_t slot, uint32_t position);
bool step_image_position(const struct step_driver *driver, uint32_t slot,
			 uint32_t position);
void step_images_free(struct step_driver *driver, bool staging_is_read);
/* Attach parallel image variants before any step or pipeline starts. The count/order, row kinds/capacities,
 * core card areas, segment topology, hand-offs, leases, views and snapshot state must match the base programs.
 * Only launches may differ. Programs are borrowed until destroy; the pointer table is copied. A step with any
 * IMAGE row selects its image variant; text-only steps retain the exact base program and graph table. On a TP split
 * the groups are attached first: a variant has its text program's segments, so it runs in the same groups, eagerly
 * (the launchers must run, step_launchers_start). Refusals
 * leave the driver unchanged. This never adds image arrays to session snapshots: request images are reencoded. */
MUST_CHECK result_status
step_image_programs_attach(struct step_driver *driver,
			   const struct execution_program *const *programs,
			   uint32_t program_count);
/* Second forms of the programs, and with image_programs (else NULL) of the image variants, which leave more of a card
 * to steps beside them: attached behind the image programs, by their rules, but that a NULL entry is no second form
 * (its steps take the base program or the image variant) and that a TP split and flight banks take none. The same bits:
 * the choice is the scheduler's and no part of a step's rows. Like an image variant a second form runs eagerly, a text
 * step's until step_beside_graphs_prepare. */
MUST_CHECK result_status step_beside_programs_attach(
	struct step_driver *driver,
	const struct execution_program *const *programs,
	const struct execution_program *const *image_programs,
	uint32_t program_count);
/* Graphs of the text steps' second forms, once, behind step_graphs_prepare and before a step and a pipeline: its rules,
 * but that memory refused leaves the driver as it was. The base programs' graphs came first, so a card with no room for
 * all runs only second forms eager; step_graph_full_cards then names it. OK, and nothing captured, without second forms
 * or without the base programs' graphs. */
MUST_CHECK result_status step_beside_graphs_prepare(struct step_driver *driver);
/* Reset for every flight, including non-chunk steps. The driver also verifies all actual row flags. */
void step_cold_full_take(struct step_driver *driver, bool takes);

/* Whether the steps taken from here on run their second forms (at first: no). The thread that submits. */
void step_beside_programs_take(struct step_driver *driver, bool takes);

#endif
