/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* How long a kernel waits for another card before it traps, in cycles of its own card's clock (clock64): about 70 s
 * on a CMP and 40 s on a PRO. A step's cards are launched one after another, so a process that is stopped between
 * two launches (SIGSTOP, a paused container) leaves the launched cards waiting for as long as it stands still. The
 * trap is only for a peer that never comes: the host's own limit reports that first. */
#ifndef PEER_WAIT_H
#define PEER_WAIT_H

#include <stdint.h>

#define PEER_WAIT_CYCLES UINT64_C(100000000000)

#endif
