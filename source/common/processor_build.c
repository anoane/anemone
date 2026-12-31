/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* processor_build.c: what the compiler of this build was told it may use (processor.h). Data alone: this file is
 * compiled for the build's processor, and the start check reads it on any other. */
#include "processor.h"

#ifndef BUILD_PROCESSOR /* the Makefile's HOST_ARCHITECTURE */
#define BUILD_PROCESSOR "an unnamed processor"
#endif

/* the macro's value as text: a macro that is not defined stays its own name */
#define TEXT_OF(value) #value
#define BUILD_MACRO(macro, name) TEXT_OF(macro),

const char *const processor_build_macros[PROCESSOR_SET_COUNT] = {
	PROCESSOR_SETS(BUILD_MACRO)
};
const char processor_build_name[] = BUILD_PROCESSOR ", GCC " __VERSION__;
