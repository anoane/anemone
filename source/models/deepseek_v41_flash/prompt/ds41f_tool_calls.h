/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_tool_calls.h: DeepSeek-V4.1-Flash's tool calls, the DSML block of encoding.py, as its prompt format's calls
 * table (models/model_prompt.h's struct model_tool_calls).
 *
 * Contract:
 *   - With the reference's rule alone (the server's is_calls_reference, --dsml_parsing=reference): the DSML block that
 *     encoding.py's parse_message_from_completion_text reads after "\n\n<｜DSML｜ calls" ends the content (or the
 *     reasoning, which the reference would refuse). Each invoke keeps the reference's attributes and parameter
 *     values, with any Python Unicode whitespace (or none) between tags instead of its required newline. Values are
 *     never trimmed; duplicate parameter names are refused. Malformed blocks are held through the end token or
 *     request limit, then parsed again, including the reference's accepted EOF forms. A block of no whole call is
 *     given out as content as written; after emitted calls, only its unread suffix is returned as content.
 *   - Tolerantly (the default): a marker head is "<" WS ["/" WS] bar WS "DSML" WS bar WS keyword (WS at most
 *     DS41F_MARKER_SPACE_MAX spaces, tabs, CRs or LFs; bar U+FF5C or "|"; "DSML" and the keyword in any case;
 *     calls, function_calls and tool_calls the block, invoke a call, parameter an argument), its tag running to its
 *     ">", the next head or the end, attributes in any order and quoting. An opening block or invoke head starts a
 *     block anywhere in the content (and in the reasoning, where the reference rule looks), the marker whitespace
 *     before it trimmed up to its last two line feeds; any other head there is text. A block opened by the
 *     reference's exact head is read by the reference first: each invoke it accepts is its reading. From the first
 *     it refuses, one unfinished at the end, or a whole closing block head in any spelling while it waits, the rest
 *     is read tolerantly: a parameter ends at the next head, an invoke at the next invoke, its closing, the block's
 *     closing or the end token; at a request limit an invoke the end cut, closed by none of these, goes out as text,
 *     never as a call. Names are trimmed and, when the call is given out, resolved against the declared tools' names
 *     (exactly, else ignoring case and '-'/'_', never by prefix); a repeated parameter keeps its first place and last
 *     value; without a string attribute a JSON number, literal, object or array is written as it is and anything else
 *     as a string; text between tags is content, given out before the next call or at the end; a head that text forms
 *     with the text given before it is counted stray. A block's closing stops generation; one that only the end
 *     decides (its tag's quote open past its first ">") stopped nothing, and the bytes after it are text between tags
 *     to the end (no byte lost). A block with no named call goes out as text. The repairs are counted by kind (enum
 *     ds41f_calls_repair).
 *   - Either way a whole invoke's arguments are its decode_dsml_to_arguments object: a string="true" value as a JSON
 *     string, any other as written.
 */
#ifndef DS41F_TOOL_CALLS_H
#define DS41F_TOOL_CALLS_H

#include "models/model_prompt.h"

#define DS41F_MARKER_SPACE_MAX \
	16u /* the longest run of spaces a marker head takes at each of its places */

/* What the tolerant reading repaired, the kinds of anemone_dsml_repairs_total in this order. */
enum ds41f_calls_repair {
	DS41F_CALLS_REPAIR_BLOCK_START, /* a block not after the reference's "\n\n<｜DSML｜ calls" */
	DS41F_CALLS_REPAIR_MARKER_SPELLING, /* a head not spelled as the reference does */
	DS41F_CALLS_REPAIR_ATTRIBUTE, /* a tag's attributes not as the reference writes them */
	DS41F_CALLS_REPAIR_CLOSING_IMPLIED, /* a parameter, invoke or block closed by the next head or the end */
	DS41F_CALLS_REPAIR_MARKER_STRAY, /* a head that opens or closes nothing: text, or passed over in a block */
	DS41F_CALLS_REPAIR_PARAMETER_REPEATED,
	DS41F_CALLS_REPAIR_NAME_FOLDED, /* the declared tool's name, ignoring case and '-'/'_' */
	DS41F_CALLS_REPAIR_NAME_UNKNOWN, /* no declared tool: given out as written */
	DS41F_CALLS_REPAIR_INVOKE_UNNAMED, /* passed over */
	DS41F_CALLS_REPAIR_TEXT_IN_BLOCK, /* text between tags, given out as content */
	DS41F_CALLS_REPAIR_BLOCK_AS_TEXT, /* a block with no named call, given out as text */
	DS41F_CALLS_REPAIR_CUT_AT_LIMIT, /* an invoke a request limit cut, given out as text, never a call */
	DS41F_CALLS_REPAIR_KINDS
};

extern const struct model_tool_calls ds41f_tool_calls;

#endif
