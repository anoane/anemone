/* the program's main(): L1 (beta, which PROGRAM_REQUIRES does not name; engine/cli, which it names) */
#include "engine/cli/cli.h"
#include "beta/beta.h"

int main(void) { return CLI_ONE - BETA_ONE; }
