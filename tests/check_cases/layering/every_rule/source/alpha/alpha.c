/* L1 (beta is not required), L2 (the model's numbers), L4 (gamma's private header); L5 in an identifier, a string, a
 * comment naming omega and a tensor name; D7 an offload of nothing */
#include "common/common.h"
#include "beta/beta.h"
#include "models/omega/om_numbers.h"
#include "gamma/gamma_internal.h"

unsigned omega_count(void);
unsigned omega_count(void)
{
	const char *const name = "omega";
	const char *const tensor = "layers.3.wing";
	unsigned offload_count = OM_WINGS;
	return offload_count + (name[0] != '\0') + (tensor[0] != '\0');
}
