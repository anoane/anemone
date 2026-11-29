/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* layering_lint.py --built's case: a model's object that uses engine/cli's symbol (L3, refused) */
int cli_case_value(void);
int omega_case(void);

int omega_case(void)
{
	return cli_case_value();
}
