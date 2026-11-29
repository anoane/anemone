/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* layering_lint.py --built's case: the model's test, which drives the engine and may use engine/cli's symbol */
int cli_case_value(void);

int main(void)
{
	return cli_case_value() - 1;
}
