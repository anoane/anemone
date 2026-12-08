#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""sass_equal.py's reading and verdicts on cuobjdump text written here (no card, no cuobjdump): the address comments
dropped, an anonymous namespace's names paired across builds, each architecture its own kernel, and the verdicts.

Check tool: not part of the engine.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sass_equal  # noqa: E402 (beside this file)

FIRST = '''
	code for sm_80
		Function : _Z6kernelPf
	.headerflags	@"EF_CUDA_SM80 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM80)"
        /*0000*/                   MOV R1, c[0x0][0x28] ;                     /* 0x00000a0000017a02 */
        /*0010*/                   EXIT ;                                     /* 0x000000000000794d */
		Function : _ZN46_GLOBAL__N__1f2e3d4c_17_exl3_encode_cu_9a8b7c6d5kernelEv
        /*0000*/                   NOP ;                                      /* 0x0000000000007918 */
	code for sm_120
		Function : _Z6kernelPf
        /*0000*/                   EXIT ;                                     /* 0x000000000000794d */
'''
SECOND = '''
	code for sm_80
		Function : _Z6kernelPf
	.headerflags	@"EF_CUDA_SM80 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM80)"
        /*0100*/                   MOV R1, c[0x0][0x28] ;                     /* 0x00000a0000017a02 */
        /*0110*/                   EXIT ;                                     /* 0x000000000000794d */
		Function : _ZN51_GLOBAL__N__0a0b0c0d_22_tree_b_exl3_encode_cu_1e2d3c4b5kernelEv
        /*0000*/                   NOP ;                                      /* 0x0000000000007918 */
	code for sm_120
		Function : _Z6kernelPf
        /*0000*/                   NOP ;                                      /* 0x0000000000007918 */
        /*0010*/                   EXIT ;                                     /* 0x000000000000794d */
		Function : _Z5otherv
        /*0000*/                   EXIT ;                                     /* 0x000000000000794d */
'''


class SassEqualTest(unittest.TestCase):
    def test_reading(self):
        kernels = sass_equal.kernels_of(FIRST)
        self.assertEqual(sorted(kernels), ['sm_120 _Z6kernelPf', 'sm_80 _Z6kernelPf',
                                           'sm_80 _ZN<anonymous>5kernelEv'])
        self.assertEqual(kernels['sm_80 _Z6kernelPf'][1:], ['MOV R1, c[0x0][0x28] ; /* 0x00000a0000017a02 */',
                                                           'EXIT ; /* 0x000000000000794d */'])

    def test_verdicts(self):
        lines = sass_equal.compared(sass_equal.kernels_of(FIRST), sass_equal.kernels_of(SECOND))
        self.assertEqual(lines, [('only_b', 'sm_120 _Z5otherv'), ('differ', 'sm_120 _Z6kernelPf 1 2'),
                                 ('same', 'sm_80 _Z6kernelPf'), ('same', 'sm_80 _ZN<anonymous>5kernelEv')])
        same = sass_equal.compared(sass_equal.kernels_of(FIRST), sass_equal.kernels_of(FIRST))
        self.assertEqual({verdict for verdict, _ in same}, {'same'})


if __name__ == '__main__':
    unittest.main()
