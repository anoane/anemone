#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""make_virtual_pack.py on a small synthetic model: a native pack and an EXL3 hybrid checkpoint of 2 layers of 2
experts. The map builds from config.json and quantization_config.json alone (an unknown index with its provenance),
twice to the same bytes, with its descriptor; each disagreement is refused, and nothing is written then. An A4NX
checkpoint (its .a4nx or .q4nx markers) builds with format 6 matrices and a version 2 descriptor naming each (layer,
kind)'s codebook; a Q4N marker, A4NX at K4 and two codebooks in a (layer, kind) are refused. A FITQ checkpoint (its
.fitq markers and .srow row scales) builds with format 7 matrices of 4 bytes an output more; one without its row
scales is refused. A layer of two widths (w1 and w3 at one, w2 at another) is described a (layer, kind) and counted
mixed. A delta pack (some layers only, its quantization_config.json naming the others source_expert_layers, its widths
in a manifest) builds a format_version 3 hybrid map with --original-layers and --exl3-manifest, also keeping more layers
original than it names (pp5_a4nx's PRO layers); original layers without one it names, no manifest or a manifest that
disagrees with the trellis are refused. A FITQ sidecar that records the native pack builds over that pack, another
pack is refused, and one that records none builds and is named; fitq_sidecar.py's join refuses inputs of two packs."""
import contextlib
import hashlib
import io
import json
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "convert"))  # the pack writer
import make_pack as pack  # noqa: E402
import fitq_file  # noqa: E402
sys.path.insert(1, str(HERE))
import fitq_sidecar  # noqa: E402
import make_virtual_pack  # noqa: E402

TOOL = HERE / 'make_virtual_pack.py'
FORMATS = HERE.parents[3] / 'source/engine/formats/weights'  # the engine's table of the weight formats
BLOCK = 4096
HIDDEN, INTERMEDIATE, LAYERS, EXPERTS = 32, 16, 2, 2
KINDS = (('w1', INTERMEDIATE, HIDDEN), ('w2', HIDDEN, INTERMEDIATE), ('w3', INTERMEDIATE, HIDDEN))
TILE_WORDS = {0: 48, 1: 40}  # layer 0 at K3, layer 1 at K2.5
NATIVE_EXPERT_FORMAT = 3
EXL3_FORMAT, A4NX_FORMAT, FITQ_FORMAT = 2, 6, 7  # the pack's weight formats (weight_format_seam.h)
ROW_SCALE_BYTES = 4  # a FITQ matrix's F32 row scale an output
TENSOR_FORMAT_FIELD = 11  # a tensor record's weight format (pack.TENSOR_RECORD)
MUL1_MULTIPLIER = 0x83DCD12D
HALF_ONE = b'\x00\x3c'
SOURCE = 'example/synthetic-exl3 @ 0123abcd'
REFERENCE = 'the synthetic qualification, its records'
GEOMETRY = {'hidden_size': HIDDEN, 'moe_intermediate_size': INTERMEDIATE, 'n_routed_experts': EXPERTS,
            'num_hidden_layers': LAYERS}


def native_pack(path):
    """Block 0, then the tables: an embedding extent, then one extent an expert of its 3 matrices."""
    rows = [('embed.weight', 0, (HIDDEN, HIDDEN), 0)]
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            for kind, outputs, inputs in KINDS:
                rows.append((f'layers.{layer}.ffn.experts.{expert}.{kind}.weight', 1 + layer * EXPERTS + expert,
                             (outputs, inputs), NATIVE_EXPERT_FORMAT))
    extent_count, names = 1 + LAYERS * EXPERTS, b''.join(name.encode() for name, *_ in rows)
    tables = [pack.EXTENT_RECORD.pack(BLOCK * (index + 1), BLOCK, 0, index, 0) for index in range(extent_count)]
    tables += [pack.UNIT_RECORD.pack(0, index) for index in range(extent_count)]
    name_offset = 0
    for name, extent, dimensions, weight_format in rows:
        tables.append(pack.TENSOR_RECORD.pack(0, 2 * dimensions[0] * dimensions[1], extent, name_offset, len(name),
                                              0, 2, *dimensions, 0, 0, weight_format, 0, 0))
        name_offset += len(name)
    table_bytes = b''.join(tables) + names
    tables_byte_count = (len(table_bytes) + BLOCK - 1) // BLOCK * BLOCK
    header = pack.HEADER_RECORD.pack(b'ANEMONE\0', 2, BLOCK, b'synthetic', BLOCK + tables_byte_count, tables_byte_count,
                                     0, extent_count, extent_count, len(rows), len(names), 0)
    path.write_bytes(header.ljust(BLOCK, b'\0') + table_bytes.ljust(tables_byte_count, b'\0'))


def hybrid_checkpoint(folder, config_text, storage_bits, markers=None, tile_words=None, row_scales=True,
                      layers=range(LAYERS)):
    """config.json, one safetensors shard with every expert's trellis, suh, svh and codebook marker (markers: a
    matrix prefix's marker suffix, mul1 for any other), FITQ's srow when row_scales, and its index; tile_words: a
    layer's widths instead (a width, or one a kind); layers: the layers it holds"""
    markers, tile_words = markers or {}, tile_words or TILE_WORDS
    folder.mkdir()
    entries, payload, weight_map, storage = {}, bytearray(), {}, {}
    for layer in layers:
        for expert in range(EXPERTS):
            for kind, outputs, inputs in KINDS:
                prefix = f'layers.{layer}.ffn.experts.{expert}.{kind}'
                words = tile_words[layer] if isinstance(tile_words[layer], int) else tile_words[layer][kind]
                tiles = [inputs // 16, outputs // 16, words]
                marker = markers.get(prefix, 'mul1')
                tensors = [('trellis', 'I16', tiles, bytes(2 * tiles[0] * tiles[1] * tiles[2])),
                           ('suh', 'F16', [inputs], HALF_ONE * inputs), ('svh', 'F16', [outputs], HALF_ONE * outputs),
                           (marker, 'I32', [], struct.pack('<I', MUL1_MULTIPLIER))]
                if marker.startswith('fitq') and row_scales:
                    tensors.append(('srow', 'F32', [outputs], struct.pack('<f', 0.25) * outputs))
                for suffix, dtype, shape, data in tensors:
                    entries[prefix + '.' + suffix] = {'dtype': dtype, 'shape': shape,
                                                      'data_offsets': [len(payload), len(payload) + len(data)]}
                    weight_map[prefix + '.' + suffix] = 'experts.safetensors'
                    payload += data
                storage[prefix] = {'quant_format': 'exl3', 'bits_per_weight': storage_bits.get(prefix, words / 16)}
                if marker == 'mul1':
                    storage[prefix]['mul1_multiplier'] = MUL1_MULTIPLIER
    header = json.dumps(entries).encode()
    (folder / 'experts.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + payload)
    (folder / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': weight_map}))
    (folder / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41', 'text_config': config_text}))
    return {'tensor_storage': storage}


class VirtualPackTest(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(tempfile.mkdtemp(prefix='make_virtual_pack_test.'))
        self.addCleanup(shutil.rmtree, self.folder)
        native_pack(self.folder / 'original.anemone')

    def build(self, output_name, *options, checkpoint='checkpoint', config_text=None, storage_bits=None,
               markers=None, tile_words=None, row_scales=True, layers=range(LAYERS), quantization_update=None):
        """The tool's run on CHECKPOINT (made on first use) into OUTPUT_NAME.exl3map; quantization_update's members
        replace quantization_config.json's (None: removed)"""
        hybrid, quantization_path = self.folder / checkpoint, self.folder / (checkpoint + '.quantization_config.json')
        if not hybrid.exists():
            quantization = hybrid_checkpoint(hybrid, dict(GEOMETRY, **(config_text or {})), storage_bits or {},
                                             markers, tile_words, row_scales, layers)
            for key, value in (quantization_update or {}).items():
                quantization.pop(key) if value is None else quantization.__setitem__(key, value)
            quantization_path.write_text(json.dumps(quantization))
        output = self.folder / (output_name + '.exl3map')
        done = subprocess.run([sys.executable, '-I', str(TOOL), '--native', str(self.folder / 'original.anemone'),
                               '--hybrid', str(hybrid), '--output', str(output), '--exl3-config',
                               str(quantization_path), *options], capture_output=True, text=True)
        return done, output

    def refused(self, name, message, *options, **checkpoint):
        done, output = self.build(name, *options, checkpoint=name, **checkpoint)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(message, done.stderr)
        self.assertFalse(output.exists() or output.with_name(output.name + '.descriptor.json').exists())

    def test_digest_cache_gives_the_same_map(self):
        cache = self.folder / 'digests.json'
        outputs = []
        for name in ('uncached', 'cached', 'again'):
            done, output = self.build(name, '--exl3-source', SOURCE,
                                      *(('--digest-cache', str(cache)) if name != 'uncached' else ()))
            self.assertEqual(done.returncode, 0, done.stderr)
            outputs.append((done.stdout, output.read_bytes()))
        self.assertIn('(0 from the cache)', outputs[1][0])
        self.assertIn('digesting 0 expert extents', outputs[2][0])
        self.assertEqual(outputs[0][1], outputs[1][1])
        self.assertEqual(outputs[0][1], outputs[2][1])

    def test_builds_from_config_with_descriptor(self):
        record = self.folder / 'capture.json'
        record.write_text('{}')
        first, output = self.build('first', '--exl3-source', SOURCE)
        self.assertEqual(first.returncode, 0, first.stderr)
        second, again = self.build('second', '--exl3-source', SOURCE, '--quality-record', str(record))
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(output.read_bytes(), again.read_bytes())
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['quantiser']['source'], SOURCE)
        self.assertEqual(descriptor['map']['sha256'], hashlib.sha256(output.read_bytes()).hexdigest())
        self.assertEqual(descriptor['experts']['matrices'], {kind: [rows, columns] for kind, rows, columns in KINDS})
        self.assertEqual(descriptor['widths']['1']['w2'], {'K2.5': EXPERTS})
        self.assertEqual(descriptor['widths_summary'],
                         {'matrices': {'K3': 6, 'K2.5': 6}, 'layers': {'K3': 1, 'K2.5': 1}})
        self.assertEqual(descriptor['quality'], {'status': 'none'})
        recorded = json.loads(again.with_name(again.name + '.descriptor.json').read_text())['quality']
        self.assertEqual(recorded['status'], 'recorded')
        self.assertEqual(recorded['sha256'], hashlib.sha256(b'{}').hexdigest())
        self.assertNotEqual(self.build('first', '--exl3-source', SOURCE)[0].returncode, 0)  # epochs are kept
        third, established = self.build('third', '--exl3-source', SOURCE, '--quality-established', REFERENCE)
        self.assertEqual(third.returncode, 0, third.stderr)
        self.assertEqual(output.read_bytes(), established.read_bytes())
        other = json.loads(established.with_name(established.name + '.descriptor.json').read_text())
        self.assertEqual(other.pop('quality'), {'status': 'established', 'reference': REFERENCE})
        self.assertEqual(other['map'].pop('file'), 'third.exl3map')
        del descriptor['quality'], descriptor['map']['file']
        self.assertEqual(other, descriptor)

    def test_formats_are_the_engines(self):
        """The tools' words, numbers, widths, row scales and rotations of the codebooks against the engine's entries
        (weight_format.c, and exl3_storage.h's width lists and row scale bytes)"""
        seam, table, storage = ((FORMATS / name).read_text() for name in
                                ('weight_format_seam.h', 'weight_format.c', 'exl3_storage.h'))
        numbers = {name: int(value) for name, value in re.findall(r'(WEIGHT_FORMAT_\w+)\s*=\s*(\d+)', seam)}
        with_row_scales = re.findall(r'codebook == (EXL3_CODEBOOK_\w+)',
                                     re.search(r'exl3_row_scale_bytes\(.*?\n}', storage, re.S)[0])
        row_scale_bytes = int(re.search(r'EXL3_FITQ_ROW_SCALE_BYTES (\d+)u', storage)[1])
        wide_rotation = int(re.search(r'EXL3_FITQ_WIDE_ROTATION (\d+)u', storage)[1])
        formats, row_scales, rotations = {}, {}, {}
        for name, entry in re.findall(r'\[(WEIGHT_FORMAT_\w+)\] = \{\s*(\..*?)\}', table, re.S):
            fields = dict(re.findall(r'\.(\w+)\s*=\s*([^,\s]+)', entry))
            if 'map_word' not in fields:
                continue
            if name == 'WEIGHT_FORMAT_FITQ2':  # no codebook of this tool: the engine reads such a folder as it lies
                self.assertEqual((fields['map_word'], fields['codebook']), ('"fitq2"', 'EXL3_CODEBOOK_FITQ2'))
                self.assertNotIn('fitq2', [word for _, word, _ in make_virtual_pack.CODEBOOKS.values()])
                continue
            word, codebook = fields['map_word'].strip('"'), fields['codebook']
            widths = codebook.replace('CODEBOOK_MUL1', 'WIDTHS').replace('CODEBOOK_', '') + (
                '_WIDTHS' if codebook != 'EXL3_CODEBOOK_MUL1' else '')
            listed = re.search(rf'#define {widths}\(ROW, \.\.\.\)(.*?[^\\])\n', storage, re.S)[1]
            formats[word] = (numbers[name], tuple(int(float(width.replace('_', '.')) * make_virtual_pack.TILE_WORDS_PER_K)
                                                  for width in re.findall(r'ROW\(k(\w+),', listed)))
            if codebook in with_row_scales:
                row_scales[word] = row_scale_bytes
                self.assertIn(fields.get('input_rotation'), (None, 'EXL3_FITQ_WIDE_ROTATION'))
                rotations[wide_rotation if 'input_rotation' in fields else fitq_sidecar.ROTATION] = word
        self.assertEqual({word: (number, widths) for number, word, widths in make_virtual_pack.CODEBOOKS.values()}, formats)
        self.assertEqual({word: scale[-1] for word, scale in make_virtual_pack.ROW_SCALES.items()}, row_scales)
        self.assertEqual(fitq_sidecar.CODEBOOKS, rotations)
        self.assertEqual((EXL3_FORMAT, A4NX_FORMAT, FITQ_FORMAT), tuple(formats[word][0] for word in ('mul1', 'a4nx', 'fitq')))

    def test_config_option(self):
        config = self.folder / 'config.json'
        config.write_text(json.dumps({'text_config': GEOMETRY}))
        self.refused('other', 'not a routed expert', '--exl3-source', SOURCE, config_text={'n_routed_experts': 1})
        done, output = self.build('given', '--exl3-source', SOURCE, '--config', str(config), checkpoint='other')
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['architecture']['config_sha256'], hashlib.sha256(config.read_bytes()).hexdigest())

    def test_refusals(self):
        self.refused('unknown', 'give its provenance with --exl3-source')
        self.refused('both', 'recorded or established, not both', '--exl3-source', SOURCE, '--quality-record',
                     str(self.folder / 'capture.json'), '--quality-established', REFERENCE)
        self.refused('empty', 'needs the reference', '--exl3-source', SOURCE, '--quality-established', ' ')
        self.refused('sourceless', 'needs the checkpoint\'s provenance', '--exl3-source', ' \t')
        self.refused('wide', 'expert geometry', '--exl3-source', SOURCE, config_text={'hidden_size': 2 * HIDDEN})
        self.refused('short', 'not a routed expert', '--exl3-source', SOURCE, config_text={'n_routed_experts': 1})
        self.refused('more', 'kept original) of 3 experts', '--exl3-source', SOURCE,
                     config_text={'n_routed_experts': 3})
        self.refused('nameless', 'no positive integer num_hidden_layers', '--exl3-source', SOURCE,
                     config_text={'num_hidden_layers': None})
        self.refused('bits', 'quantization_config disagrees with the trellis', '--exl3-source', SOURCE,
                     storage_bits={'layers.1.ffn.experts.0.w1': 3.0})


    def a4nx_markers(self, marker='a4nx', layers=range(LAYERS)):
        return {f'layers.{layer}.ffn.experts.{expert}.{kind}': marker for layer in layers
                for expert in range(EXPERTS) for kind, *_ in KINDS}

    def test_a4nx(self):
        markers = self.a4nx_markers()
        markers.update(self.a4nx_markers('q4nx', layers=(1,)))  # a checkpoint written before the rename
        done, output = self.build('a4nx', '--exl3-source', SOURCE, checkpoint='a4nx', markers=markers)
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['format_version'], 2)
        self.assertEqual(descriptor['codebooks'], {str(layer): {kind: 'a4nx' for kind, *_ in sorted(KINDS)}
                                                   for layer in range(LAYERS)})
        self.assertEqual(descriptor['widths_summary'],
                         {'matrices': {'K3': 6, 'K2.5': 6}, 'layers': {'K3': 1, 'K2.5': 1}})
        manifest = output.read_bytes()
        tables = manifest[manifest.index(b'ANEMONE\0'):]
        head = pack.HEADER_RECORD.unpack_from(tables, 0)
        extent_count, unit_count, tensor_count = head[7:10]
        tensor_begin = BLOCK + extent_count * 32 + unit_count * 8
        formats = [pack.TENSOR_RECORD.unpack_from(tables, tensor_begin + index * 64)[TENSOR_FORMAT_FIELD]
                   for index in range(tensor_count)]
        self.assertEqual(sorted(formats), [0] + [A4NX_FORMAT] * (LAYERS * EXPERTS * len(KINDS)))
        mul1 = json.loads(self.build('mul1', '--exl3-source', SOURCE)[1].with_name(
            'mul1.exl3map.descriptor.json').read_text())
        self.assertEqual(mul1['format_version'], 1)
        self.assertNotIn('codebooks', mul1)

    def map_formats(self, output):
        """the map's tensors' weight formats by name"""
        manifest = output.read_bytes()
        tables = manifest[manifest.index(b'ANEMONE\0'):]
        head = pack.HEADER_RECORD.unpack_from(tables, 0)
        extent_count, unit_count, tensor_count = head[7:10]
        tensor_begin = BLOCK + extent_count * 32 + unit_count * 8
        name_begin = tensor_begin + tensor_count * 64
        records = [pack.TENSOR_RECORD.unpack_from(tables, tensor_begin + index * 64) for index in range(tensor_count)]
        return {bytes(tables[name_begin + r[3]:name_begin + r[3] + r[4]]).decode(): r[TENSOR_FORMAT_FIELD]
                for r in records}

    def test_mixed_widths(self):
        """w1 and w3 at K2.5, w2 at K3 in layer 0 (the 3.0 bpw delta pack's 2.5d3.0 layers)"""
        split = {0: {'w1': 40, 'w2': 48, 'w3': 40}, 1: 48}
        done, output = self.build('split', '--exl3-source', SOURCE, checkpoint='split', tile_words=split,
                                  markers=self.a4nx_markers())
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['widths']['0'], {'w1': {'K2.5': EXPERTS}, 'w2': {'K3': EXPERTS},
                                                     'w3': {'K2.5': EXPERTS}})
        self.assertEqual(descriptor['widths_summary'],
                         {'matrices': {'K2.5': 4, 'K3': 8}, 'layers': {'mixed': 1, 'K3': 1}})

    def delta(self, name, *options, **changes):
        """the delta pack: layer 1 alone, A4NX, w1 and w3 at K2.5 and w2 at K3 (uniform=True: K3, the manifest's
        bpw_proj null and the rate in its shard file's name); layer 0 left original"""
        manifest = self.folder / (name + '.manifest.json')
        uniform = changes.pop('uniform', False)
        entry = {'file': 'shards/L01-3.0.safetensors', 'layer': 1, 'bpw_proj': None} if uniform else {
            'file': 'shards/L01-2.5d3.0.safetensors', 'layer': 1, 'bpw_proj': changes.pop('bpw_proj', [2.5, 2.5, 3.0])}
        if uniform:
            changes['tile_words'] = {1: 48}
        manifest.write_text(json.dumps({'format': 'synthetic', 'mxfp4_layers': [0], 'a4nx_shards': [entry]}))
        checkpoint = dict(checkpoint=name, layers=(1,), markers=self.a4nx_markers(layers=(1,)),
                          tile_words={1: {'w1': 40, 'w2': 48, 'w3': 40}},
                          quantization_update={'tensor_storage': None, 'source_expert_layers': [0]})
        checkpoint.update(changes)
        return self.build(name, '--exl3-source', SOURCE, '--exl3-manifest', str(manifest), *options, **checkpoint)

    def test_delta_pack(self):
        done, output = self.delta('delta', '--original-layers', '0')
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['format_version'], 3)
        self.assertEqual(descriptor['original_layers'], [0])
        self.assertEqual(list(descriptor['widths']), ['1'])
        self.assertEqual(descriptor['codebooks'], {'1': {kind: 'a4nx' for kind, *_ in sorted(KINDS)}})
        self.assertEqual(descriptor['widths_summary'], {'matrices': {'K2.5': 4, 'K3': 2}, 'layers': {'mixed': 1}})
        formats = self.map_formats(output)
        for (layer, expert, (kind, *_)) in ((l, e, k) for l in range(LAYERS) for e in range(EXPERTS) for k in KINDS):
            self.assertEqual(formats[f'layers.{layer}.ffn.experts.{expert}.{kind}.weight'],
                             NATIVE_EXPERT_FORMAT if layer == 0 else A4NX_FORMAT)
        result = json.loads(output.with_suffix('.exl3map.json').read_text())
        self.assertEqual(result['manifest_sha256'],
                         hashlib.sha256((self.folder / 'delta.manifest.json').read_bytes()).hexdigest())

    def test_delta_pack_more_original(self):
        """a checkpoint of both layers that names none original, layer 0 kept original (a PRO layer's)"""
        done, output = self.delta('more', '--original-layers', '0', layers=(0, 1),
                                  markers=self.a4nx_markers(layers=(0, 1)),
                                  tile_words={0: {'w1': 40, 'w2': 48, 'w3': 40}, 1: {'w1': 40, 'w2': 48, 'w3': 40}},
                                  quantization_update={'tensor_storage': None, 'source_expert_layers': []})
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['original_layers'], [0])
        self.assertEqual(list(descriptor['widths']), ['1'])
        formats = self.map_formats(output)
        for expert in range(EXPERTS):
            self.assertEqual(formats[f'layers.0.ffn.experts.{expert}.w2.weight'], NATIVE_EXPERT_FORMAT)
            self.assertEqual(formats[f'layers.1.ffn.experts.{expert}.w2.weight'], A4NX_FORMAT)

    def test_delta_pack_uniform(self):
        done, output = self.delta('uniform', '--original-layers', '0', uniform=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['widths_summary'], {'matrices': {'K3': 6}, 'layers': {'K3': 1}})

    def test_delta_pack_refusals(self):
        self.refused_delta('other', 'the checkpoint leaves layers [0] original', '--original-layers', '1')
        self.refused_delta('none', 'the checkpoint leaves layers [0] original')
        self.refused_delta('disagrees', 'quantization_config disagrees with the trellis', '--original-layers', '0',
                           bpw_proj=[3.0, 3.0, 3.0])
        self.refused('unlisted', 'no tensor_storage', '--exl3-source', SOURCE, '--original-layers', '0', layers=(1,),
                     markers=self.a4nx_markers(layers=(1,)), quantization_update={'tensor_storage': None})

    def refused_delta(self, name, message, *options, **changes):
        done, output = self.delta(name, *options, **changes)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(message, done.stderr)
        self.assertFalse(output.exists() or output.with_name(output.name + '.descriptor.json').exists())

    def test_a4nx_refusals(self):
        self.refused('q4n', 'one of mul1, a4nx, q4nx, fitq, fitq_h1024 is supported', '--exl3-source', SOURCE,
                     markers=self.a4nx_markers('q4n', layers=(0,)))
        self.refused('k4', 'a4nx K=4 is not supported', '--exl3-source', SOURCE, markers=self.a4nx_markers(),
                     tile_words={0: 64, 1: 40})
        mixed = {f'layers.0.ffn.experts.1.{kind}': 'a4nx' for kind, *_ in KINDS}
        self.refused('mixed', 'one codebook a (layer, kind)', '--exl3-source', SOURCE, markers=mixed)

    def test_fitq(self):
        done, output = self.build('fitq', '--exl3-source', SOURCE, checkpoint='fitq',
                                  markers=self.a4nx_markers('fitq'))
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['format_version'], 2)
        self.assertEqual(descriptor['codebooks'], {str(layer): {kind: 'fitq' for kind, *_ in sorted(KINDS)}
                                                   for layer in range(LAYERS)})
        manifest = output.read_bytes()
        tables = manifest[manifest.index(b'ANEMONE\0'):]
        head = pack.HEADER_RECORD.unpack_from(tables, 0)
        extent_count, unit_count, tensor_count = head[7:10]
        tensor_begin = BLOCK + extent_count * 32 + unit_count * 8
        records = [pack.TENSOR_RECORD.unpack_from(tables, tensor_begin + index * 64) for index in range(tensor_count)]
        experts = [record for record in records if record[TENSOR_FORMAT_FIELD] != 0]
        self.assertEqual({record[TENSOR_FORMAT_FIELD] for record in experts}, {FITQ_FORMAT})
        for record in experts:
            outputs, inputs = record[7:9]
            bits_x2 = 6 if record[12] == 3 else 5
            self.assertEqual(record[1], outputs * inputs * bits_x2 // 16 + 2 * (inputs + outputs) +
                             ROW_SCALE_BYTES * outputs)
        self.refused('fitq_no_row_scales', "srow", '--exl3-source', SOURCE, markers=self.a4nx_markers('fitq'),
                     row_scales=False)

    def test_fitq_wide_rotation(self):
        """FITQ's rot_in 1024 gate and up matrices (fitq_h1024) beside H128 down ones (fitq)"""
        words = {kind: 'fitq' if inputs < outputs else 'fitq_h1024' for kind, outputs, inputs in KINDS}
        markers = {prefix: words[prefix.rsplit('.', 1)[1]] for prefix in self.a4nx_markers('fitq')}
        done, output = self.build('wide', '--exl3-source', SOURCE, checkpoint='wide', markers=markers)
        self.assertEqual(done.returncode, 0, done.stderr)
        descriptor = json.loads(output.with_name(output.name + '.descriptor.json').read_text())
        self.assertEqual(descriptor['codebooks'], {str(layer): words for layer in range(LAYERS)})
        manifest = output.read_bytes()
        tables = manifest[manifest.index(b'ANEMONE\0'):]
        extent_count, unit_count, tensor_count = pack.HEADER_RECORD.unpack_from(tables, 0)[7:10]
        records = [pack.TENSOR_RECORD.unpack_from(tables, BLOCK + extent_count * 32 + unit_count * 8 + index * 64)
                   for index in range(tensor_count)]
        self.assertEqual({record[7] < record[8] for record in records if record[TENSOR_FORMAT_FIELD] == FITQ_FORMAT},
                         {False})
        self.assertEqual({record[7] < record[8] for record in records
                          if record[TENSOR_FORMAT_FIELD] == FITQ_FORMAT + 1}, {True})

    def test_fitq_native_pack(self):
        head = pack.HEADER_RECORD.unpack_from((self.folder / 'original.anemone').read_bytes(), 0)
        native = {'pack_header_digest': head[11], 'pack_bytes': head[4]}
        markers = self.a4nx_markers('fitq')
        done, _ = self.build('same', '--exl3-source', SOURCE, checkpoint='same', markers=markers,
                             quantization_update={'fitq': dict(native, fitq='same.fitq')})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn('not checked', done.stdout)
        done, _ = self.build('legacy', '--exl3-source', SOURCE, checkpoint='legacy', markers=markers,
                             quantization_update={'fitq': {'fitq': 'legacy.fitq'}})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('records no native pack', done.stdout)
        for name, key in (('other_digest', 'pack_header_digest'), ('other_size', 'pack_bytes')):
            self.refused(name, "another checkpoint's pack", '--exl3-source', SOURCE, markers=markers,
                         quantization_update={'fitq': dict(native, **{key: native[key] + BLOCK})})
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(fitq_sidecar.native_pack([native, dict(native, model_type='deepseek_v41')]), native)
            self.assertIsNone(fitq_sidecar.native_pack([{}, {'model_type': 'deepseek_v41'}]))
        self.assertIn('not checked', printed.getvalue())
        for models in ([native, {}], [native, dict(native, pack_bytes=BLOCK)]):
            with self.assertRaises(fitq_file.FitqError):
                fitq_sidecar.native_pack(models)


if __name__ == '__main__':
    unittest.main()
