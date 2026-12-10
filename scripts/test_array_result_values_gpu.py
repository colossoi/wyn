"""Check handwritten gathers, tiled outputs, and published tuple values on both backends."""

import argparse
import json
from itertools import accumulate
from pathlib import Path
import struct
import subprocess
import tempfile

from test_dispatch_loop_gpu import ROOT, VIZ, WYN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-validate", action="store_true",
                        help="disable viewer GPU layers while keeping compiler SPIR-V validation")
    options = parser.parse_args()
    gathers = {
        "gather_literal_rows": [10*r + 2*c + k for k in range(2) for c in range(2) for r in range(3)],
        "gather_ranked_map": [100*r + 10*c + k for k in range(4) for c in range(3) for r in range(2)],
        "gather_repeated_cells": [0, 11, 20, 31, 40, 51, 60, 71] * 2,
    }
    tuple_entry = "projected_tuple_7_kept"
    inputs = [3, -2, 1, 0, 7]
    count_entry = "projected_tuple_1_kept"
    expected_tuple = [[x, [x > 1, x + 1]] for x in inputs if x > 0]
    tiles = {
        7: [0, 1, 2, 3, 1, 2, 3, 4, 4, 5, 6, -1, 5, 6, 7, -1],
        8: [0, 1, 2, 3, 1, 2, 3, 4, 4, 5, 6, 7, 5, 6, 7, 8],
    }
    tiled = {}
    for count, values in tiles.items():
        metadata = list(range(2, count + 2))
        rows = [[i, i + 1, i + 2] for i in range(count)]
        for kind, other in (("mapped", metadata), ("reduced", sum(metadata))):
            entry = f"tiled_{kind}_{count}"
            results = {"result_0": values, "result_1": other}
            tiled[entry] = results
            tiled[f"{entry}_kept"] = results | {"result_2": rows}
    scratch_entry = "scratch_scatter_after_update"
    tiled[scratch_entry] = {
        "result_0": [2, 4, 3, 1, 12, 14, 13, 11],
        "result_1": [7, 27],
    }
    pairs = [(0, 0), (1, 2), (0, 2), (31, 31)]
    positions = [[float(4*i+j) for j in range(4)] for i in range(32)]
    updated = [row.copy() for row in positions]
    for a, b in pairs:
        old_a, old_b = updated[a], updated[b]
        updated[a] = [x + 1 for x in old_a]
        updated[b] = [x - 1 for x in old_b]
    scan_rows = [list(range(32)), list(range(-16, 16))]
    scans = [[sum(row[:i+1]) + sum(row) + 1 for i in range(32)] for row in scan_rows]
    keys = [i % 7 for i in range(257)]
    total = sum(keys)
    rows = [[x + i for i in range(5)] for x in (10, 20, 30)]
    transport = {
        "runtime_rows": {"result_0": [x for row in rows for x in row], "result_1": 60},
        "row_extents": {"result_0": len(rows), "result_1": [len(row) for row in rows]},
    }
    dense = [i % 31 - 15 for i in range(257)]
    shared_pairs = [[x, x > 0] for x in inputs]
    cube = [[100*x + 10*j + k, k == j] for x in inputs for j in range(2) for k in range(3)]
    hypercube = [[1000*x + 100*i + 10*j + k, k == j]
                 for x in inputs for i in range(4) for j in range(2) for k in range(3)]
    branch_shapes = [(2, 3, 4), (2, 0, 4), (2, 3, 0)]
    branched = {
        ("branched_product", (a, b, c)): {
            "result_0": [[x+i+j, k == j] if x > 0 else [x-i-j, k == i]
                         for x in inputs for i in range(a) for j in range(b) for k in range(c)],
            "result_1": sum(inputs),
        }
        for a, b, c in branch_shapes
    }
    affine_inputs = [(int(i % 67 != 0) << 16) + i % 7 for i in range(257)]
    def compose(a, b):
        return ((a >> 16) * (b >> 16) << 16) + (a & 65535) * (b >> 16) + (b & 65535)
    ordered = list(accumulate(affine_inputs, compose, initial=65536))[1:]
    carry_rows = [[(i*i + j) % 31 for j in range(4)] for i in range(519)]
    row_prefixes = list(zip(*(accumulate(column) for column in zip(*carry_rows))))
    fixtures = [
        ("cases/record_loop_array_production.wyn", [], {
            ("advance_arrays", n): {
                "result_0": [1, 2] if n == 0 else [10+n-1, 20+n-1, 30+n-1],
                "result_1": [10+n, 20+n, 30+n],
            } for n in (0, 1, 3)
        }),
        ("cases/record_update_preserves_bool_array.wyn", [], {
            "increment_counts": {"increment_counts": [
                dict(bits=[False, True], count=8), dict(bits=[True, False], count=-1),
            ]},
            "nested_counts": {"nested_counts": [
                dict(bits=[[[False, True], [True, False], [False, True]],
                           [[True, False], [False, True], [True, False]]], count=8),
            ]},
            "empty_counts": {"empty_counts": [dict(bits=[], count=8)]},
        }),
        ("cases/tuple_array_operations_projected_tuple_1.wyn", ["--graphics"],
         {count_entry: {count_entry: sum(x > 0 for x in inputs)}}),
        ("cases/record_update_backend.wyn", ["-O"], {"check": {"check": [
            dict(x=0, low=1, high=3, flow=1, fhigh=3, previous=3, fprevious=3, seed=2, error=-1, valid=False),
            dict(x=2.25, low=2, high=3, flow=-1, fhigh=3, previous=3, fprevious=3, seed=2, error=-1, valid=True),
        ]}}),
        ("cases/entry_result_backing.wyn", [], {
            "views": {"result_0": [1, 0, 3, 2], "result_1": [1, 0]},
            "bump": {"bump": [2, 1, 4, 3]},
            "observed": {"result_0": [1, 0, 3, 2], "result_1": [2, 1, 4, 3]},
            "captured": {"captured": [0, 1, 2, 3]},
            "both": {"result_0": [2, 1, 4, 3], "result_1": [2, 1]},
            "prefix": {"prefix": [2, 1]},
            "add_length": {"add_length": [5, 4, 7, 6]},
            "first_and_all": {"result_0": 1, "result_1": [2, 1, 4, 3]},
            "later": {"result_0": [2, 1, 4, 3], "result_1": 1},
            "repeated": {"repeated": [2, 0, 6, 4]},
        }),
        ("cases/ordered_carry.wyn", [], {"prefixes": {"prefixes": ordered}, "doubled": {"doubled": list(accumulate(2*x for x in affine_inputs))}}),
        ("cases/local_collective_storage_scan_rows.wyn", [],
         {"scan_rows": {"scan_rows": [list(row) for row in row_prefixes]}}),
        ("cases/memory_ir_boundary_products.wyn", [], {
            "nested_products": {"nested_products": [[x+i, i % 2 == 0] for x in inputs for i in range(3)]},
            **branched,
            "product_cube": {"product_cube": cube},
            "shared_cube": {"result_0": cube, "result_1": 100 * inputs[0]},
            "shared_nested": {"result_0": [[100*x+10*j+k, [k == j, x-k]]
                                         for x in inputs for j in range(2) for k in range(3)],
                              "result_1": inputs[0]},
            "paired": {"result_0": cube, "result_1": sum(inputs)},
            "shared_pairs": {"result_0": shared_pairs, "result_1": shared_pairs},
            "branch_rows": {"branch_rows": [[x, k == j] if x > 0 else [k, j == 0]
                                          for x in inputs for j in range(2) for k in range(3)]},
            "product_hypercube": {"product_hypercube": hypercube}}),
        ("cases/memory_ir_scratch.wyn", [], {"fresh_scratch": {
            "result_0": inputs, "result_1": [x + 1 for x in inputs]}}),
        ("cases/memory_ir_scratch_sized_scratch.wyn", [], {
            "sized_scratch": {"sized_scratch": inputs}, "scratch_length": {"scratch_length": 17},
            "filtered_scratch": {"filtered_scratch": [x for x in inputs if x > 0]}}),
        ("cases/memory_ir_scratch_local_scratch.wyn", [], {
            "local_scratch": {"local_scratch": [2*x+1 for x in inputs]},
            "local_scatter": {"local_scatter": [x+1 for x in inputs]}}),
        ("cases/host_uninitialized_scratch.wyn", [], {"consume_scratch": {"consume_scratch": [x+1 for x in reversed(inputs)]}}),
        ("cases/parallel_dense_result.wyn", [], {
            "affine": {"affine": [3*x - 1 for x in dense]},
            "rows": {"rows": [[x, x+1] for x in dense]},
            "paired": {"result_0": [x+1 for x in dense], "result_1": [x-1 for x in dense]},
            "plus": {"plus": list(range(6))},
            "strict_predicate": {"strict_predicate": [0, 1]},
        }),
        ("cases/egglog_constant_folding.wyn", [], {"main": {"main": 5}}),
        ("cases/conditional_input_views.wyn", [], {
            "pick": {"pick": [21, 22, 23]}, "first": {"first": 11}, "per_element": {"per_element": [21, 12]},
            "shared_choice": {"shared_choice": [43, 23]},
        }),
        ("cases/collective_consumers.wyn", [], {
            "filtered_totals": {"result_0": list(accumulate(inputs)), "result_1": 3, "result_2": 11},
            "prefix_plus_total": {"prefix_plus_total": [p + total for p in accumulate(keys)]},
            "plus_total": {"plus_total": [x + total for x in keys]},
            "bucket_totals": {"bucket_totals": [sum(x + total for x in keys if x % 3 == b) for b in range(3)]},
            "sliced_rows": {"sliced_rows": [x for row in rows[1:] for x in row]},
        }),
        ("cases/memory_ir_rectangular_transport.wyn", [], transport),
        ("cases/memory_ir_rectangular_transport_optimized.wyn", ["-O"], transport),
        ("cases/memory_ir_region_motion.wyn", [], {
            "closed_reduction": {"closed_reduction": [13, 6, 12, 19]},
            "guarded_division": {"guarded_division": []},
        }),
        ("cases/runtime_array_branches_allocated_loop_0_main.wyn", [], {
            "allocated_loop_0_main": {"allocated_loop_0_main": [2, 3, 4, 5]},
            "stepped_window": {"stepped_window": [8]},
            "choice": {"choice": [2, 3, 4, 5]},
            "pair": {"pair": [2, 3, 4, 5]},
        }),
        ("cases/runtime_array_round_trip.wyn", [], {
            "length_queries_lower_without_materializing_array_elements_0_filtered_length": {
                "length_queries_lower_without_materializing_array_elements_0_filtered_length": [6, 4, 10],
            },
        }),
        ("cases/memory_ir_updates.wyn", [], {
            "keep_original": {"result_0": [9, 7], "result_1": [3, 7]},
            "keep_intermediate": {"result_0": [9, 5], "result_1": [9, 7]},
            "helper_snapshots": {"result_0": [5, 7], "result_1": [9, 7], "result_2": [3, 7]},
            "row_snapshots": {"result_0": [9, 7], "result_1": [3, 7]},
            "produced_snapshots": {"result_0": [9, 8], "result_1": [4, 8]},
        }),
        ("cases/product_column_shape.wyn", [], {
            "product_column_shape": {"product_column_shape": 28},
            "product_and_scalar": {"result_0": [[-3, -2], [10, 11]], "result_1": 3},
        }),
        ("cases/tuple_array_operations_tuple_index_3.wyn", ["--graphics"],
         {"tuple_index_3_main": {"result_0": 20, "result_1": [21, 22]}}),
        ("cases/nested_region_storage.wyn", [], {
            "branch_temp": {"branch_temp": [-1, 5, 7]},
            "pair_temp": {"result_0": 6, "result_1": 2},
            "indexed_temp": {"indexed_temp": 6},
            "product_args": {"product_args": 30},
        }),
        ("cases/region_collective_composition.wyn", [], {"in_loop": {"in_loop": 70}}),
        ("cases/tuple_reduce_seeds.wyn", [], {"loop_seed": {"loop_seed": 24.0}}),
        ("cases/rectangular_carry_view.wyn", [], {
            "max_tile": {"max_tile": [[2, 5], [6, 7]]},
            "tile_and_sum": {"tile_and_sum": 14},
        }),
        ("library/local_map_captures_are_computed_before_the_element_loop.wyn", [], {"main": {"main": scans}}),
        (ROOT / "testfiles/scalar_epilogues.wyn", [], {
            "attached": {"result_0": [9, 13, 6], "result_1": [0, 8, 16], "result_2": [8, 14]},
        }),
        ("cases/paired_array_updates.wyn", ["-O"], {"update_pairs": {"update_pairs": updated}}),
        ("cases/segmented_collectives.wyn", [], {
            "segmented_6_main": {"segmented_6_main": [0, 0]},
            "segmented_7_main": {"segmented_7_main": [[], []]},
        }),
        ("cases/segmented_flatmap.wyn", [], {
            "packed": {"packed": [1, 12, 13, 14]},
            "overflow": {"overflow": [0, -1, 2]},
            "ranges": {"ranges": [20, -7, 30, 31, 40, 41]},
        }),
        ("cases/filtered_segmented_flatmap.wyn", [], {"filtered_packed": {"filtered_packed": [0, 0, 0, 3, 0]}}),
        ("library/handwritten_gathers.wyn", [], {name: {name: values} for name, values in gathers.items()}),
        ("cases/tuple_array_operations_projected_tuple_7.wyn",
         ["--graphics"], {tuple_entry: {tuple_entry: expected_tuple}}),
        ("library/tiled_outputs.wyn", [], tiled),
    ]
    with tempfile.TemporaryDirectory(prefix="wyn-array-values-") as temporary:
        directory = Path(temporary)
        data = directory / "tuple-input.bin"
        data.write_bytes(struct.pack(f"<{len(inputs)}i", *inputs))
        records = directory / "records.bin"
        records.write_bytes(b"".join(struct.pack("<9fI", 3, 1, 4, 1, 2, 0, 0, 2, -1, valid) for valid in (0, 1)))
        rows = directory / "rows.bin"
        rows.write_bytes(struct.pack("<8i", 1, 2, 3, 4, 11, 12, 13, 14))
        def words(name, code, values, parameter=None):
            path = directory / (name + ".bin")
            path.write_bytes(struct.pack(f"<{len(values)}{code}", *values))
            return ["--input", f"{parameter or name}:{path}"]

        tiles_input = words("rectangular_carry", "i", [0, 0, 0, 0, 1, 2, 3, 4, 2, 5, 6, 7], "xs")
        region_xs = words("region_items", "i", [3, 7], "xs")
        region_loop = region_xs + ["--push-constant", "n:i32=2"]
        key_input = words("collective_keys", "i", keys, "xs")
        row_input = words("transport_xs", "i", [10, 20, 30], "xs")
        dense_input = words("dense_input", "i", dense, "xs")
        choices = words("choice_xs", "i", [11, 12], "xs") + words("choice_ys", "i", [21, 22, 23], "ys")
        cube_inputs = ["--input", f"xs:{data}", "--push-constant", "m:i32=2", "--push-constant", "n:i32=3"]
        permutation = words("permutation", "i", [1, 0, 3, 2], "xs")
        runtime_inputs = {
            **{("advance_arrays", n):
                words("record_loop_xs", "i", [1, 2], "xs")
                + words("record_loop_ys", "i", [10, 20, 30], "ys")
                + ["--push-constant", f"n:i32={n}"] for n in (0, 1, 3)},
            "increment_counts": words("bool_array_records", "i", [0, 1, 7, 1, 0, -2], "xs"),
            "nested_counts": words("nested_bool_records", "i", [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 7], "xs"),
            "empty_counts": words("empty_bool_records", "i", [0, 7], "xs"),
            count_entry: ["--input", f"projected_tuple_1_xs:{data}"],
            ("cases/record_update_backend.wyn", "check"): ["--input", f"xs:{records}"],
            **{("cases/entry_result_backing.wyn", entry): permutation
               for entry in ("views", "bump", "observed", "captured", "both", "prefix", "add_length", "first_and_all", "later", "repeated")},
            "doubled": words("doubled_inputs", "I", affine_inputs, "xs"),
            "prefixes": words("affine_inputs", "I", affine_inputs, "xs"),
            "scan_rows": words("carry_rows", "i", [x for row in carry_rows for x in row], "xs"),
            "product_cube": cube_inputs,
            "shared_cube": cube_inputs,
            "shared_nested": cube_inputs,
            ("cases/memory_ir_boundary_products.wyn", "paired"): cube_inputs,
            "branch_rows": cube_inputs,
            "shared_pairs": ["--input", f"xs:{data}"],
            "product_hypercube": cube_inputs + ["--push-constant", "l:i32=4"],
            "nested_products": ["--input", f"xs:{data}", "--push-constant", "n:i32=3"],
            "pick": choices + words("choose_false", "i", [0], "c"),
            "first": choices + words("choose_true", "i", [1], "c"),
            "per_element": choices,
            "shared_choice": choices,
            **{entry: ["--input", f"xs:{data}"] for entry in
               ("fresh_scratch", "sized_scratch", "local_scratch", "local_scatter", "filtered_scratch", "consume_scratch")},
            **{entry: dense_input for entry in ("affine", "rows", "paired")},
            "plus": ["--push-constant", "n:i32=2"],
            "scratch_length": ["--push-constant", "n:i32=17"],
            "strict_predicate": ["--push-constant", "n:i32=2"],
            "filtered_totals": ["--input", f"xs:{data}"],
            "prefix_plus_total": key_input,
            "plus_total": key_input,
            "bucket_totals": key_input,
            "sliced_rows": row_input + ["--push-constant", "n:i32=5"],
            "row_extents": row_input + ["--push-constant", "n:i32=4"],
            "runtime_rows": row_input + ["--push-constant", "n:i32=4"],
            "closed_reduction": words("closed_xs", "i", [3, -4, 2, 9], "xs"),
            "guarded_division": words("empty_xs", "i", [], "xs") + ["--push-constant", "d:i32=0"],
            "allocated_loop_0_main": ["--push-constant", "allocated_loop_0_n:i32=6"],
            "stepped_window": ["--push-constant", "trips:i32=1"],
            "choice": ["--push-constant", "n:i32=6", "--push-constant", "b:u32=1"],
            "pair": ["--push-constant", "n:i32=6", "--push-constant", "trips:i32=2"],
            "length_queries_lower_without_materializing_array_elements_0_filtered_length":
                ["--input", f"xs:{data}"],
            "keep_original": region_xs,
            "keep_intermediate": region_xs,
            "helper_snapshots": region_xs,
            "row_snapshots": region_xs,
            "produced_snapshots": region_xs,
            "product_and_scalar": words("mixed_xs", "i", [-3, 10], "xs"),
            "product_column_shape": words("column_xs", "i", [-3, 10], "xs")
                                    + words("column_row", "i", [7, 8, 9], "row")
                                    + ["--push-constant", "i:i32=1"],
            "tuple_index_3_main": words("tuple_index_3_xs", "i", [-3, 10, -7, 20])
                                  + ["--push-constant", "i:i32=1"],
            "branch_temp": region_xs + words("region_guards", "i", [-1, 2, 4], "ns"),
            "pair_temp": region_loop,
            "indexed_temp": region_loop,
            "product_args": region_loop,
            "in_loop": words("loop_items", "i", [1, 2, 3], "xs") + ["--push-constant", "n:i32=2"],
            "loop_seed": words("seed_items", "f", [1, 2, 3], "xs"),
            "max_tile": tiles_input,
            "tile_and_sum": tiles_input,
            ("library/local_map_captures_are_computed_before_the_element_loop.wyn", "main"):
                words("scan_rows", "i", [x for row in scan_rows for x in row], "xs"),
            "attached": (words("scalars", "i", [1, 5, -2], "xs") + words("seed", "i", [5])
                         + ["--push-constant", "n:i32=3"]),
            "update_pairs": words("input", "f", [x for row in positions for x in row])
                            + words("pairs", "i", [i for pair in pairs for i in pair]),
            "segmented_6_main": words("segmented_6_xs", "i", list(range(34))),
            "segmented_7_main": words("segmented_7_xs", "i", list(range(34))),
            "packed": words("packed_arena", "i", [0]*8, "arena") + words("row", "i", [10, 20, 30]),
            "overflow": words("overflow_arena", "i", [0], "arena"),
            "ranges": words("dest", "i", [-7]*6) + ["--push-constant", "bias:i32=10"],
            "filtered_packed": words("filtered_arena", "i", [0]*32, "arena") + ["--push-constant", "limit:i32=5"],
        }
        for a, b, c in branch_shapes:
            runtime_inputs["branched_product", (a, b, c)] = [
                "--input", f"xs:{data}", "--push-constant", f"a:i32={a}",
                "--push-constant", f"b:i32={b}", "--push-constant", f"c:i32={c}",
            ]
        for target, suffix in (("spirv", "spv"), ("wgsl", "wgsl")):
            for fixture, flags, cases in fixtures:
                shader = directory / f"array-values.{suffix}"
                subprocess.run(
                    [WYN, "build", str(ROOT / "tests/compiler" / fixture), *flags,
                     "-t", target, "-o", str(shader)], check=True, timeout=60,
                )
                if target == "spirv":
                    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(shader)],
                                   check=True, timeout=60)
                for case, expected_results in cases.items():
                    entry = case[0] if isinstance(case, tuple) else case
                    command = [VIZ, "pipeline", str(shader), "--headless", "--no-config",
                               "--entry", entry]
                    for name in expected_results:
                        output = directory / f"{name}.json"
                        output.unlink(missing_ok=True)
                        command += ["--output", f"{name}:{output}"]
                    command += runtime_inputs.get((fixture, case), runtime_inputs.get(case, []))
                    if entry == tuple_entry:
                        command += ["--input", f"projected_tuple_7_xs:{data}"]
                    if entry == scratch_entry:
                        command += ["--input", f"xs:{rows}"]
                    if options.no_validate:
                        command.append("--no-validate")
                    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
                    diagnostic = run.stdout + run.stderr
                    if run.returncode or "Validation Error" in diagnostic:
                        raise RuntimeError(f"{target} {case}:\n{diagnostic}")
                    for name, expected in expected_results.items():
                        result = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
                        actual = result["backing_buffer"] if isinstance(result, dict) else result
                        assert actual == expected, (target, case, name, actual, expected)
                    print(f"{target} {case}: values match", flush=True)


if __name__ == "__main__":
    main()
