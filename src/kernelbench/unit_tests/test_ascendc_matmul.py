"""CPU-only regression tests for the optional Matmul Host ABI."""
from dataclasses import replace
from pathlib import Path

import pytest

from kernelbench.backends.errors import SpecValidationError, StaticRejectionError
from kernelbench.backends.generator import generated_names, render_project, TEMPLATE_VERSION
from kernelbench.backends.security import validate_candidate_source
from kernelbench.backends.spec import AscendCSpec, extract_literal_tiling


def spec():
    return AscendCSpec.from_mapping({
        "op_name": "gemm", "entrypoint": "gemm_entry",
        "inputs": [
            {"name": "a", "dtype": "float32", "shape": ["literal(17)", "literal(35)"]},
            {"name": "b", "dtype": "float32", "shape": ["literal(35)", "literal(31)"]},
            {"name": "bias", "dtype": "float32", "shape": ["literal(31)"]},
        ],
        "outputs": [{"name": "c", "dtype": "float32", "shape": ["literal(17)", "literal(31)"]}],
        "block_dim": 20,
    })


def candidate(mode="cube", cube_only=True, header=True, transform=lambda source: source):
    kernel = '#include "kernel_operator.h"\n'
    if cube_only:
        kernel += '#define ASCENDC_CUBE_ONLY\n'
    if header:
        kernel += '#include "lib/matmul_intf.h"\n'
    kernel += '''extern "C" __global__ __aicore__ void gemm_entry(
        GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling) {
        GET_TILING_DATA(data, tiling);
    }'''
    return (
        f"ASCENDC_OP_SPEC = {spec().to_dict()!r}\n"
        f"ASCENDC_TILING = {{'matmul': {{'a': 0, 'b': 1, 'mode': {mode!r}}}}}\n"
        f"ASCENDC_KERNEL_SOURCE = {transform(kernel)!r}\n"
        "class ModelNew:\n"
        "    def forward(self, a, b, bias):\n"
        "        return ascendc_binding.gemm_entry(a, b, bias)\n"
    )


@pytest.mark.parametrize("ta,tb", [(False, False), (False, True), (True, False), (True, True)])
def test_matmul_schema_round_trip(ta, tb):
    tiling = spec().parse_tiling({"matmul": {"a": 0, "b": 1, "transpose_a": ta, "transpose_b": tb, "bias": 2}})
    assert tiling.matmul.transpose_a == ta
    assert tiling.matmul.transpose_b == tb
    assert spec().parse_tiling(tiling.to_dict()) == tiling


@pytest.mark.parametrize("raw", [None, {}, {"a": 0}, {"a": True, "b": 1},
    {"a": -1, "b": 1}, {"a": 0, "b": 8}, {"a": 0, "b": 1, "bias": 0},
    {"a": 0, "b": 1, "mode": "auto"}, {"a": 0, "b": 1, "transpose_b": 1},
    {"a": 0, "b": 1, "arbitrary_host_cpp": "x"}])
def test_invalid_matmul_schema(raw):
    with pytest.raises(SpecValidationError):
        spec().parse_tiling({"matmul": raw})


def test_matmul_rejects_unsupported_dtype_rank_and_multiple_outputs():
    for change in ({"dtype": "float16"}, {"shape": ["literal(35)"]}):
        s = spec()
        s.inputs[0].update(change)
        with pytest.raises(SpecValidationError, match="rank 2 float32"):
            s.parse_tiling({"matmul": {"a": 0, "b": 1}})
    s = spec()
    with pytest.raises(SpecValidationError, match="one output"):
        replace(s, outputs=s.outputs * 2).parse_tiling({"matmul": {"a": 0, "b": 1}})


def test_matmul_reserves_cube_field():
    with pytest.raises(SpecValidationError, match="reserved"):
        spec().parse_tiling({"matmul": {"a": 0, "b": 1}, "fields": [
            {"name": "cube", "c_type": "uint32_t", "expression": "literal(1)"}]})


def test_matmul_header_is_explicit_opt_in():
    validate_candidate_source(candidate())
    with pytest.raises(StaticRejectionError, match="requires lib/matmul_intf.h"):
        validate_candidate_source(candidate(header=False))
    text = candidate().replace("{'matmul': {'a': 0, 'b': 1, 'mode': 'cube'}}", "{}")
    with pytest.raises(StaticRejectionError, match="requires explicit matmul tiling"):
        validate_candidate_source(text)


def test_legacy_vector_candidate_does_not_require_matmul_metadata():
    source = candidate(header=False).replace(
        "{'matmul': {'a': 0, 'b': 1, 'mode': 'cube'}}", "{}")
    validate_candidate_source(source)
    assert extract_literal_tiling(source, spec()).matmul is None


def test_cube_only_macro_must_precede_matmul_header():
    source = candidate(cube_only=False, transform=lambda kernel: kernel.replace(
        '#include "lib/matmul_intf.h"', '#include "lib/matmul_intf.h"\n#define ASCENDC_CUBE_ONLY'))
    with pytest.raises(StaticRejectionError, match="before the Matmul header"):
        validate_candidate_source(source)


def test_matmul_direct_cube_and_mix_modes():
    with pytest.raises(StaticRejectionError, match="cube mode requires"):
        validate_candidate_source(candidate(cube_only=False))
    # MIX supports both the SDK AIV-client API and direct AIC with explicit synchronization.
    validate_candidate_source(candidate(mode="mix", cube_only=False))
    validate_candidate_source(candidate(mode="mix", cube_only=True))


def test_other_headers_still_rejected():
    with pytest.raises(StaticRejectionError, match="kernel_operator.h"):
        validate_candidate_source(candidate().replace("kernel_operator.h", "vector"))
    with pytest.raises(StaticRejectionError, match="expected"):
        validate_candidate_source(candidate().replace('#include "lib/matmul_intf.h"', '#include "unistd.h"'))


def test_commented_headers_are_ignored_and_extra_preprocessor_includes_rejected():
    validate_candidate_source(candidate(transform=lambda kernel: kernel.replace('#include "kernel_operator.h"',
        '// #include "vector"\n#include "kernel_operator.h"')))
    for directive in ('# include "vector"', '#include_next "vector"'):
        with pytest.raises(StaticRejectionError, match="expected"):
            validate_candidate_source(candidate(transform=lambda kernel: kernel.replace('#include "lib/matmul_intf.h"',
                                                          '#include "lib/matmul_intf.h"\n' + directive)))


def test_generator_emits_sdk_tiling_and_workspace(tmp_path: Path):
    source = candidate()
    s = validate_candidate_source(source)
    tiling = extract_literal_tiling(source, s)
    from kernelbench.backends.spec import extract_literal_assignment
    names = generated_names(s, "b" * 64)
    render_project(tmp_path, s, tiling, extract_literal_assignment(source, "ASCENDC_KERNEL_SOURCE"), names, Path("/opt/cann"))
    host_dir = tmp_path / "project/op_host"
    host = (host_dir / f"{names.op_file}.cpp").read_text()
    header = (host_dir / f"{names.op_file}_tiling.h").read_text()
    assert "TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cube)" in header
    assert "MultiCoreMatmulTiling" in host
    assert "EnableMultiCoreSplitK(false)" in host
    assert "SetBlockDim(tiling.cube.get_usedCoreNum())" in host
    assert "GetLibApiWorkSpaceSize()" in host
    assert "sizes[0] = system_bytes + user_bytes" in host
    assert "GetCapacity() < tiling.GetDataSize()" in host
    assert "lhs.GetDimNum() != 2" in host
    assert "dst.GetDim(0) != m || dst.GetDim(1) != n" in host
    # CANN's TILING target supplies tiling_api. A second link adds duplicate symbols.
    assert "target_link_libraries" not in (host_dir / "CMakeLists.txt").read_text()
    assert "v6-matmul" in TEMPLATE_VERSION


def test_generator_checks_bias_and_transpose_dimensions(tmp_path):
    s = spec()
    tiling = s.parse_tiling({"matmul": {"a": 0, "b": 1, "bias": 2,
                                      "transpose_a": True, "transpose_b": True}})
    names = generated_names(s, "c" * 64)
    from kernelbench.backends.spec import extract_literal_assignment
    kernel = extract_literal_assignment(candidate(), "ASCENDC_KERNEL_SOURCE")
    render_project(tmp_path, s, tiling, kernel, names, Path("/opt/cann"))
    host = (tmp_path / f"project/op_host/{names.op_file}.cpp").read_text()
    assert "m = lhs.GetDim(1)" in host
    assert "k = lhs.GetDim(0)" in host
    assert "n = rhs.GetDim(0)" in host
    assert "k != rhs.GetDim(1)" in host
    assert "bias->GetOriginShape().GetDim(0) != n" in host
    assert "user_bytes > INT64_MAX - system_bytes" in host
