from __future__ import annotations

import base64
import contextlib
import io
import logging
import tempfile
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.scalarstring import LiteralScalarString

from src import machine, translator

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_FILES = sorted(GOLDEN_DIR.glob("*.yml"))


def read_yaml(path: Path) -> dict[str, Any]:
    data = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Invalid golden file: {path}"
    if isinstance(data.get("out_code"), str):
        data["out_code"] = base64.b64decode(data["out_code"], validate=True)
    return data


def format_yaml(obj: dict[str, Any]) -> str:
    engine = YAML()
    engine.allow_unicode = True
    engine.default_flow_style = False
    engine.indent(mapping=2, sequence=4, offset=2)
    engine.width = 120
    fields = {
        "in_source",
        "in_stdin",
        "expected_output",
        "out_code_hex",
        "out_stdout",
        "out_log",
        "out_output",
    }
    sections = {
        "expected_output",
        "out_code",
        "out_code_hex",
        "out_stdout",
        "out_log",
        "out_output",
        "out_ticks",
    }
    values = CommentedMap()
    previous: Any = None
    for key, value in obj.items():
        values[key] = (
            LiteralScalarString(value)
            if isinstance(value, str) and (key in fields or "\n" in value)
            else value
        )
        if len(values) > 1 and key in sections and not (
            isinstance(previous, str)
            and (previous.endswith("\n\n") or previous == "\n")
        ):
            values.yaml_set_comment_before_after_key(key, before="\n")
        previous = value
    output = io.StringIO()
    engine.dump(values, output)
    text = output.getvalue()
    assert YAML(typ="safe").load(text) == obj, "YAML formatting changed values"
    return text


def write_yaml(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(format_yaml(obj), encoding="utf-8")


def run_golden(case: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        source = root / "source.lisp"
        binary = root / "target.bin"
        source.write_text(case["in_source"], encoding="utf-8")
        log_buffer = io.StringIO()
        handler = logging.StreamHandler(log_buffer)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
        logger = logging.getLogger()
        prior_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                translator.main(str(source), str(binary))
                image = binary.read_bytes()
                result = machine.simulation(
                    image,
                    list(case["in_stdin"]),
                    limit=2_000_000,
                    log_mode=case.get("in_log_mode", "instr"),
                    log_limit=int(case.get("in_log_limit", 12)),
                    annotations=machine.load_annotations(str(binary) + ".hex"),
                )
                print("=" * 60)
                print(result.output)
                print(f"ticks: {result.ticks} instructions: {result.instructions}")
        finally:
            logger.removeHandler(handler)
            logger.setLevel(prior_level)
            handler.close()
        trace = log_buffer.getvalue()
        assert "Limit exceeded!" not in trace, "Simulation exceeded tick limit"
        assert "Illegal instruction" not in trace, "Illegal opcode"
        return {
            "out_code": image,
            "out_code_hex": (root / "target.bin.hex").read_text(encoding="utf-8"),
            "out_stdout": output.getvalue(),
            "out_log": trace,
            "out_output": result.output,
            "out_ticks": result.ticks,
            "out_instructions": result.instructions,
            "out_last_input_tick": result.last_input_tick,
            "out_first_output_tick": result.first_output_tick,
        }


@pytest.mark.parametrize("golden_path", GOLDEN_FILES, ids=lambda path: path.stem)
def test_translator_and_machine(golden_path: Path) -> None:
    case = read_yaml(golden_path)
    result = run_golden(case)
    assert result["out_output"] == case["expected_output"], (
        f"Wrong algorithm output: {golden_path.name}"
    )
    for key, actual in result.items():
        assert actual == case[key], f"{golden_path.name}: difference in {key}"


def test_goldens_exist() -> None:
    assert GOLDEN_FILES, "Golden files are missing"


def test_vector_benchmarks() -> None:
    pairs = [
        ("pairwise_add_sub_scalar", "pairwise_add_sub_vector"),
        ("four_lane_mac_scalar", "four_lane_mac_vector"),
    ]
    for scalar, vector in pairs:
        s = read_yaml(GOLDEN_DIR / f"{scalar}.yml")
        v = read_yaml(GOLDEN_DIR / f"{vector}.yml")
        assert s["in_stdin"] == v["in_stdin"]
        assert s["expected_output"] == v["expected_output"]
        assert s["out_output"] == v["out_output"]
        assert v["out_ticks"] < s["out_ticks"]
        assert 0 <= s["out_last_input_tick"] < s["out_first_output_tick"]
        assert 0 <= v["out_last_input_tick"] < v["out_first_output_tick"]
        s_kernel = s["out_first_output_tick"] - s["out_last_input_tick"]
        v_kernel = v["out_first_output_tick"] - v["out_last_input_tick"]
        assert v_kernel < s_kernel