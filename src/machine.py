from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass

from . import isa
from . import microcode as mc
from .cu import ControlUnit, branch_condition
from .datapath import DataPath, Flags, alu

__all__ = [
    "ControlUnit",
    "DataPath",
    "Flags",
    "Result",
    "alu",
    "branch_condition",
    "load_annotations",
    "main",
    "simulation",
]

LOGGER = logging.getLogger(__name__)


def load_annotations(listing_file: str) -> dict[int, str]:
    notes: dict[int, str] = {}
    if not os.path.exists(listing_file):
        return notes
    with open(listing_file, encoding="utf-8") as f:
        for line in f:
            addr, _, rest = line.partition(" - ")
            _, sep, comment = rest.partition(" ; ")
            if sep:
                notes[int(addr, 16)] = comment.strip()
    return notes


@dataclass
class Result:
    output: str
    ticks: int
    instructions: int
    last_input_tick: int
    first_output_tick: int


def simulation(
    image: bytes,
    input_tokens: list[str],
    *,
    limit: int,
    log_mode: str = "instr",
    log_limit: int = 1000,
    annotations: dict[int, str] | None = None,
) -> Result:
    dp = DataPath(image, input_tokens)
    cu = ControlUnit(dp, mc.MPROGRAM, mc.OPCODE_MAP)
    annotations = annotations or {}
    logged, last_input, first_output = 0, -1, -1
    fetch = mc.LABELS["FETCH"]
    try:
        while not cu.halted:
            if cu.tick_count >= limit:
                LOGGER.warning("Limit exceeded!")
                break
            if logged < log_limit and log_mode != "none":
                if cu.mpc == fetch:
                    note = annotations.get(dp.pc)
                    LOGGER.debug(
                        "%s | %s%s",
                        cu.state(),
                        cu.current_instruction(),
                        " ; " + note if note else "",
                    )
                    logged += 1
                if log_mode == "micro":
                    LOGGER.debug("  %s", cu.micro_state())
                    logged += 1
            in_pos, out_len = dp.input_pos, len(dp.output_buffer)
            cu.tick()
            if dp.input_pos != in_pos:
                last_input = cu.tick_count
                LOGGER.debug(
                    "TICK: %6d input: %s",
                    cu.tick_count,
                    repr(dp.input_buffer[in_pos]),
                )
            if len(dp.output_buffer) != out_len:
                first_output = cu.tick_count if first_output < 0 else first_output
                LOGGER.debug(
                    "TICK: %6d output: %s",
                    cu.tick_count,
                    repr(dp.output_buffer[-1]),
                )
    except EOFError:
        LOGGER.warning("Input buffer is empty!")
    if cu.halted and cu.mpc == mc.LABELS["ILLEGAL"]:
        LOGGER.error("Illegal instruction at 0x%04X", dp.pc)
    output = "".join(dp.output_buffer)
    LOGGER.info("output_buffer: %s", repr(output))
    return Result(
        output,
        cu.tick_count,
        cu.instr_count,
        last_input,
        first_output,
    )


def main(
    code_file: str,
    input_file: str,
    log_mode: str = "instr",
    log_limit: int = 1000,
) -> None:
    image = isa.read_binary(code_file)
    with open(input_file, encoding="utf-8") as f:
        input_tokens = list(f.read())
    result = simulation(
        image,
        input_tokens,
        limit=2_000_000,
        log_mode=log_mode,
        log_limit=log_limit,
        annotations=load_annotations(code_file + ".hex"),
    )
    print(result.output)
    print(f"ticks: {result.ticks} instructions: {result.instructions}")


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.DEBUG)
    args = sys.argv[1:]
    assert len(args) in (2, 3, 4), "Usage: machine.py <code.bin> <input.txt> [instr|micro|none] [log_limit]"
    main(
        args[0],
        args[1],
        args[2] if len(args) > 2 else "instr",
        int(args[3]) if len(args) > 3 else 1000,
    )
