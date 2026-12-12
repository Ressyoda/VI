from __future__ import annotations

from collections.abc import Callable

from . import isa
from . import microcode as mc
from .isa import (
    FP,
    MEMORY_SIZE,
    PORT_IN,
    PORT_OUT,
    SP,
    VECTOR_LANES,
    VECTOR_REGS,
    WORD_MASK,
    AluOp,
    Mode,
    sext20,
    sext24,
    to_signed,
)

Flags = tuple[int, int, int, int]


def _fits(value: int) -> bool:
    return -(1 << 31) <= value < (1 << 31)


def _div(sa: int, sb: int) -> int:
    if sb == 0:
        return -1
    q = abs(sa) // abs(sb)
    return q if (sa < 0) == (sb < 0) else -q


def _rem(sa: int, sb: int) -> int:
    return sa if sb == 0 else sa - _div(sa, sb) * sb


_ALU: dict[int, Callable[[int, int, int], tuple[int, bool, bool]]] = {
    AluOp.ADD: lambda a, b, c: (
        a + b,
        a + b > WORD_MASK,
        not _fits(to_signed(a) + to_signed(b)),
    ),
    AluOp.SUB: lambda a, b, c: (
        a - b,
        a < b,
        not _fits(to_signed(a) - to_signed(b)),
    ),
    AluOp.ADC: lambda a, b, c: (
        a + b + c,
        a + b + c > WORD_MASK,
        not _fits(to_signed(a) + to_signed(b) + c),
    ),
    AluOp.SBC: lambda a, b, c: (
        a - b - c,
        a < b + c,
        not _fits(to_signed(a) - to_signed(b) - c),
    ),
    AluOp.MUL: lambda a, b, c: (
        to_signed(a) * to_signed(b),
        False,
        not _fits(to_signed(a) * to_signed(b)),
    ),
    AluOp.DIV: lambda a, b, c: (
        _div(to_signed(a), to_signed(b)),
        False,
        b == 0 or not _fits(_div(to_signed(a), to_signed(b))),
    ),
    AluOp.REM: lambda a, b, c: (
        _rem(to_signed(a), to_signed(b)),
        False,
        b == 0,
    ),
    AluOp.AND: lambda a, b, c: (a & b, False, False),
    AluOp.OR: lambda a, b, c: (a | b, False, False),
    AluOp.XOR: lambda a, b, c: (a ^ b, False, False),
    AluOp.SHL: lambda a, b, c: (a << (b & 31), False, False),
    AluOp.SHR: lambda a, b, c: (to_signed(a) >> (b & 31), False, False),
    AluOp.SEQ: lambda a, b, c: (int(a == b), False, False),
    AluOp.SLT: lambda a, b, c: (int(to_signed(a) < to_signed(b)), False, False),
    AluOp.SGT: lambda a, b, c: (int(to_signed(a) > to_signed(b)), False, False),
}


def alu(func: int, a: int, b: int, carry: int) -> tuple[int, Flags]:
    raw, c, v = _ALU[func](a, b, carry)
    res = raw & WORD_MASK
    return res, (res >> 31, int(res == 0), int(v), int(c))


class DataPath:
    def __init__(self, image: bytes, input_tokens: list[str]) -> None:
        assert len(image) <= MEMORY_SIZE, "program does not fit into memory"
        self.memory = bytearray(MEMORY_SIZE)
        self.memory[: len(image)] = image
        self.regs = [0] * 10
        self.pc = 0
        self.ar = 0
        self.dr = 0
        self.t = 0
        self.od = 0
        self.flags: Flags = (0, 0, 0, 0)
        self.vregs = [[0] * VECTOR_LANES for _ in range(VECTOR_REGS)]
        self.input_buffer = input_tokens
        self.input_pos = 0
        self.output_buffer: list[str] = []

    def read_word(self, addr: int) -> int:
        assert 0 <= addr <= MEMORY_SIZE - 4, f"memory access out of bounds: 0x{addr:x}"
        return int.from_bytes(self.memory[addr : addr + 4], "big")

    def write_word(self, addr: int, value: int) -> None:
        assert 0 <= addr <= MEMORY_SIZE - 4, f"memory access out of bounds: 0x{addr:x}"
        self.memory[addr : addr + 4] = (value & WORD_MASK).to_bytes(4, "big")

    def io_read(self, port: int) -> int:
        if port == 2:
            return int(self.input_pos < len(self.input_buffer))
        assert port == PORT_IN, f"no input device on port {port}"
        if self.input_pos >= len(self.input_buffer):
            raise EOFError
        self.input_pos += 1
        return ord(self.input_buffer[self.input_pos - 1]) & 0xFF

    def io_write(self, port: int, value: int) -> None:
        assert port == PORT_OUT, f"no output device on port {port}"
        self.output_buffer.append(chr(value & 0xFF))

    def reg_index(self, sel: int) -> int:
        if sel == mc.RSel.SP:
            return SP
        if sel == mc.RSel.FP:
            return FP
        index = (self.od >> 24) & 0xF
        assert index < len(self.regs), f"bad register in operand: {index}"
        return index

    def od_mode(self) -> int:
        return (self.od >> 28) & 0xF

    def tick(
        self,
        mi: mc.MicroInstr,
        ir: int,
        *,
        in_0: bool,
        in_2: bool,
        out_1: bool,
    ) -> int:
        func = (ir >> 24) & 0xF
        vd = (ir >> 20) & 0xF
        va = (ir >> 16) & 0xF
        vb = (ir >> 12) & 0xF

        alu_out, flags = self._calculate_alu(mi, ir, func)

        mem_addr = self.ar if mi.maddr == mc.MAddr.AR else self.pc

        bus = 0

        if mi.mrd:
            bus = self.read_word(mem_addr)

        if in_0:
            bus = self.io_read(PORT_IN)
        elif in_2:
            bus = self.io_read(2)

        if mi.mwr:
            self.write_word(
                mem_addr,
                self.dr if mi.mdin == mc.MDin.DR else self.vregs[va][mi.vlane],
            )

        if out_1:
            self.io_write(PORT_OUT, self.dr)

        self._write_vector(mi, func=func, vd=vd, va=va, vb=vb, bus=bus)
        self._latch_registers(mi, alu_out, flags, bus)

        return bus

    def _write_vector(
        self,
        mi: mc.MicroInstr,
        *,
        func: int,
        vd: int,
        va: int,
        vb: int,
        bus: int,
    ) -> None:
        if mi.vwr == mc.VWr.LANE:
            self.vregs[vd][mi.vlane] = bus

        elif mi.vwr == mc.VWr.VALU:
            self.vregs[vd] = [
                alu(func, a, b, 0)[0]
                for a, b in zip(
                    self.vregs[va],
                    self.vregs[vb],
                    strict=True,
                )
            ]

        elif mi.vwr == mc.VWr.SPLAT:
            self.vregs[vd] = [self.dr] * VECTOR_LANES

    def _latch_registers(
        self,
        mi: mc.MicroInstr,
        alu_out: int,
        flags: Flags,
        bus: int,
    ) -> None:
        if mi.rwr:
            self.regs[self.reg_index(mi.wsel)] = alu_out

        if mi.pc == mc.PcSel.INC:
            self.pc = (self.pc + 4) & WORD_MASK

        elif mi.pc == mc.PcSel.ALU:
            self.pc = alu_out

        if mi.ar:
            self.ar = alu_out

        if mi.dr == mc.DrSel.ALU:
            self.dr = alu_out

        elif mi.dr == mc.DrSel.BUS:
            self.dr = bus

        if mi.t:
            self.t = alu_out

        if mi.od:
            self.od = bus

        if mi.flags:
            self.flags = flags

    def _calculate_alu(
        self,
        mi: mc.MicroInstr,
        ir: int,
        func: int,
    ) -> tuple[int, Flags]:
        reg_out = self.regs[self.reg_index(mi.rsel)] if mi.alu_l == mc.AluL.REG else 0

        left = (
            0,
            reg_out,
            self.pc,
            self.t,
            self.ar,
        )[mi.alu_l]

        mode = self.od_mode()

        displacement = (
            sext20(self.od)
            if mode
            in (
                Mode.INDEX,
                Mode.SCALED_INDEX,
            )
            else sext24(self.od)
        )

        index_reg = (self.od >> 20) & 0xF

        if mi.alu_r in (mc.AluR.INDEX, mc.AluR.SCALED):
            assert index_reg < len(self.regs), f"bad index register: {index_reg}"

        index_value = self.regs[index_reg] if index_reg < len(self.regs) else 0

        step = (
            4 * VECTOR_LANES
            if (ir >> 24)
            in (
                isa.Opcode.VLD,
                isa.Opcode.VST,
            )
            else 4
        )

        right = (
            0,
            self.dr,
            displacement & WORD_MASK,
            4,
            self.t,
            index_value,
            index_value * 4,
            step,
        )[mi.alu_r]

        return alu(
            func if mi.alu_ir else mi.alu_op,
            left,
            right,
            self.flags[3],
        )
