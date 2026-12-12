from __future__ import annotations

from . import isa
from . import microcode as mc
from .datapath import DataPath, Flags
from .isa import FP, SP, to_signed

def branch_condition(cc: int, flags: Flags) -> bool:
    n, z, v, _ = flags
    return (
        True,
        z == 1,
        z == 0,
        n != v,
        n == v,
        z == 0 and n == v,
        z == 1 or n != v,
    )[cc]

class ControlUnit:
    def __init__(
        self,
        data_path: DataPath,
        mprogram: list[int],
        opcode_map: list[int],
    ) -> None:
        self.dp = data_path
        self.mprogram = mprogram
        self.opcode_map = opcode_map
        self.mpc = 0
        self.uret = 0
        self.ir = 0
        self.cnt = 0
        self.halted = False
        self.tick_count = 0
        self.instr_count = 0

    def condition(self, cond: int) -> bool:
        if cond == mc.Cond.CNT0:
            return self.cnt == 0
        if cond == mc.Cond.CNT1:
            return self.cnt == 1
        return branch_condition((self.ir >> 24) & 0xF, self.dp.flags)

    def next_mpc(self, mi: mc.MicroInstr) -> int:
        if mi.seq == mc.Seq.NEXT:
            return self.mpc + 1
        if mi.seq in (mc.Seq.JUMP, mc.Seq.CALL):
            return mi.addr
        if mi.seq == mc.Seq.BR:
            return mi.addr if self.condition(mi.cond) != bool(mi.inv) else self.mpc + 1
        if mi.seq == mc.Seq.RET:
            return self.uret
        if mi.seq == mc.Seq.DOP:
            return self.opcode_map[(self.ir >> 24) & 0xFF]
        if mi.seq == mc.Seq.DMODE:
            mode = self.dp.od_mode()
            return mi.addr + mode if mode <= isa.Mode.SCALED_INDEX else mc.LABELS["ILLEGAL"]
        return self.mpc

    def tick(self) -> None:
        mi = mc.decode(self.mprogram[self.mpc])
        if self.mpc == mc.LABELS["FETCH"]:
            self.instr_count += 1
        if mi.seq == mc.Seq.HALT:
            self.halted = True
        nxt = self.next_mpc(mi)

        port = (self.ir >> 8) & 0xF
        assert not mi.iord or port in (0, 2), f"no input device on port {port}"
        assert not mi.iowr or port == 1, f"no output device on port {port}"

        in_0 = bool(mi.iord) and port == 0
        in_2 = bool(mi.iord) and port == 2
        out_1 = bool(mi.iowr) and port == 1

        bus = self.dp.tick(
            mi,
            self.ir,
            in_0=in_0,
            in_2=in_2,
            out_1=out_1,
        )

        if mi.ir:
            self.ir = bus
        if mi.cnt == mc.CntSel.LOAD:
            self.cnt = self.ir & 0xFF
        elif mi.cnt == mc.CntSel.DEC:
            self.cnt -= 1
        if mi.seq == mc.Seq.CALL:
            self.uret = self.mpc + 1
        self.mpc = nxt
        self.tick_count += 1

    def current_instruction(self) -> str:
        try:
            return isa.decode_instruction(self.dp.read_word, self.dp.pc).mnemonic()
        except (AssertionError, ValueError, IndexError):
            return "???"

    def state(self) -> str:
        dp = self.dp
        regs = " ".join(f"{to_signed(r):d}" for r in dp.regs[:8])
        return (
            f"TICK: {self.tick_count:6d} "
            f"PC: {dp.pc:04X} "
            f"SP: {dp.regs[SP]:04X} "
            f"FP: {dp.regs[FP]:04X} "
            f"NZVC: {''.join(map(str, dp.flags))} "
            f"R: {regs}"
        )

    def micro_state(self) -> str:
        dp = self.dp
        text = mc.MICROPROGRAM[self.mpc][1]
        return (
            f"TICK: {self.tick_count:6d} "
            f"mPC: {self.mpc:3d} "
            f"PC: {dp.pc:04X} "
            f"AR: {dp.ar & 0xFFFF:04X} "
            f"DR: {dp.dr:08X} "
            f"T: {dp.t:08X} "
            f"OD: {dp.od:08X} "
            f"CNT: {self.cnt} | {text}"
        )