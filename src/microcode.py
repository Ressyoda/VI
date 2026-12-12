from __future__ import annotations

from enum import IntEnum
from functools import cache
from typing import NamedTuple

from .isa import AluOp, Opcode


class Seq(IntEnum):
    NEXT = 0  # mPC + 1
    JUMP = 1  # addr
    BR = 2  # cond ^ inv ? addr : mPC + 1
    CALL = 3  # uRET <- mPC + 1; mPC <- addr
    RET = 4  # mPC <- uRET
    DOP = 5  # mPC <- MAP[IR.opcode]
    DMODE = 6  # mPC <- addr + OD.mode
    HALT = 7  # остановка тактового генератора


class Cond(IntEnum):
    CNT0 = 0  # CNT == 0
    CNT1 = 1  # CNT == 1
    CC = 2  # условие перехода IR[27..24] выполнено на флагах NZVC


class AluL(IntEnum):
    ZERO = 0
    REG = 1
    PC = 2
    T = 3
    AR = 4


class AluR(IntEnum):
    ZERO = 0
    DR = 1
    ODV = 2  # знаково расширенное поле value дескриптора OD
    FOUR = 3
    T = 4
    INDEX = 5  # R[OD.index], в INDEX-смещениях биты [23..20]
    SCALED = 6  # R[OD.index] * 4
    STEP = 7  # 4 для скалярной операции, 16 для VLD/VST


class RSel(IntEnum):
    OD = 0  # OD.reg
    SP = 1
    FP = 2


class PcSel(IntEnum):
    NONE = 0
    INC = 1  # PC + 4
    ALU = 2


class DrSel(IntEnum):
    NONE = 0
    ALU = 1
    BUS = 2


class CntSel(IntEnum):
    NONE = 0
    LOAD = 1  # CNT <- IR.n
    DEC = 2  # CNT <- CNT - 1


class VWr(IntEnum):
    NONE = 0
    LANE = 1  # V[vd][vlane] <- BUS
    VALU = 2  # V[vd] <- V[va] op V[vb]
    SPLAT = 3  # V[vd][*] <- DR


class MAddr(IntEnum):
    PC = 0
    AR = 1


class MDin(IntEnum):
    DR = 0
    VLANE = 1


FIELDS: list[tuple[str, int]] = [
    ("vwr", 2),
    ("vlane", 2),
    ("cnt", 2),
    ("od", 1),
    ("ir", 1),
    ("t", 1),
    ("dr", 2),
    ("ar", 1),
    ("pc", 2),
    ("rwr", 1),
    ("wsel", 2),
    ("rsel", 2),
    ("flags", 1),
    ("alu_ir", 1),
    ("alu_op", 4),
    ("alu_r", 3),
    ("alu_l", 3),
    ("iowr", 1),
    ("iord", 1),
    ("mdin", 1),
    ("mwr", 1),
    ("mrd", 1),
    ("maddr", 1),
    ("addr", 7),
    ("inv", 1),
    ("cond", 2),
    ("seq", 3),
]

MI_WIDTH = sum(width for _, width in FIELDS)

FIELD_POS: dict[str, tuple[int, int]] = {}
_offset = MI_WIDTH
for _name, _width in FIELDS:
    _offset -= _width
    FIELD_POS[_name] = (_offset, _width)


class MicroInstr(NamedTuple):
    vwr: int
    vlane: int
    cnt: int
    od: int
    ir: int
    t: int
    dr: int
    ar: int
    pc: int
    rwr: int
    wsel: int
    rsel: int
    flags: int
    alu_ir: int
    alu_op: int
    alu_r: int
    alu_l: int
    iowr: int
    iord: int
    mdin: int
    mwr: int
    mrd: int
    maddr: int
    addr: int
    inv: int
    cond: int
    seq: int


@cache
def decode(word: int) -> MicroInstr:
    return MicroInstr(*((word >> FIELD_POS[name][0]) & ((1 << width) - 1) for name, width in FIELDS))


def encode(signals: dict[str, int]) -> int:
    word = 0
    for name, value in signals.items():
        shift, width = FIELD_POS[name]
        assert 0 <= value < (1 << width), f"field {name} overflow: {value}"
        word |= value << shift
    return word


Signals = dict[str, int | str]

FOD: Signals = {
    "maddr": MAddr.PC,
    "mrd": 1,
    "od": 1,
    "pc": PcSel.INC,
    "cnt": CntSel.DEC,
}
SP_DEC: Signals = {
    "alu_l": AluL.REG,
    "rsel": RSel.SP,
    "alu_r": AluR.FOUR,
    "alu_op": AluOp.SUB,
    "ar": 1,
    "rwr": 1,
    "wsel": RSel.SP,
}
MEM_WR: Signals = {"maddr": MAddr.AR, "mwr": 1}
MEM_RD: Signals = {"maddr": MAddr.AR, "mrd": 1, "dr": DrSel.BUS}


def _alu(left: AluL, right: AluR, op: AluOp = AluOp.ADD) -> Signals:
    return {"alu_l": left, "alu_r": right, "alu_op": op}


def _go(seq: Seq, target: str | None = None, cond: Cond | None = None, inv: int = 0) -> Signals:
    res: Signals = {"seq": seq}
    if target is not None:
        res["addr"] = target
    if cond is not None:
        res["cond"] = cond
        res["inv"] = inv
    return res


def _mi(*groups: Signals, **signals: int) -> Signals:
    res: Signals = {}
    for group in groups:
        res.update(group)
    res.update(signals)
    return res


DMODE_TABLES = ("OPV", "EA", "ST")
MICROPROGRAM: list[tuple[str | None, str, Signals]] = [
    ("FETCH", "IR <- MEM[PC]; PC <- PC + 4", _mi(maddr=MAddr.PC, mrd=1, ir=1, pc=PcSel.INC)),
    (None, "CNT <- IR.n; mPC <- MAP[IR.opcode]", _mi(_go(Seq.DOP), cnt=CntSel.LOAD)),
    ("OPV", "mPC <- OPV_REG + OD.mode", _go(Seq.DMODE, "OPV_REG")),
    ("OPV_REG", "DR <- R[OD.reg]; ret", _mi(_alu(AluL.REG, AluR.ZERO), _go(Seq.RET), rsel=RSel.OD, dr=DrSel.ALU)),
    ("OPV_IMM", "DR <- OD.val; ret", _mi(_alu(AluL.ZERO, AluR.ODV), _go(Seq.RET), dr=DrSel.ALU)),
    ("OPV_ABS", "AR <- OD.val", _mi(_alu(AluL.ZERO, AluR.ODV), _go(Seq.JUMP, "OPV_MEM"), ar=1)),
    ("OPV_DISP", "AR <- R[OD.reg] + OD.val", _mi(_alu(AluL.REG, AluR.ODV), _go(Seq.JUMP, "OPV_MEM"), ar=1)),
    ("OPV_POSTINC", "extended POSTINC source", _go(Seq.JUMP, "OPV_POSTINC_IMPL")),
    ("OPV_PREDEC", "extended PREDEC source", _go(Seq.JUMP, "OPV_PREDEC_IMPL")),
    ("OPV_INDEX", "extended INDEX source", _go(Seq.JUMP, "OPV_INDEX_IMPL")),
    ("OPV_SCALED_INDEX", "extended SCALED_INDEX source", _go(Seq.JUMP, "OPV_SCALED_IMPL")),
    ("OPV_MEM", "DR <- MEM[AR]; ret", _mi(MEM_RD, _go(Seq.RET))),
    ("EA", "mPC <- EA_REG + OD.mode", _go(Seq.DMODE, "EA_REG")),
    ("EA_REG", "illegal", _go(Seq.JUMP, "ILLEGAL")),
    ("EA_IMM", "illegal", _go(Seq.JUMP, "ILLEGAL")),
    ("EA_ABS", "AR <- OD.val; ret", _mi(_alu(AluL.ZERO, AluR.ODV), _go(Seq.RET), ar=1)),
    ("EA_DISP", "AR <- R[OD.reg] + OD.val; ret", _mi(_alu(AluL.REG, AluR.ODV), _go(Seq.RET), ar=1)),
    ("EA_POSTINC", "extended POSTINC effective address", _go(Seq.JUMP, "EA_POSTINC_IMPL")),
    ("EA_PREDEC", "extended PREDEC effective address", _go(Seq.JUMP, "EA_PREDEC_IMPL")),
    ("EA_INDEX", "extended INDEX effective address", _go(Seq.JUMP, "EA_INDEX_IMPL")),
    ("EA_SCALED_INDEX", "extended SCALED_INDEX effective address", _go(Seq.JUMP, "EA_SCALED_IMPL")),
    ("ALU", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "T <- DR; if CNT == 1 goto ST", _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.BR, "ST", Cond.CNT1), t=1)),
    ("ALU_LOOP", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (
        None,
        "T <- T op(IR) DR; NZVC; if CNT != 1 goto ALU_LOOP",
        _mi(_alu(AluL.T, AluR.DR), _go(Seq.BR, "ALU_LOOP", Cond.CNT1, inv=1), alu_ir=1, flags=1, t=1),
    ),
    ("ST", "OD <- MEM[PC]; PC += 4; CNT--; DR <- T", _mi(FOD, _alu(AluL.T, AluR.ZERO), dr=DrSel.ALU)),
    (None, "mPC <- ST_REG + OD.mode", _go(Seq.DMODE, "ST_REG")),
    ("ST_REG", "R[OD.reg] <- DR", _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.JUMP, "FETCH"), rwr=1, wsel=RSel.OD)),
    ("ST_IMM", "illegal", _go(Seq.JUMP, "ILLEGAL")),
    ("ST_ABS", "AR <- OD.val", _mi(_alu(AluL.ZERO, AluR.ODV), _go(Seq.JUMP, "ST_MEM"), ar=1)),
    ("ST_DISP", "AR <- R[OD.reg] + OD.val", _mi(_alu(AluL.REG, AluR.ODV), _go(Seq.JUMP, "ST_MEM"), ar=1)),
    ("ST_POSTINC", "extended POSTINC destination", _go(Seq.JUMP, "ST_POSTINC_IMPL")),
    ("ST_PREDEC", "extended PREDEC destination", _go(Seq.JUMP, "ST_PREDEC_IMPL")),
    ("ST_INDEX", "extended INDEX destination", _go(Seq.JUMP, "ST_INDEX_IMPL")),
    ("ST_SCALED_INDEX", "extended SCALED_INDEX destination", _go(Seq.JUMP, "ST_SCALED_IMPL")),
    ("ST_MEM", "MEM[AR] <- DR", _mi(MEM_WR, _go(Seq.JUMP, "FETCH"))),
    ("CMP", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (
        None,
        "T <- DR; OD <- MEM[PC]; PC += 4; CNT--; call OPV",
        _mi(FOD, _alu(AluL.ZERO, AluR.DR), _go(Seq.CALL, "OPV"), t=1),
    ),
    (None, "NZVC <- T - DR", _mi(_alu(AluL.T, AluR.DR, AluOp.SUB), _go(Seq.JUMP, "FETCH"), flags=1)),
    ("JCC", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "if !cc goto FETCH", _go(Seq.BR, "FETCH", Cond.CC, inv=1)),
    (None, "PC <- DR", _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.JUMP, "FETCH"), pc=PcSel.ALU)),
    ("PUSH", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "SP <- SP - 4; AR <- SP - 4", SP_DEC),
    (None, "MEM[AR] <- DR", _mi(MEM_WR, _go(Seq.JUMP, "FETCH"))),
    ("POP", "AR <- SP", _mi(_alu(AluL.REG, AluR.ZERO), rsel=RSel.SP, ar=1)),
    (
        None,
        "DR <- MEM[AR]; SP <- SP + 4",
        _mi(MEM_RD, _alu(AluL.REG, AluR.FOUR), rsel=RSel.SP, rwr=1, wsel=RSel.SP),
    ),
    (None, "T <- DR", _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.JUMP, "ST"), t=1)),
    ("CALL", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (
        None,
        "T <- DR; if CNT == 0 goto CALL_RET",
        _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.BR, "CALL_RET", Cond.CNT0), t=1),
    ),
    ("CALL_ARG", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "SP <- SP - 4; AR <- SP - 4", SP_DEC),
    (None, "MEM[AR] <- DR; if CNT != 0 goto CALL_ARG", _mi(MEM_WR, _go(Seq.BR, "CALL_ARG", Cond.CNT0, inv=1))),
    ("CALL_RET", "DR <- PC", _mi(_alu(AluL.PC, AluR.ZERO), dr=DrSel.ALU)),
    (None, "SP <- SP - 4; AR <- SP - 4", SP_DEC),
    (None, "MEM[AR] <- DR; PC <- T", _mi(MEM_WR, _alu(AluL.T, AluR.ZERO), _go(Seq.JUMP, "FETCH"), pc=PcSel.ALU)),
    ("ENTER", "SP <- SP - 4; AR <- SP - 4", SP_DEC),
    (None, "DR <- FP", _mi(_alu(AluL.REG, AluR.ZERO), rsel=RSel.FP, dr=DrSel.ALU)),
    (
        None,
        "MEM[AR] <- DR; FP <- SP",
        _mi(MEM_WR, _alu(AluL.REG, AluR.ZERO), rsel=RSel.SP, rwr=1, wsel=RSel.FP),
    ),
    (None, "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (
        None,
        "SP <- SP - DR",
        _mi(_alu(AluL.REG, AluR.DR, AluOp.SUB), _go(Seq.JUMP, "FETCH"), rsel=RSel.SP, rwr=1, wsel=RSel.SP),
    ),
    ("RET", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "T <- DR", _mi(_alu(AluL.ZERO, AluR.DR), t=1)),
    (None, "AR <- FP; SP <- FP", _mi(_alu(AluL.REG, AluR.ZERO), rsel=RSel.FP, ar=1, rwr=1, wsel=RSel.SP)),
    (
        None,
        "DR <- MEM[AR]; AR <- SP + 4; SP <- SP + 4",
        _mi(MEM_RD, _alu(AluL.REG, AluR.FOUR), rsel=RSel.SP, ar=1, rwr=1, wsel=RSel.SP),
    ),
    (None, "FP <- DR", _mi(_alu(AluL.ZERO, AluR.DR), rwr=1, wsel=RSel.FP)),
    (
        None,
        "DR <- MEM[AR]; SP <- SP + 4",
        _mi(MEM_RD, _alu(AluL.REG, AluR.FOUR), rsel=RSel.SP, rwr=1, wsel=RSel.SP),
    ),
    (None, "PC <- DR", _mi(_alu(AluL.ZERO, AluR.DR), pc=PcSel.ALU)),
    (
        None,
        "SP <- SP + T",
        _mi(_alu(AluL.REG, AluR.T), _go(Seq.JUMP, "FETCH"), rsel=RSel.SP, rwr=1, wsel=RSel.SP),
    ),
    ("IN", "DR <- IO[IR.port]", _mi(iord=1, dr=DrSel.BUS)),
    (None, "T <- DR", _mi(_alu(AluL.ZERO, AluR.DR), _go(Seq.JUMP, "ST"), t=1)),
    ("OUT", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "IO[IR.port] <- DR", _mi(_go(Seq.JUMP, "FETCH"), iowr=1)),
    ("VLD", "OD <- MEM[PC]; PC += 4; CNT--; call EA", _mi(FOD, _go(Seq.CALL, "EA"))),
    *[
        (
            None,
            f"V[vd][{lane}] <- MEM[AR]; AR <- AR + 4",
            _mi(_alu(AluL.AR, AluR.FOUR), maddr=MAddr.AR, mrd=1, vwr=VWr.LANE, vlane=lane, ar=1),
        )
        for lane in range(3)
    ],
    (None, "V[vd][3] <- MEM[AR]", _mi(_go(Seq.JUMP, "FETCH"), maddr=MAddr.AR, mrd=1, vwr=VWr.LANE, vlane=3)),
    ("VST", "OD <- MEM[PC]; PC += 4; CNT--; call EA", _mi(FOD, _go(Seq.CALL, "EA"))),
    *[
        (
            None,
            f"MEM[AR] <- V[va][{lane}]; AR <- AR + 4",
            _mi(MEM_WR, _alu(AluL.AR, AluR.FOUR), mdin=MDin.VLANE, vlane=lane, ar=1),
        )
        for lane in range(3)
    ],
    (None, "MEM[AR] <- V[va][3]", _mi(MEM_WR, _go(Seq.JUMP, "FETCH"), mdin=MDin.VLANE, vlane=3)),
    ("VSPLAT", "OD <- MEM[PC]; PC += 4; CNT--; call OPV", _mi(FOD, _go(Seq.CALL, "OPV"))),
    (None, "V[vd][*] <- DR", _mi(_go(Seq.JUMP, "FETCH"), vwr=VWr.SPLAT)),
    ("VOP", "V[vd] <- V[va] op(IR) V[vb]", _mi(_go(Seq.JUMP, "FETCH"), vwr=VWr.VALU)),
    ("HALT", "halt", _go(Seq.HALT)),
    ("ILLEGAL", "halt (illegal instruction)", _go(Seq.HALT)),
    ("OPV_POSTINC_IMPL", "AR <- R[base]", _mi(_alu(AluL.REG, AluR.ZERO), ar=1)),
    (
        None,
        "DR <- MEM[AR]; R[base] <- R[base] + STEP; ret",
        _mi(
            MEM_RD,
            _alu(AluL.REG, AluR.STEP),
            _go(Seq.RET),
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "OPV_PREDEC_IMPL",
        "AR <- R[base] - STEP; R[base] <- AR",
        _mi(
            _alu(AluL.REG, AluR.STEP, AluOp.SUB),
            _go(Seq.JUMP, "OPV_MEM"),
            ar=1,
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "OPV_INDEX_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + R[index]; goto OPV_MEM",
        _mi(
            _alu(AluL.AR, AluR.INDEX),
            _go(Seq.JUMP, "OPV_MEM"),
            ar=1,
        ),
    ),
    (
        "OPV_SCALED_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + 4*R[index]; goto OPV_MEM",
        _mi(
            _alu(AluL.AR, AluR.SCALED),
            _go(Seq.JUMP, "OPV_MEM"),
            ar=1,
        ),
    ),
    ("EA_POSTINC_IMPL", "AR <- R[base]", _mi(_alu(AluL.REG, AluR.ZERO), ar=1)),
    (
        None,
        "R[base] <- R[base] + STEP; ret",
        _mi(
            _alu(AluL.REG, AluR.STEP),
            _go(Seq.RET),
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "EA_PREDEC_IMPL",
        "AR <- R[base] - STEP; R[base] <- AR; ret",
        _mi(
            _alu(AluL.REG, AluR.STEP, AluOp.SUB),
            _go(Seq.RET),
            ar=1,
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "EA_INDEX_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + R[index]; ret",
        _mi(
            _alu(AluL.AR, AluR.INDEX),
            _go(Seq.RET),
            ar=1,
        ),
    ),
    (
        "EA_SCALED_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + 4*R[index]; ret",
        _mi(
            _alu(AluL.AR, AluR.SCALED),
            _go(Seq.RET),
            ar=1,
        ),
    ),
    ("ST_POSTINC_IMPL", "AR <- R[base]", _mi(_alu(AluL.REG, AluR.ZERO), ar=1)),
    (
        None,
        "MEM[AR] <- DR; R[base] <- R[base] + STEP",
        _mi(
            MEM_WR,
            _alu(AluL.REG, AluR.STEP),
            _go(Seq.JUMP, "FETCH"),
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "ST_PREDEC_IMPL",
        "AR <- R[base] - STEP; R[base] <- AR",
        _mi(
            _alu(AluL.REG, AluR.STEP, AluOp.SUB),
            _go(Seq.JUMP, "ST_MEM"),
            ar=1,
            rwr=1,
            wsel=RSel.OD,
        ),
    ),
    (
        "ST_INDEX_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + R[index]; goto ST_MEM",
        _mi(
            _alu(AluL.AR, AluR.INDEX),
            _go(Seq.JUMP, "ST_MEM"),
            ar=1,
        ),
    ),
    (
        "ST_SCALED_IMPL",
        "AR <- R[base] + signed20(disp)",
        _mi(
            _alu(AluL.REG, AluR.ODV),
            ar=1,
        ),
    ),
    (
        None,
        "AR <- AR + 4*R[index]; goto ST_MEM",
        _mi(
            _alu(AluL.AR, AluR.SCALED),
            _go(Seq.JUMP, "ST_MEM"),
            ar=1,
        ),
    ),
]


def _opcode_entry(op: Opcode) -> str:
    if op is Opcode.HALT:
        return "HALT"
    if op is Opcode.MOV or 0x10 <= op <= 0x1E:
        return "ALU"
    if 0x30 <= op <= 0x36:
        return "JCC"
    if 0x70 <= op <= 0x7E:
        return "VOP"
    return op.name


def assemble() -> tuple[list[int], list[int], dict[str, int]]:
    labels = {label: addr for addr, (label, _, _) in enumerate(MICROPROGRAM) if label is not None}
    words = []
    for _, _, signals in MICROPROGRAM:
        resolved = {name: labels[value] if isinstance(value, str) else value for name, value in signals.items()}
        words.append(encode(resolved))
    opmap = [labels["ILLEGAL"]] * 256
    for op in Opcode:
        opmap[op] = labels[_opcode_entry(op)]
    return words, opmap, labels


MPROGRAM, OPCODE_MAP, LABELS = assemble()


def listing() -> str:
    lines = []
    for addr, (label, text, _) in enumerate(MICROPROGRAM):
        lines.append(f"{addr:3d}  {MPROGRAM[addr]:013X}  {label or '':9} {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(listing())
