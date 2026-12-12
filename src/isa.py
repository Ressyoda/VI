from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum

WORD_MASK = 0xFFFFFFFF
MEMORY_SIZE = 0x10000
STACK_TOP = MEMORY_SIZE
VECTOR_LANES = 4
VECTOR_REGS = 8
IMM_MIN = -(1 << 23)
IMM_MAX = (1 << 23) - 1
INDEX_DISP_MIN = -(1 << 19)
INDEX_DISP_MAX = (1 << 19) - 1

PORT_IN = 0
PORT_OUT = 1


class Opcode(IntEnum):
    HALT = 0x00
    MOV = 0x01

    ADD = 0x10
    SUB = 0x11
    MUL = 0x12
    DIV = 0x13
    REM = 0x14
    AND = 0x15
    OR = 0x16
    XOR = 0x17
    SHL = 0x18
    SHR = 0x19
    ADC = 0x1A
    SBC = 0x1B
    SEQ = 0x1C
    SLT = 0x1D
    SGT = 0x1E

    CMP = 0x20

    JMP = 0x30
    JZ = 0x31
    JNZ = 0x32
    JLT = 0x33
    JGE = 0x34
    JGT = 0x35
    JLE = 0x36

    CALL = 0x40
    RET = 0x41
    ENTER = 0x42
    PUSH = 0x43
    POP = 0x44

    IN = 0x50
    OUT = 0x51

    VLD = 0x60
    VST = 0x61
    VSPLAT = 0x62

    VADD = 0x70
    VSUB = 0x71
    VMUL = 0x72
    VDIV = 0x73
    VREM = 0x74
    VAND = 0x75
    VOR = 0x76
    VXOR = 0x77
    VSEQ = 0x7C
    VSLT = 0x7D
    VSGT = 0x7E

    def __str__(self) -> str:
        return self.name.lower()


ALU_OPCODES = frozenset(op for op in Opcode if 0x10 <= op <= 0x1E)
JUMP_OPCODES = frozenset(op for op in Opcode if 0x30 <= op <= 0x36)
VALU_OPCODES = frozenset(op for op in Opcode if 0x70 <= op <= 0x7E)


class AluOp(IntEnum):
    ADD = 0x0
    SUB = 0x1
    MUL = 0x2
    DIV = 0x3
    REM = 0x4
    AND = 0x5
    OR = 0x6
    XOR = 0x7
    SHL = 0x8
    SHR = 0x9
    ADC = 0xA
    SBC = 0xB
    SEQ = 0xC
    SLT = 0xD
    SGT = 0xE


class Mode(IntEnum):
    REG = 0  # r3          -- значение регистра
    IMM = 1  # #5          -- непосредственное значение
    ABS = 2  # [0x0100]    -- прямая (абсолютная) адресация памяти
    DISP = 3  # [fp-8]     -- косвенная регистровая со смещением
    POSTINC = 4  # [r1]+    -- память по адресу r1, затем r1 += размер операции
    PREDEC = 5   # -[r1]    -- сначала r1 -= размер операции, затем память
    INDEX = 6    # [r1+r2+8] -- базовый регистр + индексный + смещение
    SCALED_INDEX = 7  # [r1+r2*4+8] -- базовый + 4*индексный + смещение


FP = 8
SP = 9
REG_NAMES = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "fp", "sp"]


def to_signed(value: int) -> int:
    value &= WORD_MASK
    return value - (1 << 32) if value & 0x80000000 else value


def sext20(value: int) -> int:
    value &= 0xFFFFF
    return value - (1 << 20) if value & 0x80000 else value


def sext24(value: int) -> int:
    value &= 0xFFFFFF
    return value - (1 << 24) if value & 0x800000 else value


@dataclass
class Operand:
    mode: Mode
    reg: int = 0
    value: int = 0
    label: str | None = None
    symbol: str | None = field(default=None, compare=False)
    index: int = 0

    def encode(self) -> int:
        assert self.label is None, f"operand is not linked: {self.label}"
        if self.mode in (Mode.INDEX, Mode.SCALED_INDEX):
            assert 0 <= self.reg < len(REG_NAMES), "bad base register"
            assert 0 <= self.index < len(REG_NAMES), "bad index register"
            assert INDEX_DISP_MIN <= self.value <= INDEX_DISP_MAX, "index displacement out of range"
            return (self.mode << 28) | (self.reg << 24) | (self.index << 20) | (self.value & 0xFFFFF)
        assert IMM_MIN <= self.value <= IMM_MAX, f"operand value out of range: {self.value}"
        if self.mode in (Mode.POSTINC, Mode.PREDEC):
            assert self.value == 0, "post/pre operand has no displacement"
            assert self.index == 0, "post/pre operand has no index"
            assert 0 <= self.reg < len(REG_NAMES), "bad pointer register"
        return (self.mode << 28) | (self.reg << 24) | (self.value & 0xFFFFFF)

    @staticmethod
    def decode(word: int) -> Operand:
        mode = Mode((word >> 28) & 0xF)
        if mode in (Mode.INDEX, Mode.SCALED_INDEX):
            return Operand(mode, (word >> 24) & 0xF, sext20(word), index=(word >> 20) & 0xF)
        return Operand(mode, (word >> 24) & 0xF, sext24(word))

    def __str__(self) -> str:
        text = self.text()
        return text if self.symbol is None else f"{text}<{self.symbol}>"

    def text(self) -> str:
        if self.label is not None:
            result = {Mode.IMM: "#" + self.label, Mode.ABS: "[" + self.label + "]"}.get(self.mode, self.label)
        elif self.mode is Mode.REG:
            result = REG_NAMES[self.reg]
        elif self.mode is Mode.IMM:
            result = f"#{self.value}"
        elif self.mode is Mode.ABS:
            result = f"[0x{self.value:04x}]"
        elif self.mode is Mode.POSTINC:
            result = f"[{REG_NAMES[self.reg]}]+"
        elif self.mode is Mode.PREDEC:
            result = f"-[{REG_NAMES[self.reg]}]"
        elif self.mode in (Mode.INDEX, Mode.SCALED_INDEX):
            factor = "*4" if self.mode is Mode.SCALED_INDEX else ""
            suffix = f"{self.value:+}" if self.value else ""
            result = f"[{REG_NAMES[self.reg]}+{REG_NAMES[self.index]}{factor}{suffix}]"
        elif self.value == 0:
            result = f"[{REG_NAMES[self.reg]}]"
        else:
            result = f"[{REG_NAMES[self.reg]}{self.value:+}]"
        return result


def reg(n: int) -> Operand:
    return Operand(Mode.REG, n)


def imm(value: int, label: str | None = None, symbol: str | None = None) -> Operand:
    return Operand(Mode.IMM, 0, value, label, symbol)


def mem_abs(value: int, label: str | None = None, symbol: str | None = None) -> Operand:
    return Operand(Mode.ABS, 0, value, label, symbol)


def mem_disp(base: int, offset: int = 0) -> Operand:
    return Operand(Mode.DISP, base, offset)


def mem_ind(base: int) -> Operand:
    return mem_disp(base)


def mem_postinc(base: int) -> Operand:
    return Operand(Mode.POSTINC, base)


def mem_predec(base: int) -> Operand:
    return Operand(Mode.PREDEC, base)


def mem_index(base: int, index: int, offset: int = 0) -> Operand:
    return Operand(Mode.INDEX, base, offset, index=index)


def mem_scaled_index(base: int, index: int, offset: int = 0) -> Operand:
    return Operand(Mode.SCALED_INDEX, base, offset, index=index)


@dataclass
class Instruction:
    opcode: Opcode
    operands: list[Operand] = field(default_factory=list)
    vd: int = 0
    va: int = 0
    vb: int = 0
    port: int = 0
    comment: str = ""

    def size(self) -> int:
        return 4 * (1 + len(self.operands))

    def header(self) -> int:
        assert len(self.operands) <= 0xFF, "too many operands"
        return (
            (self.opcode << 24)
            | (self.vd << 20)
            | (self.va << 16)
            | (self.vb << 12)
            | (self.port << 8)
            | len(self.operands)
        )

    def words(self) -> list[int]:
        return [self.header()] + [op.encode() for op in self.operands]

    def mnemonic(self) -> str:
        return mnemonic(self)


def decode_instruction(read_word: Callable[[int], int], addr: int) -> Instruction:
    header = read_word(addr)
    opcode = Opcode((header >> 24) & 0xFF)
    count = header & 0xFF
    operands = [Operand.decode(read_word(addr + 4 * (i + 1))) for i in range(count)]
    return Instruction(
        opcode,
        operands,
        vd=(header >> 20) & 0xF,
        va=(header >> 16) & 0xF,
        vb=(header >> 12) & 0xF,
        port=(header >> 8) & 0xF,
    )


_FORMATS = {
    Opcode.VLD: "vld {0} -> v{vd}",
    Opcode.VST: "vst v{va} -> {0}",
    Opcode.VSPLAT: "vsplat {0} -> v{vd}",
    Opcode.IN: "in {port} -> {0}",
    Opcode.OUT: "out {port}, {0}",
    Opcode.POP: "pop -> {0}",
}


def mnemonic(instr: Instruction) -> str:
    op = instr.opcode
    ops = [str(o) for o in instr.operands]
    target = instr.operands[0] if instr.operands else None
    if (op in JUMP_OPCODES or op is Opcode.CALL) and target is not None and target.mode is Mode.IMM:
        ops[0] = f"0x{target.value:04x}" + ("" if target.symbol is None else f"<{target.symbol}>")
    fields = {"vd": instr.vd, "va": instr.va, "vb": instr.vb, "port": instr.port}
    if op in VALU_OPCODES:
        return f"{op} v{instr.va}, v{instr.vb} -> v{instr.vd}"
    if op in _FORMATS:
        return _FORMATS[op].format(*ops, **fields)
    if op is Opcode.MOV or op in ALU_OPCODES:
        return f'{op} {", ".join(ops[:-1])} -> {ops[-1]}'
    return " ".join([str(op), ", ".join(ops)]) if ops else str(op)


def words_to_bytes(words: list[int]) -> bytes:
    return b"".join((w & WORD_MASK).to_bytes(4, "big") for w in words)


def bytes_to_words(data: bytes) -> list[int]:
    assert len(data) % 4 == 0, "binary size must be a multiple of the word size"
    return [int.from_bytes(data[i : i + 4], "big") for i in range(0, len(data), 4)]


def write_binary(filename: str, image: bytes) -> None:
    with open(filename, "wb") as f:
        f.write(image)


def read_binary(filename: str) -> bytes:
    with open(filename, "rb") as f:
        return f.read()