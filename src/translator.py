from __future__ import annotations

import functools
import os
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from . import isa
from .isa import (
    FP,
    IMM_MAX,
    IMM_MIN,
    SP,
    STACK_TOP,
    Instruction,
    Mode,
    Opcode,
    Operand,
    imm,
    mem_abs,
    mem_disp,
    mem_index,
    mem_postinc,
    mem_predec,
    mem_scaled_index,
    reg,
)

STDLIB_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "stdlib.lisp",
)


class LispError(Exception):
    pass


@dataclass
class Sym:
    name: str
    line: int = 0
    col: int = 0


@dataclass
class Num:
    value: int
    line: int = 0
    col: int = 0


@dataclass
class Str:
    value: str
    line: int = 0
    col: int = 0


@dataclass
class Lst:
    items: list[Node]
    line: int = 0
    col: int = 0


Node = Sym | Num | Str | Lst

TOKEN_RE = re.compile(
    r"""(?P<ws>\s+)|(?P<comment>;[^\n]*)|(?P<lpar>\()|(?P<rpar>\))
      |(?P<str>"(?:[^"\\]|\\.)*")|(?P<char>\#\\.[a-z]*)|(?P<atom>[^\s()";]+)""",
    re.VERBOSE,
)
NUMBER_RE = re.compile(r"-?(0x[0-9a-fA-F]+|\d+)")
CHAR_NAMES = {"space": " ", "newline": "\n", "tab": "\t"}
ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


def tokenize(text: str) -> Iterator[tuple[str, str, int, int]]:
    pos, line, line_start = 0, 1, 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if m is None:
            raise LispError(f"{line}:{pos - line_start + 1}: unexpected character {text[pos]!r}")
        kind = m.lastgroup
        assert kind is not None
        if kind not in ("ws", "comment"):
            yield kind, m.group(), line, pos - line_start + 1
        for i, ch in enumerate(m.group()):
            if ch == "\n":
                line, line_start = line + 1, pos + i + 1
        pos = m.end()


def parse_atom(kind: str, text: str, line: int, col: int) -> Node:
    if kind == "str":
        body, chars, i = text[1:-1], [], 0
        while i < len(body):
            if body[i] == "\\":
                i += 1
                chars.append(ESCAPES.get(body[i], body[i]))
            else:
                chars.append(body[i])
            i += 1
        return Str("".join(chars), line, col)
    if kind == "char":
        name = text[2:]
        ch = name if len(name) == 1 else CHAR_NAMES.get(name)
        if ch is None:
            raise LispError(f"{line}:{col}: unknown character name {text}")
        return Num(ord(ch), line, col)
    if NUMBER_RE.fullmatch(text):
        return Num(int(text, 16 if "0x" in text.lower() else 10), line, col)
    return Sym(text, line, col)


def parse(text: str) -> list[Node]:
    stack: list[Lst] = [Lst([])]
    for kind, token, line, col in tokenize(text):
        if kind == "lpar":
            stack.append(Lst([], line, col))
        elif kind == "rpar":
            if len(stack) == 1:
                raise LispError(f"{line}:{col}: unbalanced ')'")
            done = stack.pop()
            stack[-1].items.append(done)
        else:
            stack[-1].items.append(parse_atom(kind, token, line, col))
    if len(stack) != 1:
        raise LispError(f"{stack[-1].line}:{stack[-1].col}: unbalanced '('")
    return stack[0].items


def show(node: Node) -> str:
    if isinstance(node, Lst):
        return "(" + " ".join(show(x) for x in node.items) + ")"
    if isinstance(node, Str):
        return '"' + node.value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"') + '"'
    if isinstance(node, Num):
        return str(node.value)
    return node.name


def head_name(node: Node) -> str | None:
    if isinstance(node, Lst) and node.items and isinstance(node.items[0], Sym):
        return node.items[0].name
    return None


NARY = {"+": Opcode.ADD, "-": Opcode.SUB, "*": Opcode.MUL, "/": Opcode.DIV}
NARY.update({"logand": Opcode.AND, "logior": Opcode.OR, "logxor": Opcode.XOR})
BINARY = {"rem": Opcode.REM, "shl": Opcode.SHL, "shr": Opcode.SHR}

COMPARE = {
    "=": (Opcode.SEQ, False),
    "/=": (Opcode.SEQ, True),
    "<": (Opcode.SLT, False),
    ">": (Opcode.SGT, False),
    "<=": (Opcode.SGT, True),
    ">=": (Opcode.SLT, True),
}

JUMP_IF = {
    "=": Opcode.JZ,
    "/=": Opcode.JNZ,
    "<": Opcode.JLT,
    ">": Opcode.JGT,
    "<=": Opcode.JLE,
    ">=": Opcode.JGE,
}

INVERSE = {
    Opcode.JZ: Opcode.JNZ,
    Opcode.JLT: Opcode.JGE,
    Opcode.JGT: Opcode.JLE,
}
INVERSE.update({v: k for k, v in INVERSE.items()})

VECTOR_OPS = {
    "v+": Opcode.VADD,
    "v-": Opcode.VSUB,
    "v*": Opcode.VMUL,
    "v/": Opcode.VDIV,
}
VECTOR_OPS.update({"v=": Opcode.VSEQ, "v<": Opcode.VSLT, "v>": Opcode.VSGT})

RESERVED = {
    "defun",
    "vload",
    "vsplat",
    "t",
    "nil",
    "stack-pointer",
    *VECTOR_OPS,
}

POINTER_UPDATES = frozenset({"peek-postinc", "peek-predec", "poke-postinc", "poke-predec"})

MEMORY_MUTATORS = POINTER_UPDATES | {
    "setq",
    "aset",
    "poke",
    "poke-index",
    "poke-scaled",
    "vstore",
    "add64",
    "sub64",
    "recur",
}

TEMP_REGS = [1, 2, 3, 4, 5, 6, 7]
RESULT = reg(0)


def key(op: Operand) -> tuple[int, int, int, str | None]:
    return (op.mode, op.reg, op.value, op.label)


@dataclass
class Function:
    name: str
    label: str
    params: list[str]
    body: list[Node]
    origin: str = ""


@dataclass
class Loop:
    label: str
    slots: list[Operand]


@dataclass
class DataItem:
    label: str
    words: list[int | str]
    comment: str
    text: str | None = None


class Frame:
    def __init__(self, params: list[str]) -> None:
        n = len(params)
        self.scopes: list[dict[str, Operand]] = [
            {p: mem_disp(FP, 8 + 4 * (n - 1 - i)) for i, p in enumerate(params)}
        ]
        self.slot_count = 0
        self.used_slots: set[int] = set()
        self.free_regs = list(TEMP_REGS)
        self.busy_regs: list[int] = []
        self.temps: set[tuple[int, int, int, str | None]] = set()
        self.loops: list[Loop] = []

    def alloc_slot(self) -> Operand:
        index = next(i for i in range(self.slot_count + 1) if i not in self.used_slots)
        self.used_slots.add(index)
        self.slot_count = max(self.slot_count, index + 1)
        return mem_disp(FP, -4 * (index + 1))

    def free_slot(self, op: Operand) -> None:
        self.used_slots.discard(-op.value // 4 - 1)

    def alloc_temp(self, register_only: bool = False) -> Operand:
        if self.free_regs:
            r = self.free_regs.pop(0)
            self.busy_regs.append(r)
            op = reg(r)
        elif register_only:
            raise LispError("expression is too complex: out of registers")
        else:
            op = self.alloc_slot()
        self.temps.add(key(op))
        return op

    def is_temp(self, op: Operand | None) -> bool:
        return op is not None and key(op) in self.temps

    def release(self, *ops: Operand) -> None:
        for op in ops:
            if not self.is_temp(op):
                continue
            self.temps.remove(key(op))
            if op.mode is Mode.REG:
                self.busy_regs.remove(op.reg)
                self.free_regs.append(op.reg)
                self.free_regs.sort()
            else:
                self.free_slot(op)

    def lookup(self, name: str) -> Operand | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None


Handler = Callable[[list[Node], Operand | None], None]


class Compiler:
    def __init__(self, program: list[Node], stdlib: list[Node]) -> None:
        self.code: list[Instruction | str] = []
        self.data: list[DataItem] = []
        self.strings: dict[str, str] = {}
        self.consts: dict[int, str] = {}
        self.globals: dict[str, str] = {}
        self.functions: dict[str, Function] = {}
        self.label_count = 0
        self.src = ""
        self.origin = ""
        self.frame = Frame([])
        self.toplevel = [form for form in program if head_name(form) != "defun"]
        user = [form for form in program if head_name(form) == "defun"]
        library = {
            self.defun_name(f): f
            for f in stdlib
            if head_name(f) == "defun"
        }

        for form in user:
            self.declare(form)

        for name in self.used_library(program, library):
            if name not in self.functions:
                self.declare(library[name], origin="stdlib.lisp:")

        self.global_names = {
            name
            for f in program + [library[n] for n in self.functions if n in library]
            for name in setq_targets(f)
        }

        self.handlers: dict[str, Handler] = {
            "progn": self.gen_progn,
            "if": self.gen_if,
            "cond": self.gen_cond,
            "and": lambda a, d: self.gen_logic(a, d, is_and=True),
            "or": lambda a, d: self.gen_logic(a, d, is_and=False),
            "not": self.gen_not,
            "setq": self.gen_setq,
            "let": lambda a, d: self.gen_let(a, d, sequential=False),
            "let*": lambda a, d: self.gen_let(a, d, sequential=True),
            "while": self.gen_while,
            "loop": self.gen_loop,
            "recur": self.gen_recur,
            "stack-pointer": self.gen_stack_pointer,
            "read-char": lambda a, d: self.gen_in(isa.PORT_IN, a, d),
            "write-char": lambda a, d: self.gen_out(isa.PORT_OUT, a, d),
            "in": lambda a, d: self.gen_in(self.port_number(a), a[1:], d),
            "out": lambda a, d: self.gen_out(self.port_number(a), a[1:], d),
            "aref": self.gen_aref,
            "aset": self.gen_aset,
            "length": self.gen_peek,
            "peek": self.gen_peek,
            "poke": self.gen_poke,
            "peek-index": lambda a, d: self.gen_index_access(a, d, scaled=False, store=False),
            "poke-index": lambda a, d: self.gen_index_access(a, d, scaled=False, store=True),
            "peek-scaled": lambda a, d: self.gen_index_access(a, d, scaled=True, store=False),
            "poke-scaled": lambda a, d: self.gen_index_access(a, d, scaled=True, store=True),
            "peek-postinc": lambda a, d: self.gen_update_pointer(a, d, before=False, store=False),
            "poke-postinc": lambda a, d: self.gen_update_pointer(a, d, before=False, store=True),
            "peek-predec": lambda a, d: self.gen_update_pointer(a, d, before=True, store=False),
            "poke-predec": lambda a, d: self.gen_update_pointer(a, d, before=True, store=True),
            "vstore": self.gen_vstore,
            "add64": lambda a, d: self.gen_wide(Opcode.ADD, Opcode.ADC, a, d),
            "sub64": lambda a, d: self.gen_wide(Opcode.SUB, Opcode.SBC, a, d),
        }

        for name, op in NARY.items():
            self.handlers[name] = functools.partial(self.gen_nary, name, op)

        for name, op in BINARY.items():
            self.handlers[name] = functools.partial(self.gen_binary, op)

        for name in COMPARE:
            self.handlers[name] = functools.partial(self.gen_compare, name)

        for name in self.functions:
            if name in self.handlers or name in RESERVED:
                raise LispError(f"cannot redefine built-in {name}")

    @staticmethod
    def defun_name(form: Node) -> str:
        assert isinstance(form, Lst)
        if len(form.items) < 3 or not isinstance(form.items[1], Sym) or not isinstance(form.items[2], Lst):
            raise LispError(f"{form.line}:{form.col}: bad defun")
        return form.items[1].name

    def declare(self, form: Node, origin: str = "") -> None:
        assert isinstance(form, Lst)
        name = self.defun_name(form)
        params = form.items[2]
        assert isinstance(params, Lst)
        if not all(isinstance(p, Sym) for p in params.items):
            raise LispError(f"{form.line}:{form.col}: bad parameter list")
        param_names = [p.name for p in params.items if isinstance(p, Sym)]
        if len(param_names) != len(set(param_names)):
            raise LispError(f"{form.line}:{form.col}: duplicate function parameters")
        for param in param_names:
            self.check_binding_name(param)
        self.functions[name] = Function(name, name, param_names, form.items[3:], origin)

    def used_library(self, program: list[Node], library: dict[str, Node]) -> list[str]:
        used: list[str] = []
        work = list(program)
        while work:
            node = work.pop()
            if isinstance(node, Lst):
                work.extend(node.items)
            elif isinstance(node, Sym) and node.name in library and node.name not in used:
                used.append(node.name)
                work.append(library[node.name])
        return sorted(used)

    def new_label(self, prefix: str = "L") -> str:
        self.label_count += 1
        return f".{prefix}{self.label_count}"

    def place(self, label: str) -> None:
        self.code.append(label)

    def emit(self, opcode: Opcode, *operands: Operand, **fields: int) -> Instruction:
        instr = Instruction(opcode, list(operands), comment=self.src, **fields)
        self.code.append(instr)
        return instr

    def move(self, src: Operand, dst: Operand | None) -> None:
        if dst is not None and key(src) != key(dst):
            self.emit(Opcode.MOV, src, dst)

    def string(self, text: str) -> str:
        if text not in self.strings:
            label = f"str{len(self.strings)}"
            self.strings[text] = label
            self.data.append(
                DataItem(
                    label,
                    [len(text), *(ord(c) & 0xFF for c in text)],
                    "pstr",
                    text,
                )
            )
        return self.strings[text]

    def literal(self, value: int) -> Operand:
        value = isa.to_signed(value)
        if IMM_MIN <= value <= IMM_MAX:
            return imm(value)
        if value not in self.consts:
            label = f"const{len(self.consts)}"
            self.consts[value] = label
            self.data.append(DataItem(label, [value], f"const {value}"))
        return mem_abs(0, self.consts[value])

    def variable(self, sym: Sym) -> Operand:
        local = self.frame.lookup(sym.name)
        if local is not None:
            return local

        if sym.name not in self.global_names:
            raise LispError(f"{sym.line}:{sym.col}: unbound variable {sym.name}")

        if sym.name not in self.globals:
            label = "var_" + sym.name
            self.globals[sym.name] = label
            init: int | str = "__heap_start" if sym.name == "*heap*" else 0
            self.data.append(DataItem(label, [init], "var " + sym.name))

        return mem_abs(0, self.globals[sym.name], sym.name)

    def atom(self, node: Node) -> Operand:
        if isinstance(node, Num):
            return self.literal(node.value)
        if isinstance(node, Str):
            label = self.string(node.value)
            return imm(0, label, label)
        assert isinstance(node, Sym)
        if node.name in ("t", "nil"):
            return imm(1 if node.name == "t" else 0)
        return self.variable(node)

    def value(self, node: Node) -> Operand:
        if not isinstance(node, Lst):
            return self.atom(node)
        tmp = self.frame.alloc_temp()
        self.gen(node, tmp)
        return tmp

    def may_modify(self, node: Node, var: Sym) -> bool:
        if not isinstance(node, Lst):
            return False

        name = head_name(node)

        if name == "setq" and any(
            isinstance(x, Sym) and x.name == var.name
            for x in node.items[1::2]
        ):
            return True

        if name in POINTER_UPDATES and len(node.items) > 1:
            target = node.items[1]
            if isinstance(target, Sym) and target.name == var.name:
                return True

        if name in self.functions and self.frame.lookup(var.name) is None:
            return True

        return any(self.may_modify(x, var) for x in node.items)

    def eval_args(self, args: list[Node]) -> list[Operand]:
        ops = []

        for i, arg in enumerate(args):
            op = self.value(arg)

            if (
                isinstance(arg, Sym)
                and op.mode is not Mode.IMM
                and any(self.may_modify(b, arg) for b in args[i + 1 :])
            ):
                tmp = self.frame.alloc_temp()
                self.move(op, tmp)
                op = tmp

            ops.append(op)

        return ops

    def pointer(self, op: Operand) -> Operand:
        if op.mode is Mode.REG and self.frame.is_temp(op):
            return op

        r = self.frame.alloc_temp(register_only=True)
        self.move(op, r)
        return r

    def element(self, base: Operand, index: Operand) -> tuple[Operand, Operand]:
        if index.mode is Mode.IMM and index.label is None:
            p = self.pointer(base)
            return mem_disp(p.reg, 4 + 4 * index.value), p

        p = self.frame.alloc_temp(register_only=True)
        self.emit(Opcode.SHL, index, imm(2), p)
        self.emit(Opcode.ADD, p, base, p)

        return mem_disp(p.reg, 4), p

    def check_args(self, args: list[Node], count: int, name: str) -> None:
        if len(args) != count:
            raise LispError(f"{self.src}: {name} expects {count} argument(s), got {len(args)}")

    def port_number(self, args: list[Node]) -> int:
        if not args or not isinstance(args[0], Num) or not 0 <= args[0].value <= 0xF:
            raise LispError(f"{self.src}: port number must be a literal 0..15")
        return args[0].value

    def gen(self, node: Node, dst: Operand | None) -> None:
        if not isinstance(node, Lst):
            if dst is not None:
                self.move(self.atom(node), dst)
            return

        name = head_name(node)

        if name is None:
            raise LispError(f"{node.line}:{node.col}: bad form {show(node)}")

        saved, self.src = self.src, f"{self.origin}{node.line}:{node.col} {show(node)}"

        if len(self.src) > 60:
            self.src = self.src[:57] + "..."

        args = node.items[1:]

        if name in self.handlers:
            self.handlers[name](args, dst)
        elif name in self.functions:
            self.gen_call(self.functions[name], args, dst)
        elif name in RESERVED:
            raise LispError(f"{node.line}:{node.col}: {name} is not allowed here")
        else:
            raise LispError(f"{node.line}:{node.col}: unknown function {name}")

        self.src = saved

    def gen_progn(self, body: list[Node], dst: Operand | None) -> None:
        if not body:
            self.move(imm(0), dst)
            return

        for form in body[:-1]:
            self.gen(form, None)

        self.gen(body[-1], dst)

    def gen_branch(self, test: Node, label: str, when: bool) -> None:
        name = head_name(test)
        args = test.items[1:] if isinstance(test, Lst) else []

        if name in JUMP_IF and len(args) == 2:
            a, b = self.eval_args(args)
            self.frame.release(a, b)
            self.emit(Opcode.CMP, a, b)
            jump = JUMP_IF[name]
            self.emit(jump if when else INVERSE[jump], imm(0, label))

        elif name == "not" and len(args) == 1:
            self.gen_branch(args[0], label, not when)

        elif name in ("and", "or"):
            if (name == "and") != when:
                for arg in args:
                    self.gen_branch(arg, label, when)
            elif args:
                skip = self.new_label()
                for arg in args[:-1]:
                    self.gen_branch(arg, skip, not when)
                self.gen_branch(args[-1], label, when)
                self.place(skip)
            else:
                self.emit(Opcode.JMP, imm(0, label))

        elif isinstance(test, Num) or (
            isinstance(test, Sym) and test.name in ("t", "nil")
        ):
            truth = test.value != 0 if isinstance(test, Num) else test.name == "t"
            if truth == when:
                self.emit(Opcode.JMP, imm(0, label))

        else:
            v = self.value(test)
            self.frame.release(v)
            self.emit(Opcode.CMP, v, imm(0))
            self.emit(Opcode.JNZ if when else Opcode.JZ, imm(0, label))

    def gen_if(self, args: list[Node], dst: Operand | None) -> None:
        if len(args) not in (2, 3):
            raise LispError(f"{self.src}: if expects 2 or 3 arguments")

        else_label, end_label = self.new_label(), self.new_label()

        self.gen_branch(args[0], else_label, when=False)
        self.gen(args[1], dst)

        if len(args) == 3 or dst is not None:
            self.emit(Opcode.JMP, imm(0, end_label))
            self.place(else_label)
            self.gen(args[2] if len(args) == 3 else Sym("nil"), dst)
        else:
            self.place(else_label)

        self.place(end_label)

    def gen_cond(self, clauses: list[Node], dst: Operand | None) -> None:
        end_label = self.new_label()

        for clause in clauses:
            if not isinstance(clause, Lst) or len(clause.items) < 2:
                raise LispError(f"{self.src}: bad cond clause")

            test = clause.items[0]

            if isinstance(test, Sym) and test.name == "t":
                self.gen_progn(clause.items[1:], dst)
                break

            next_label = self.new_label()

            self.gen_branch(test, next_label, when=False)
            self.gen_progn(clause.items[1:], dst)
            self.emit(Opcode.JMP, imm(0, end_label))
            self.place(next_label)
        else:
            self.move(imm(0), dst)

        self.place(end_label)

    def gen_logic(self, args: list[Node], dst: Operand | None, is_and: bool) -> None:
        if not args:
            self.move(imm(1 if is_and else 0), dst)
            return

        end_label = self.new_label()

        if dst is None:
            for arg in args[:-1]:
                self.gen_branch(arg, end_label, when=not is_and)

            self.gen(args[-1], None)
            self.place(end_label)
            return

        tmp = dst if self.frame.is_temp(dst) else self.frame.alloc_temp()

        for arg in args[:-1]:
            self.gen(arg, tmp)
            self.emit(Opcode.CMP, tmp, imm(0))
            self.emit(Opcode.JZ if is_and else Opcode.JNZ, imm(0, end_label))

        self.gen(args[-1], tmp)
        self.place(end_label)

        if tmp is not dst:
            self.move(tmp, dst)
            self.frame.release(tmp)

    def gen_not(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 1, "not")
        v = self.value(args[0])
        self.frame.release(v)

        if dst is not None:
            self.emit(Opcode.SEQ, v, imm(0), dst)

    def gen_nary(self, name: str, op: Opcode, args: list[Node], dst: Operand | None) -> None:
        if not args or (op is Opcode.DIV and len(args) < 2):
            raise LispError(f"{self.src}: not enough arguments for {name}")

        ops = self.eval_args(args)

        if op is Opcode.SUB and len(ops) == 1:
            ops.insert(0, imm(0))

        self.frame.release(*ops)

        if dst is None:
            return

        if len(ops) == 1:
            self.move(ops[0], dst)
        else:
            self.emit(op, *ops, dst)

    def gen_binary(self, op: Opcode, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 2, str(op))
        a, b = self.eval_args(args)
        self.frame.release(a, b)

        if dst is not None:
            self.emit(op, a, b, dst)

    def gen_compare(self, name: str, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 2, name)
        a, b = self.eval_args(args)
        self.frame.release(a, b)

        if dst is None:
            return

        op, negate = COMPARE[name]
        self.emit(op, a, b, dst)

        if negate:
            self.emit(Opcode.XOR, dst, imm(1), dst)

    def gen_setq(self, args: list[Node], dst: Operand | None) -> None:
        if not args or len(args) % 2 != 0:
            raise LispError(f"{self.src}: setq expects pairs")

        loc = RESULT

        for sym, expr in zip(args[::2], args[1::2], strict=True):
            if not isinstance(sym, Sym) or sym.name in ("t", "nil"):
                raise LispError(f"{self.src}: bad setq target")

            loc = self.variable(sym)
            self.gen(expr, loc)

        self.move(loc, dst)

    @staticmethod
    def check_binding_name(name: str) -> None:
        if name in ("t", "nil"):
            raise LispError(f"cannot bind constant {name}")

    def bindings(self, node: Node) -> list[tuple[str, Node]]:
        if not isinstance(node, Lst):
            raise LispError(f"{self.src}: bad bindings")

        res: list[tuple[str, Node]] = []

        for b in node.items:
            if isinstance(b, Sym):
                res.append((b.name, Sym("nil")))
            elif isinstance(b, Lst) and len(b.items) == 2 and isinstance(b.items[0], Sym):
                res.append((b.items[0].name, b.items[1]))
            else:
                raise LispError(f"{self.src}: bad binding {show(b)}")

        names = [name for name, _ in res]

        if len(names) != len(set(names)):
            raise LispError(f"{self.src}: duplicate bindings")

        for name in names:
            self.check_binding_name(name)

        return res

    def bind(self, node: Node, sequential: bool) -> list[Operand]:
        scope: dict[str, Operand] = {}

        if sequential:
            self.frame.scopes.append(scope)

        slots = []

        for name, init in self.bindings(node):
            slot = self.frame.alloc_slot()
            self.gen(init, slot)
            scope[name] = slot
            slots.append(slot)

        if not sequential:
            self.frame.scopes.append(scope)

        return slots

    def unbind(self, slots: list[Operand]) -> None:
        self.frame.scopes.pop()

        for slot in slots:
            self.frame.free_slot(slot)

    def gen_let(self, args: list[Node], dst: Operand | None, sequential: bool) -> None:
        if not args:
            raise LispError(f"{self.src}: let expects bindings")

        slots = self.bind(args[0], sequential)

        self.gen_progn(args[1:], dst)
        self.unbind(slots)

    def gen_while(self, args: list[Node], dst: Operand | None) -> None:
        if not args:
            raise LispError(f"{self.src}: while expects a condition")

        start, end = self.new_label(), self.new_label()

        self.place(start)
        self.gen_branch(args[0], end, when=False)

        for form in args[1:]:
            self.gen(form, None)

        self.emit(Opcode.JMP, imm(0, start))
        self.place(end)
        self.move(imm(0), dst)

    def gen_loop(self, args: list[Node], dst: Operand | None) -> None:
        if not args:
            raise LispError(f"{self.src}: loop expects bindings")

        slots = self.bind(args[0], sequential=False)
        start = self.new_label()

        self.place(start)
        self.frame.loops.append(Loop(start, slots))
        self.gen_progn(args[1:], dst)
        self.frame.loops.pop()
        self.unbind(slots)

    def gen_recur(self, args: list[Node], dst: Operand | None) -> None:
        if not self.frame.loops:
            raise LispError(f"{self.src}: recur outside of loop")

        loop = self.frame.loops[-1]

        self.check_args(args, len(loop.slots), "recur")

        ops = self.eval_args(args)
        slot_keys = {key(s) for s in loop.slots}

        for i, (op, slot) in enumerate(zip(ops, loop.slots, strict=True)):
            if key(op) in slot_keys and key(op) != key(slot):
                tmp = self.frame.alloc_temp()
                self.move(op, tmp)
                ops[i] = tmp

        for op, slot in zip(ops, loop.slots, strict=True):
            self.move(op, slot)

        self.frame.release(*ops)
        self.emit(Opcode.JMP, imm(0, loop.label))

    def gen_call(self, func: Function, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, len(func.params), func.name)

        ops = self.eval_args(args)
        self.frame.release(*ops)

        saved = [
            r for r in self.frame.busy_regs
            if dst is None or key(dst) != key(reg(r))
        ]

        for r in saved:
            self.emit(Opcode.PUSH, reg(r))

        self.emit(Opcode.CALL, imm(0, func.label, func.name), *ops)

        for r in reversed(saved):
            self.emit(Opcode.POP, reg(r))

        self.move(RESULT, dst)

    def gen_stack_pointer(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 0, "stack-pointer")
        self.move(reg(SP), dst)

    def gen_in(self, port: int, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 0, "input")
        self.emit(Opcode.IN, dst if dst is not None else RESULT, port=port)

    def gen_out(self, port: int, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 1, "output")

        v = self.value(args[0])

        self.emit(Opcode.OUT, v, port=port)
        self.move(v, dst)
        self.frame.release(v)

    def gen_aref(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 2, "aref")

        base, index = self.eval_args(args)

        if dst is not None:
            elem, p = self.element(base, index)
            self.move(elem, dst)
            self.frame.release(p)

        self.frame.release(base, index)

    def gen_aset(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 3, "aset")

        base, index, val = self.eval_args(args)
        elem, p = self.element(base, index)

        self.move(val, elem)
        self.move(val, dst)

        self.frame.release(p, base, index, val)

    def gen_peek(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 1, "peek")

        addr = self.value(args[0])

        if dst is not None:
            p = self.pointer(addr)
            self.move(mem_disp(p.reg), dst)
            self.frame.release(p)

        self.frame.release(addr)

    def gen_poke(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 2, "poke")

        addr, val = self.eval_args(args)
        p = self.pointer(addr)

        self.move(val, mem_disp(p.reg))
        self.move(val, dst)

        self.frame.release(p, addr, val)

    def gen_index_access(
        self,
        args: list[Node],
        dst: Operand | None,
        *,
        scaled: bool,
        store: bool,
    ) -> None:
        self.check_args(args, 4 if store else 3, "poke/peek-index/scaled")

        offset = args[2]

        if not isinstance(offset, Num):
            raise LispError(f"{self.src}: indexed displacement must be an integer literal")

        if not isa.INDEX_DISP_MIN <= offset.value <= isa.INDEX_DISP_MAX:
            raise LispError(f"{self.src}: indexed displacement out of 20-bit signed range")

        values = self.eval_args([args[0], args[1], *([args[3]] if store else [])])

        base = self.pointer(values[0])
        index = self.pointer(values[1])

        access = (mem_scaled_index if scaled else mem_index)(
            base.reg, index.reg, offset.value
        )

        if store:
            val = values[2]
            self.move(val, access)
            self.move(val, dst)
        elif dst is not None:
            self.move(access, dst)

        self.frame.release(base, index, *values)

    def gen_update_pointer(
        self,
        args: list[Node],
        dst: Operand | None,
        *,
        before: bool,
        store: bool,
    ) -> None:
        self.check_args(args, 2 if store else 1, "poke/peek-postinc/predec")

        if not isinstance(args[0], Sym):
            raise LispError(f"{self.src}: auto-update requires a variable name")

        location = self.variable(args[0])
        values = self.eval_args(args)
        pointer = self.pointer(values[0])

        access = mem_predec(pointer.reg) if before else mem_postinc(pointer.reg)

        result: Operand | None = None
        snapshot: Operand | None = None

        if store:
            result = values[1]

            if dst is not None and result.mode not in (Mode.IMM, Mode.REG):
                snapshot = self.frame.alloc_temp()
                result = snapshot
                self.move(values[1], result)

            self.move(result, access)
        else:
            if dst is not None and key(dst) == key(location):
                snapshot = self.frame.alloc_temp()

            result = snapshot or dst or RESULT
            self.move(access, result)

        self.move(pointer, location)

        if result is not None:
            self.move(result, dst)

        if snapshot is not None:
            self.frame.release(snapshot)

        self.frame.release(pointer, *values)

    def gen_wide(
        self,
        low: Opcode,
        high: Opcode,
        args: list[Node],
        dst: Operand | None,
    ) -> None:
        self.check_args(args, 3, "add64/sub64")

        ops = self.eval_args(args)
        d, a, b = (self.pointer(op) for op in ops)

        self.emit(low, mem_disp(a.reg, 4), mem_disp(b.reg, 4), mem_disp(d.reg, 4))
        self.emit(high, mem_disp(a.reg, 8), mem_disp(b.reg, 8), mem_disp(d.reg, 8))

        self.move(ops[0], dst)
        self.frame.release(d, a, b, *ops)

    def vector_scalars(self, node: Node, out: list[list[Node]]) -> None:
        name = head_name(node)
        args = node.items[1:] if isinstance(node, Lst) else []

        if name == "vload":
            self.check_args(args, 2, "vload")
            out.append(args)

        elif name == "vsplat":
            self.check_args(args, 1, "vsplat")
            out.append(args)

        elif name in VECTOR_OPS:
            self.check_args(args, 2, str(name))

            for arg in args:
                self.vector_scalars(arg, out)
        else:
            raise LispError(f"{self.src}: vector expression expected, got {show(node)}")

    def can_mutate_memory(self, node: Node) -> bool:
        if not isinstance(node, Lst):
            return False

        name = head_name(node)

        if name in MEMORY_MUTATORS or name in self.functions:
            return True

        return any(self.can_mutate_memory(arg) for arg in node.items[1:])

    def snapshot_vector_load(
        self,
        base: Operand,
        index: Operand,
    ) -> tuple[Operand, list[Operand]]:
        start = self.frame.slot_count

        self.frame.slot_count += isa.VECTOR_LANES
        self.frame.used_slots.update(range(start, start + isa.VECTOR_LANES))

        slots = [
            mem_disp(FP, -4 * (start + 1 + i))
            for i in range(isa.VECTOR_LANES)
        ]

        elem, ptr = self.element(base, index)

        for lane in range(isa.VECTOR_LANES):
            self.move(
                mem_disp(elem.reg, elem.value + 4 * lane),
                slots[-lane - 1],
            )

        self.frame.release(ptr)

        return slots[-1], slots

    def vector_emit(
        self,
        node: Node,
        scalars: Iterator[list[Operand]],
        free: list[int],
    ) -> int:
        name = head_name(node)

        assert isinstance(node, Lst)
        assert name is not None

        if not free:
            raise LispError(f"{self.src}: vector expression is too complex")

        if name in VECTOR_OPS:
            a = self.vector_emit(node.items[1], scalars, free)
            b = self.vector_emit(node.items[2], scalars, free)

            self.emit(VECTOR_OPS[name], vd=a, va=a, vb=b)
            free.insert(0, b)

            return a

        ops = next(scalars)
        vr = free.pop(0)

        if name == "vsplat":
            self.emit(Opcode.VSPLAT, ops[0], vd=vr)

        elif len(ops) == 3:
            self.emit(Opcode.VLD, ops[2], vd=vr)

        else:
            elem, p = self.element(ops[0], ops[1])
            self.emit(Opcode.VLD, elem, vd=vr)
            self.frame.release(p)

        return vr

    def gen_vstore(self, args: list[Node], dst: Operand | None) -> None:
        self.check_args(args, 3, "vstore")

        leaves: list[list[Node]] = []
        self.vector_scalars(args[2], leaves)

        flattened = [*args[:2], *(arg for leaf in leaves for arg in leaf)]

        values: list[Operand] = []
        scalars: list[list[Operand]] = []
        scratch_slots: list[Operand] = []

        pos = 0
        vector_leaves = []

        def collect_vector_leaves(expr: Node) -> None:
            kind = head_name(expr)

            if kind in ("vload", "vsplat"):
                vector_leaves.append(expr)

            elif isinstance(expr, Lst):
                for child in expr.items[1:]:
                    collect_vector_leaves(child)

        collect_vector_leaves(args[2])

        for leaf_index, leaf in enumerate([args[:2], *leaves]):
            scalar_values = []

            for expr in leaf:
                op = self.value(expr)

                if (
                    isinstance(expr, Sym)
                    and op.mode is not Mode.IMM
                    and any(
                        self.may_modify(later, expr)
                        for later in flattened[pos + 1 :]
                    )
                ):
                    temp = self.frame.alloc_temp()
                    self.move(op, temp)
                    op = temp

                scalar_values.append(op)
                values.append(op)
                pos += 1

            scalars.append(scalar_values)

            if (
                leaf_index > 0
                and head_name(vector_leaves[leaf_index - 1]) == "vload"
                and any(
                    self.can_mutate_memory(n)
                    for n in flattened[pos:]
                )
            ):
                snapshot, slots = self.snapshot_vector_load(
                    scalar_values[0],
                    scalar_values[1],
                )
                scalars[-1].append(snapshot)
                scratch_slots.extend(slots)

        base, index = scalars[0]

        vr = self.vector_emit(
            args[2],
            iter(scalars[1:]),
            list(range(isa.VECTOR_REGS)),
        )

        elem, p = self.element(base, index)

        self.emit(Opcode.VST, elem, va=vr)
        self.move(base, dst)

        self.frame.release(p, *values)

        for slot in scratch_slots:
            self.frame.free_slot(slot)

    def compile_function(self, func: Function) -> None:
        self.frame = Frame(func.params)
        self.origin = func.origin
        self.src = f"(defun {func.name} ...)"

        self.place(func.label)

        enter = self.emit(Opcode.ENTER, imm(0))

        self.gen_progn(func.body, RESULT)

        self.src = f"return from {func.name}"

        self.emit(Opcode.RET, imm(4 * len(func.params)))

        enter.operands[0] = imm(4 * self.frame.slot_count)

    def compile(self) -> None:
        self.src = "_start"

        self.emit(Opcode.MOV, imm(STACK_TOP), reg(SP))

        enter = self.emit(Opcode.ENTER, imm(0))

        for form in self.toplevel:
            self.gen(form, None)

        self.src = "end of program"
        self.emit(Opcode.HALT)

        enter.operands[0] = imm(4 * self.frame.slot_count)

        for func in self.functions.values():
            self.compile_function(func)


def setq_targets(node: Node, bound: frozenset[str] = frozenset()) -> Iterator[str]:  # noqa: C901, PLR0912 -- lexical scope walk
    if not isinstance(node, Lst) or not node.items:
        return

    name = head_name(node)

    if name == "defun" and len(node.items) >= 3 and isinstance(node.items[2], Lst):
        params = frozenset(
            p.name for p in node.items[2].items
            if isinstance(p, Sym)
        )

        for item in node.items[3:]:
            yield from setq_targets(item, params)

        return

    if name in ("let", "let*", "loop") and len(node.items) >= 2 and isinstance(node.items[1], Lst):
        bindings = node.items[1].items

        inner_bound = bound
        names: set[str] = set()

        for binding in bindings:
            if isinstance(binding, Sym):
                names.add(binding.name)

            elif isinstance(binding, Lst) and binding.items and isinstance(binding.items[0], Sym):
                if len(binding.items) >= 2:
                    yield from setq_targets(
                        binding.items[1],
                        inner_bound if name == "let*" else bound,
                    )

                names.add(binding.items[0].name)

            if name == "let*":
                inner_bound = bound | names

        inner_bound = bound | names

        for item in node.items[2:]:
            yield from setq_targets(item, inner_bound)

        return

    if name == "setq":
        for variable, value in zip(
            node.items[1::2],
            node.items[2::2],
            strict=False,
        ):
            if (
                isinstance(variable, Sym)
                and variable.name not in bound
                and variable.name not in ("t", "nil")
            ):
                yield variable.name

            yield from setq_targets(value, bound)

        return

    for item in node.items[1:]:
        yield from setq_targets(item, bound)


@dataclass
class Image:
    memory: bytes
    listing: list[str] = field(default_factory=list)
    instructions: int = 0
    code_size: int = 0


def layout(
    code: list[Instruction | str],
    data: list[DataItem],
) -> tuple[dict[str, int], int]:
    labels: dict[str, int] = {}
    addr = 0

    for item in code:
        if isinstance(item, str):
            labels[item] = addr
        else:
            addr += item.size()

    code_size = addr

    for d in data:
        labels[d.label] = addr
        addr += 4 * len(d.words)

    labels["__heap_start"] = addr

    return labels, code_size


def data_listing(addr: int, item: DataItem, values: list[int]) -> list[str]:
    lines = []

    for i in range(0, len(values), 4):
        part = values[i : i + 4]

        if i == 0:
            note = f"{item.label} {item.comment}"

            if item.text is not None:
                note += " " + show(Str(item.text))
        else:
            note = " ".join(repr(chr(v)) for v in part) if item.text is not None else ""

        lines.append(
            f"{addr + 4 * i:04X} - "
            f"{' '.join(f'{v:08X}' for v in part)} - {note}"
        )

    return lines


def link(
    code: list[Instruction | str],
    data: list[DataItem],
    functions: set[str],
) -> Image:
    labels, code_size = layout(code, data)

    entries = {
        addr: name
        for name, addr in labels.items()
        if name in functions
    }

    words: list[int] = []
    listing: list[str] = []

    instructions = [
        item for item in code
        if isinstance(item, Instruction)
    ]

    for instr in instructions:
        for op in instr.operands:
            if op.label is not None:
                op.value, op.label = op.value + labels[op.label], None

        at = 4 * len(words)
        chunk = instr.words()

        comment = (
            f"{entries[at]}: {instr.comment}"
            if at in entries
            else instr.comment
        )

        hexcode = " ".join(f"{w:08X}" for w in chunk)

        listing.append(
            f"{at:04X} - {hexcode} - "
            f"{instr.mnemonic()}{' ; ' + comment if comment else ''}"
        )

        words.extend(chunk)

    for d in data:
        values = [
            labels[w] if isinstance(w, str) else w & isa.WORD_MASK
            for w in d.words
        ]

        listing.extend(data_listing(4 * len(words), d, values))
        words.extend(values)

    return Image(
        isa.words_to_bytes(words),
        listing,
        len(instructions),
        code_size,
    )


def translate(source: str) -> Image:
    program = parse(source)

    with open(STDLIB_FILE, encoding="utf-8") as f:
        stdlib = parse(f.read())

    compiler = Compiler(program, stdlib)
    compiler.compile()

    return link(
        compiler.code,
        compiler.data,
        set(compiler.functions),
    )


def main(source_file: str, target_file: str) -> None:
    with open(source_file, encoding="utf-8") as f:
        source = f.read()

    image = translate(source)

    isa.write_binary(target_file, image.memory)

    with open(target_file + ".hex", "w", encoding="utf-8") as f:
        f.write("\n".join(image.listing) + "\n")

    loc = len([
        line for line in source.splitlines()
        if line.strip() and not line.strip().startswith(";")
    ])

    print(
        f"source LoC: {loc} code instr: {image.instructions} "
        f"code bytes: {image.code_size} image bytes: {len(image.memory)}"
    )


if __name__ == "__main__":
    assert len(sys.argv) == 3, "Usage: translator.py <input.lisp> <target.bin>"
    main(sys.argv[1], sys.argv[2])