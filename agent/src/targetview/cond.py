"""Three-valued evaluation of C preprocessor conditions under a platform model.

Each condition evaluates to True, False or None (unknown). A macro is known when the platform model
defines it, or when it is an architecture macro of another architecture (then it is undefined).
Everything else (HAVE_*, configure results, package options) is unknown. Arithmetic on unknowns is
unknown; && and || short-circuit on known operands, so `defined(__x86_64__) && HAVE_SSE` is False on
aarch64 even though HAVE_SSE is unknown.
"""
from __future__ import annotations

import re

TOKEN = re.compile(r"\s*(?:(defined)\b|(0[xX][0-9a-fA-F]+|\d+)[uUlL]*|([A-Za-z_]\w*)|(&&|\|\||==|!=|<=|>=|<<|>>|[-+*/%<>!~&|^()?:,]))")


class Unknown(Exception):
    pass


def tokens(text: str) -> list[tuple[str, str]]:
    out, i = [], 0
    text = re.sub(r"/\*.*?\*/|//.*$", " ", text)
    while i < len(text):
        if text[i:].strip() == "":
            break
        m = TOKEN.match(text, i)
        if not m:
            raise Unknown(f"cannot tokenize {text[i:i+20]!r}")
        i = m.end()
        if m.group(1):
            out.append(("defined", "defined"))
        elif m.group(2):
            out.append(("num", m.group(2)))
        elif m.group(3):
            out.append(("id", m.group(3)))
        else:
            out.append(("op", m.group(4)))
    return out


class Evaluator:
    def __init__(self, macros: dict[str, str], known_false, defines: dict[str, str] | None = None):
        self.macros = {**macros, **(defines or {})}
        self.known_false = known_false

    # value: int or None (unknown)
    def _macro(self, name: str, depth: int = 0):
        if name in self.macros:
            value = self.macros[name]
            if depth > 8:
                return None
            try:
                return self.expr(value, depth + 1)
            except Unknown:
                return None
        if self.known_false(name):
            return 0
        return None

    def defined(self, name: str):
        if name in self.macros:
            return 1
        if self.known_false(name):
            return 0
        return None

    def expr(self, text: str, depth: int = 0):
        self.toks, self.pos, self.depth = tokens(text), 0, depth
        if not self.toks:
            raise Unknown("empty")
        value = self._ternary()
        if self.pos != len(self.toks):
            raise Unknown("trailing tokens")
        return value

    def _peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else ("eof", "")

    def _take(self, value=None):
        tok = self._peek()
        if value is not None and tok[1] != value:
            raise Unknown(f"expected {value}")
        self.pos += 1
        return tok

    def _ternary(self):
        cond = self._binary(0)
        if self._peek()[1] == "?":
            self._take("?")
            a = self._ternary()
            self._take(":")
            b = self._ternary()
            if cond is None:
                return a if a == b and a is not None else None
            return a if cond else b
        return cond

    LEVELS = [("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", ">", "<=", ">="), ("<<", ">>"), ("+", "-"), ("*", "/", "%")]

    def _binary(self, level):
        if level == len(self.LEVELS):
            return self._unary()
        left = self._binary(level + 1)
        while self._peek()[0] == "op" and self._peek()[1] in self.LEVELS[level]:
            op = self._take()[1]
            right = self._binary(level + 1)
            left = self._apply(op, left, right)
        return left

    @staticmethod
    def _apply(op, a, b):
        if op == "&&":
            if a == 0 or b == 0:
                return 0
            return None if a is None or b is None else 1
        if op == "||":
            if (a is not None and a != 0) or (b is not None and b != 0):
                return 1
            return None if a is None or b is None else 0
        if a is None or b is None:
            return None
        try:
            return int({"|": a | b, "^": a ^ b, "&": a & b, "==": a == b, "!=": a != b, "<": a < b, ">": a > b,
                        "<=": a <= b, ">=": a >= b, "<<": a << b if 0 <= b < 64 else 0, ">>": a >> b if 0 <= b < 64 else 0,
                        "+": a + b, "-": a - b, "*": a * b, "/": a // b if b else 0, "%": a % b if b else 0}[op])
        except Exception:
            return None

    def _unary(self):
        kind, value = self._peek()
        if value in ("!", "-", "+", "~") and kind == "op":
            self._take()
            v = self._unary()
            if v is None:
                return None
            return {"!": int(not v), "-": -v, "+": v, "~": ~v}[value]
        if kind == "defined":
            self._take()
            paren = self._peek()[1] == "("
            if paren:
                self._take("(")
            name = self._take()
            if name[0] != "id":
                raise Unknown("defined needs a name")
            if paren:
                self._take(")")
            return self.defined(name[1])
        if value == "(":
            self._take("(")
            v = self._ternary()
            self._take(")")
            return v
        if kind == "num":
            self._take()
            return int(value, 0) if not value.startswith("0") or value.lower().startswith("0x") or value == "0" else int(value, 8)
        if kind == "id":
            self._take()
            if self._peek()[1] == "(":          # function-like macro call: unknown unless all args unknown-free
                depth = 0
                while self.pos < len(self.toks):
                    t = self._take()[1]
                    depth += t == "("
                    depth -= t == ")"
                    if depth == 0:
                        break
                return self.macros.get(value) and None
            if value in ("true",):
                return 1
            if value in ("false",):
                return 0
            return self._macro(value, self.depth)
        raise Unknown(f"unexpected {value!r}")


def truth(value):
    return None if value is None else bool(value)
