"""Structure check of a C file as the target compiler sees it: keep only lines present on the target,
then check brace balance at top level and whether a function body opens after its signature."""
from . import platform as P, cond as C, regions as R, charsign as CS


def target_view(text: str, arch: str) -> list[tuple[int, str]]:
    pres = R.presence(text, lambda: C.Evaluator(P.model(arch)["macros"], lambda n: P.known_false(n, arch)))
    lines = text.split("\n")
    keep, in_directive = [], False
    for i, l in enumerate(lines):
        directive = in_directive or l.lstrip().startswith("#")
        in_directive = directive and l.rstrip().endswith("\\")   # a #define body continues with backslashes
        if pres[i] is not False and not directive:
            keep.append((i + 1, l))
    return keep


def check(text: str, arch: str) -> list[str]:
    view = target_view(text, arch)
    code = CS.strip("\n".join(l for _, l in view))
    problems, depth = [], 0
    for (n, _), line in zip(view, code.split("\n")):
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    problems.append(f"line {n}: '}}' closes more than it opened")
                    depth = 0
        if depth == 0 and __import__("re").match(r"\s*(?:switch|case|return|if|for|while)\b", line):
            problems.append(f"line {n}: statement at file scope: {line.strip()[:50]}")
    if depth != 0:
        problems.append(f"unbalanced braces at end of file ({depth:+d})")
    return problems
