"""The Case's frozen target environment, read from the worktree instead of assumed.

The official runner copies the whole Case into ``/workspace/work/repo``: the package input, the
validator manifest, the build configuration and the frozen dependency snapshot.  Those files state
facts the Agent otherwise has to guess:

* ``manifest.json`` -- the target architecture, the expected artifact name patterns and the
  patch path policy the validator enforces;
* ``config/dependency-lock.json`` -- the exact version of every package installed in the target
  build (debhelper, gcc, libdpkg-perl, the libraries the package links against);
* ``config/*buildconfig`` -- the distribution macros and preinstalled package set;
* ``dependencies/`` -- the frozen packages themselves.

The hosted runner's ``task.json`` carries only ``schema_version``, ``case_id``, ``worktree`` and
``initial_build_log`` (151 bytes in one hosted smoke test); it has **no** ``platform`` block.
Local development runs added one, which is why every architecture-aware component worked locally.
``target_arch`` therefore falls back to the manifest, which is the validator's own statement of
what it builds for.

Everything here is a read of files the platform supplied; nothing is downloaded, built or run.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024

QUERY_ENVIRONMENT = {
    "description": (
        "Look up packages in the frozen target build environment (config/dependency-lock.json). The official "
        "build installs exactly these versions on the target architecture and nothing else, offline. Use it "
        "before assuming a library, header package, tool or Python module is present, and to read the exact "
        "compiler, debhelper or dpkg version. 'packages' gives exact binary package names (answers versions "
        "and which are absent); 'pattern' searches names by substring or * glob (e.g. 'libssl*', 'python3-*')."),
    "parameters": {"type": "object", "properties": {
        "packages": {"type": "array", "items": {"type": "string"}, "maxItems": 40},
        "pattern": {"type": "string"}},
        "additionalProperties": False}}

# Validator architecture names (manifest ``build.architecture``) to the names this Agent uses.
ARCH_NAMES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64",
              "riscv64": "riscv64", "noarch": "noarch", "all": "noarch"}
# Released Case ids: launchpad-<series>-<source deb arch>-<target deb arch>-<package>-<hash>.
CASE_ID = re.compile(r"^launchpad-[a-z]+-(amd64|arm64|riscv64)-(amd64|arm64|riscv64)-")
# OBS prjconf conditionals, and directive words that are never macro names.
CONDITIONAL = re.compile(r"^%(if|ifarch|ifnarch|ifos|ifnos|else|elif|elifarch|elifos|endif)\b\s*(.*)$")
DIRECTIVES = frozenset({"define", "global", "undefine", "include", "if", "ifarch", "ifnarch", "ifos", "ifnos",
                        "else", "elif", "elifarch", "elifos", "endif"})


def _arch_condition(kind: str, words: list[str], target: str) -> bool | None:
    """``%ifarch``/``%ifnarch`` for the target; None when a macro word (``%ix86``) leaves it open."""
    literal = [word for word in words if not word.startswith("%")]
    if not target:
        return None
    hit = target in literal
    open_word = len(literal) != len(words)
    if kind == "ifarch":
        return True if hit else (None if open_word else False)
    return False if hit else (None if open_word else True)


def _read_json(path: Path) -> dict | None:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_text(path: Path) -> str | None:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TEXT_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


RPM_FILE = re.compile(r"^(?P<name>.+)-(?P<version>[^-]+)-(?P<release>[^-]+)\.(?P<arch>[A-Za-z0-9_]+)\.rpm$")
DEB_FILE = re.compile(r"^(?P<name>[a-z0-9][a-z0-9+.-]*)_(?P<version>[^_]+)_(?P<arch>[a-z0-9-]+)\.deb$")


def _package_from_file_name(name: str) -> dict | None:
    """{package, version, arch} from a frozen package's file name, or None."""
    if name.endswith(".src.rpm"):
        return None
    match = RPM_FILE.match(name)
    if match:
        return {"package": match.group("name"), "version": match.group("version") + "-" + match.group("release"),
                "arch": match.group("arch")}
    match = DEB_FILE.match(name)
    if match:
        return {"package": match.group("name"), "version": match.group("version").replace("%3a", ":"),
                "arch": match.group("arch")}
    return None


def _order(char: str) -> int:
    """dpkg's character weight: ``~`` before end-of-string, letters before other symbols."""
    if char == "~":
        return -1
    if char.isalpha():
        return ord(char)
    return ord(char) + 256


def _compare_part(left: str, right: str) -> int:
    """dpkg's verrevcmp on one upstream-version or revision string."""
    i = j = 0
    while i < len(left) or j < len(right):
        diff = 0
        while (i < len(left) and not left[i].isdigit()) or (j < len(right) and not right[j].isdigit()):
            a = _order(left[i]) if i < len(left) and not left[i].isdigit() else 0
            b = _order(right[j]) if j < len(right) and not right[j].isdigit() else 0
            if a != b:
                return -1 if a < b else 1
            i += 1
            j += 1
        while i < len(left) and left[i] == "0":
            i += 1
        while j < len(right) and right[j] == "0":
            j += 1
        while i < len(left) and left[i].isdigit() and j < len(right) and right[j].isdigit():
            if not diff:
                diff = (left[i] > right[j]) - (left[i] < right[j])
            i += 1
            j += 1
        if i < len(left) and left[i].isdigit():
            return 1
        if j < len(right) and right[j].isdigit():
            return -1
        if diff:
            return diff
    return 0


def compare_versions(left: str, right: str) -> int:
    """dpkg version comparison (epoch, upstream version, revision): -1, 0 or 1.

    Implements dpkg's own algorithm rather than a tuple approximation: an earlier version sorted
    ``1.0~rc1`` above ``1.0`` because a list comparison treats a shorter prefix as smaller.
    """
    def split(version: str) -> tuple[int, str, str]:
        epoch, _, rest = version.partition(":") if ":" in version else ("0", "", version)
        upstream, _, revision = rest.rpartition("-") if "-" in rest else (rest, "", "")
        return (int(epoch) if epoch.isdigit() else 0), upstream, revision

    le, lu, lr = split(left)
    re_, ru, rr = split(right)
    if le != re_:
        return -1 if le < re_ else 1
    return _compare_part(lu, ru) or _compare_part(lr, rr)


class TargetEnvironment:
    """Facts about the Case's target build, each with the file it came from."""

    def __init__(self, repo: Path, metadata: dict | None = None):
        self.repo = Path(repo)
        self.metadata = metadata or {}
        self.manifest = _read_json(self.repo / "manifest.json") or {}
        lock = _read_json(self.repo / "config/dependency-lock.json") or {}
        self.packages: dict[str, dict] = {}
        self.packages_source = "config/dependency-lock.json"
        for entry in lock.get("dependencies") or []:
            if isinstance(entry, dict) and isinstance(entry.get("package"), str):
                # Keep the target-architecture entry when a package appears for several arches.
                self.packages.setdefault(entry["package"], entry)
        if not self.packages:
            # The RPM hello Case ships no lock, only dependencies/rpms/ (145 files): without this
            # query_environment was not offered and every package claim of diagnose was unknown.
            self.packages = self._packages_from_file_names()
            if self.packages:
                self.packages_source = "file names under " + ", ".join(self._dependency_dirs())
        self.buildconfig_path = self._buildconfig_path()
        self.buildconfig = _read_text(self.buildconfig_path) if self.buildconfig_path else None

    # ------------------------------------------------------------- packages without a lock

    MAX_DEPENDENCY_FILES = 20000

    def _dependency_dirs(self) -> list[str]:
        declared = (self.manifest.get("build") or {}).get("dependency_dirs")
        dirs = [d for d in declared if isinstance(d, str) and d and not d.startswith("/")
                and ".." not in d.split("/")] if isinstance(declared, list) else []
        return dirs or ["dependencies"]

    def _packages_from_file_names(self) -> dict[str, dict]:
        """Packages of the frozen snapshot, read from file names alone; nothing is opened.

        ``name-version-release.arch.rpm`` and ``name_version_arch.deb``.  Version and release never
        contain a hyphen, so an RPM name is split from the right.  When a package is present for
        several architectures, the target's (or noarch/all) entry is kept.
        """
        target = self.target_arch
        found: dict[str, dict] = {}
        count = 0
        for directory in self._dependency_dirs():
            base = self.repo / directory
            if base.is_symlink() or not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                count += 1
                if count > self.MAX_DEPENDENCY_FILES:
                    break
                if path.is_symlink() or not path.is_file():
                    continue
                entry = _package_from_file_name(path.name)
                if entry is None:
                    continue
                entry["filename"] = path.relative_to(self.repo).as_posix()
                previous = found.get(entry["package"])
                if previous is None or (ARCH_NAMES.get(previous["arch"], previous["arch"]) not in (target, "noarch")
                                        and ARCH_NAMES.get(entry["arch"], entry["arch"]) in (target, "noarch")):
                    found[entry["package"]] = entry
        return found

    # ------------------------------------------------------------------ identity of the target

    def _buildconfig_path(self) -> Path | None:
        declared = ((self.manifest.get("build") or {}).get("buildconfig"))
        if isinstance(declared, str) and declared and not declared.startswith("/") and ".." not in declared.split("/"):
            return self.repo / declared
        configs = sorted((self.repo / "config").glob("*buildconfig")) if (self.repo / "config").is_dir() else []
        return configs[0] if configs else None

    @property
    def target_arch(self) -> str:
        """Target architecture: task metadata when present, else the validator manifest."""
        platform = self.metadata.get("platform") or {}
        stated = platform.get("target_arch") if isinstance(platform, dict) else None
        if isinstance(stated, str) and stated in ARCH_NAMES:
            return ARCH_NAMES[stated]
        built = (self.manifest.get("build") or {}).get("architecture")
        return ARCH_NAMES.get(built, "") if isinstance(built, str) else ""

    @property
    def target_source(self) -> str:
        platform = self.metadata.get("platform") or {}
        if isinstance(platform, dict) and platform.get("target_arch") in ARCH_NAMES:
            return "task metadata"
        return "manifest.json build.architecture" if self.target_arch else "unknown"

    @property
    def source_arch(self) -> str:
        """Source architecture: task metadata, else the Case id, else empty.

        The hosted task.json states neither architecture.  Released Case ids have the form
        ``launchpad-<series>-<source deb arch>-<target deb arch>-<package>-<hash>``; on all 200
        development Cases the two fields agree with the published platform metadata.  The id is
        used only when it is consistent with the manifest's target, so a hidden Case named
        differently yields "unknown" rather than a wrong source.
        """
        platform = self.metadata.get("platform") or {}
        stated = platform.get("source_arch") if isinstance(platform, dict) else None
        if isinstance(stated, str) and stated in ARCH_NAMES:
            return ARCH_NAMES[stated]
        parsed = self._case_id_arches()
        if parsed and parsed[1] == self.target_arch:
            return parsed[0]
        return ""

    @property
    def source_arch_source(self) -> str:
        platform = self.metadata.get("platform") or {}
        if isinstance(platform, dict) and platform.get("source_arch") in ARCH_NAMES:
            return "task metadata"
        return "case id (consistent with manifest target)" if self.source_arch else "unknown"

    def _case_id_arches(self) -> tuple[str, str] | None:
        case_id = self.metadata.get("case_id") or self.manifest.get("case_id") or ""
        match = CASE_ID.match(case_id) if isinstance(case_id, str) else None
        if not match:
            return None
        return ARCH_NAMES[match.group(1)], ARCH_NAMES[match.group(2)]

    @property
    def expected_artifacts(self) -> dict[str, list[str]]:
        expected = self.manifest.get("expected_artifacts") or {}
        return {kind: [p for p in (expected.get(kind) or []) if isinstance(p, str)]
                for kind in ("binary", "source")}

    @property
    def patch_policy(self) -> dict[str, list[str]]:
        policy = self.manifest.get("patch_policy") or {}
        return {kind: [p for p in (policy.get(kind) or []) if isinstance(p, str)]
                for kind in ("allowed_paths", "forbidden_paths")}

    @property
    def distribution(self) -> dict[str, str]:
        """Macros the buildconfig's ``Macros:`` blocks define for the target build.

        Only lines inside ``Macros:`` ... ``:Macros`` (or to the end of the file) are macros.
        Outside them an OBS prjconf holds its own directives -- ``%define`` for its conditionals,
        ``%if``/``%ifarch``, ``Release:`` -- and an earlier version read every ``%word value`` line as a macro:
        the RPM hello Case's distribution was 3,747 characters and listed ``if``, ``ifarch: s390x``
        and ``tuneflag: zEC12`` (an s390x tuning flag) for an x86_64 build.  A macro is kept only
        when every enclosing condition is decidably true for the target: ``%ifarch``/``%ifnarch``
        with literal architecture names are decided, ``%if`` expressions are not.  A later
        definition overrides an earlier one, as in the prjconf.  The Debian buildconfigs have one
        unconditional block, so they give the same three macros as before.
        """
        out: dict[str, str] = {}
        in_block, continued = False, False
        conditions: list[bool | None] = []  # one per open conditional; None = undecidable
        target = self.target_arch
        for raw in (self.buildconfig or "").splitlines():
            line = raw.strip()
            if continued:  # the body of a multi-line macro, which is not shown
                continued = line.endswith("\\")
                continue
            if line == "Macros:":
                in_block = True
                continue
            if line == ":Macros":
                in_block = False
                continue
            directive = CONDITIONAL.match(line)
            if directive:
                kind, words = directive.group(1), directive.group(2).split()
                if kind in ("ifarch", "ifnarch"):
                    conditions.append(_arch_condition(kind, words, target))
                elif kind.startswith("if"):
                    conditions.append(None)
                elif kind == "else" and conditions:
                    conditions[-1] = None if conditions[-1] is None else not conditions[-1]
                elif kind.startswith("elif") and conditions:
                    conditions[-1] = None
                elif kind == "endif" and conditions:
                    conditions.pop()
                continue
            match = re.match(r"^%(\w+)\s+(\S.*)$", line)
            if not in_block or not match or match.group(1) in DIRECTIVES:
                continue
            value = match.group(2).strip()
            if value.endswith("\\"):
                continued = True
                continue
            if all(condition is True for condition in conditions):
                out[match.group(1)] = value
        return out

    DISTRIBUTION_CHARS = 4000  # an OBS prjconf can define hundreds of macros; the first ones are kept

    def _distribution_view(self) -> dict:
        """``distribution`` for the overview, bounded; says how many macros were left out."""
        macros = self.distribution
        shown: dict[str, str] = {}
        for key, value in macros.items():
            shown[key] = value
            if len(json.dumps(shown, ensure_ascii=False)) > self.DISTRIBUTION_CHARS:
                del shown[key]
                break
        view = {"distribution": shown}
        if len(shown) < len(macros):
            view["distribution_omitted"] = len(macros) - len(shown)
        return view

    # ----------------------------------------------------------------------- package facts

    def version(self, package: str) -> str | None:
        entry = self.packages.get(package)
        return entry.get("version") if entry else None

    def installed(self, package: str) -> bool | None:
        """Whether the package is in the frozen target environment; None without a lock."""
        if not self.packages:
            return None
        return package in self.packages

    def query(self, packages: list[str]) -> dict:
        """Versions of the named packages in the target build, and which are absent."""
        result = {"available": bool(self.packages), "source": self.packages_source,
                  "versions": {}, "absent": []}
        for name in packages[:40]:
            if not isinstance(name, str) or not name:
                continue
            version = self.version(name)
            if version is None:
                result["absent"].append(name)
            else:
                result["versions"][name] = version
        if not self.packages:
            result["note"] = "No dependency lock in the worktree; versions are unknown, not absent."
        return result

    def search(self, pattern: str, limit: int = 40) -> list[dict]:
        """Packages whose name matches a case-insensitive substring or ``*`` glob."""
        if not isinstance(pattern, str) or not pattern.strip():
            return []
        text = pattern.strip().lower()
        regex = re.compile("^" + ".*".join(map(re.escape, text.split("*"))) + "$") if "*" in text else None
        hits = []
        for name, entry in sorted(self.packages.items()):
            if (regex.match(name.lower()) if regex else text in name.lower()):
                hits.append({"package": name, "version": entry.get("version"), "arch": entry.get("arch")})
                if len(hits) >= limit:
                    break
        return hits

    def toolchain(self) -> dict[str, str]:
        """Versions of the packages that decide default build behaviour."""
        names = ("gcc", "g++", "cpp", "binutils", "dpkg-dev", "libdpkg-perl", "debhelper", "dh-python",
                 "python3", "cmake", "meson", "ninja-build", "rustc", "cargo", "golang-go", "perl",
                 "autoconf", "automake", "libtool", "pkgconf", "pkg-config")
        out = {name: self.version(name) for name in names if self.version(name)}
        for name in sorted(self.packages):
            # gcc-13 (Debian) and gcc13 (openSUSE) name the same versioned compiler.
            if re.fullmatch(r"(?:gcc|g\+\+|cpp|clang|python3\.\d+|rustc-\d[\d.]*)(?:-?\d+)?", name) and name not in out:
                out[name] = self.version(name)
        return out

    # --------------------------------------------------------------------------- the tool

    def execute(self, arguments: dict) -> dict:
        """Answer one ``query_environment`` call: exact names, a name pattern, or both."""
        if not isinstance(arguments, dict):
            raise ValueError("query_environment takes an object")
        unknown = set(arguments) - {"packages", "pattern"}
        if unknown:
            raise ValueError(f"unknown argument(s): {', '.join(sorted(unknown))}")
        packages = arguments.get("packages") or []
        pattern = arguments.get("pattern")
        if not isinstance(packages, list) or not all(isinstance(p, str) for p in packages):
            raise ValueError("packages must be a list of package names")
        if pattern is not None and not isinstance(pattern, str):
            raise ValueError("pattern must be a string")
        if not packages and not pattern:
            raise ValueError("give packages, pattern, or both")
        result = self.query(packages) if packages else {"available": bool(self.packages),
                                                        "source": self.packages_source}
        if pattern:
            result["matches"] = self.search(pattern)
            result["pattern"] = pattern
        result["target_arch"] = self.target_arch or None
        return result

    # ------------------------------------------------------------------------- task context

    def overview(self) -> dict:
        """What the model is told once, at the start."""
        return {
            "target_arch": self.target_arch or None,
            "target_arch_source": self.target_source,
            "source_arch": self.source_arch or None,
            "source_arch_source": self.source_arch_source,
            "expected_artifacts": self.expected_artifacts,
            "patch_policy": self.patch_policy,
            **self._distribution_view(),
            "locked_packages": len(self.packages),
            **({"packages_source": self.packages_source}
               if self.packages and self.packages_source != "config/dependency-lock.json" else {}),
            "toolchain": self.toolchain(),
            "meaning": ("Frozen facts of the official target build, read from the Case files. "
                        "The build installs exactly these package versions and nothing else; use "
                        "query_environment to check a package before assuming it is or is not there. "
                        "expected_artifacts are the file name patterns the validator requires after the "
                        "build; patch_policy lists the paths a repair may change."),
        }
