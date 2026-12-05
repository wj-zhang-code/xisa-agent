"""Platform models: what a GCC-compatible compiler predefines on each Linux target, plus ABI facts.

Generated from `clang -target <triple> -dM -E -x c /dev/null` (Apple clang 17), filtered to
architecture, ABI and feature macros; GCC defines the same names for these targets. Compiler
identity macros (__clang__, __GNUC__ version) and the CPU-feature macros that depend on -march
are listed separately, because they change with flags, not with the architecture.
"""
from __future__ import annotations

ARCH_MACROS = {
    "x86_64": {"__x86_64__": "1", "__x86_64": "1", "__amd64__": "1", "__amd64": "1", "__LP64__": "1", "_LP64": "1",
               "__SSE__": "1", "__SSE2__": "1", "__SSE_MATH__": "1", "__SSE2_MATH__": "1", "__MMX__": "1",
               "__FLOAT128__": "1", "__SIZEOF_FLOAT128__": "16", "__SIZEOF_INT128__": "16",
               "__SIZEOF_LONG_DOUBLE__": "16", "__LDBL_MANT_DIG__": "64",
               "__BYTE_ORDER__": "__ORDER_LITTLE_ENDIAN__", "__ORDER_LITTLE_ENDIAN__": "1234", "__ORDER_BIG_ENDIAN__": "4321"},
    "aarch64": {"__aarch64__": "1", "__ARM_ARCH": "8", "__ARM_NEON": "1", "__ARM_FP": "0xE", "__ARM_64BIT_STATE": "1",
                "__LP64__": "1", "_LP64": "1", "__CHAR_UNSIGNED__": "1", "__WCHAR_UNSIGNED__": "1",
                "__SIZEOF_INT128__": "16", "__SIZEOF_LONG_DOUBLE__": "16", "__LDBL_MANT_DIG__": "113",
                "__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16": "1",
                "__BYTE_ORDER__": "__ORDER_LITTLE_ENDIAN__", "__ORDER_LITTLE_ENDIAN__": "1234", "__ORDER_BIG_ENDIAN__": "4321"},
    "riscv64": {"__riscv": "1", "__riscv_xlen": "64", "__riscv_flen": "64", "__riscv_atomic": "1", "__riscv_compressed": "1",
                "__riscv_float_abi_double": "1", "__riscv_mul": "1", "__riscv_div": "1",
                "__LP64__": "1", "_LP64": "1", "__CHAR_UNSIGNED__": "1",
                "__SIZEOF_INT128__": "16", "__SIZEOF_LONG_DOUBLE__": "16", "__LDBL_MANT_DIG__": "113",
                "__BYTE_ORDER__": "__ORDER_LITTLE_ENDIAN__", "__ORDER_LITTLE_ENDIAN__": "1234", "__ORDER_BIG_ENDIAN__": "4321"},
}
# Every Linux target with GCC: these are defined on all three; their values do not separate the architectures.
COMMON = {"__linux__": "1", "__linux": "1", "linux": "1", "__unix__": "1", "__unix": "1", "unix": "1", "__ELF__": "1",
          "__GNUC__": "13", "__STDC__": "1", "__STDC_HOSTED__": "1", "__CHAR_BIT__": "8", "__SIZEOF_POINTER__": "8",
          "__SIZEOF_LONG__": "8", "__SIZEOF_INT__": "4", "__SIZEOF_SHORT__": "2", "__SIZEOF_LONG_LONG__": "8"}
# Prefixes whose macros are architecture-specific: a name with such a prefix that the target does not define is
# known false on that target (for example __ARM_FEATURE_SVE on x86_64), while unknown names stay unknown.
ARCH_PREFIXES = {
    "x86_64": ("__x86_64", "__amd64", "__i386", "__i486", "__i586", "__i686", "__SSE", "__AVX", "__MMX", "__FMA", "__BMI",
               "__F16C", "__POPCNT", "__PCLMUL", "__AES", "__SHA", "__k8", "__core", "__haswell", "_M_X64", "_M_IX86", "_M_AMD64"),
    "aarch64": ("__aarch64", "__arm", "__ARM", "_M_ARM", "__thumb"),
    "riscv64": ("__riscv",),
    "other": ("__powerpc", "__ppc", "__PPC", "_ARCH_PPC", "__s390", "__mips", "__loongarch", "__sparc", "__alpha", "__hppa",
              "__ia64", "__sh__", "__m68k", "__or1k", "__nios2", "__e2k"),
}
FAMILY = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64", "riscv64": "riscv64"}
DEB_ARCH = {"x86_64": "amd64", "aarch64": "arm64", "riscv64": "riscv64"}
GNU_CPU = {"x86_64": "x86_64", "aarch64": "aarch64", "riscv64": "riscv64"}


MODELLED = set().union(*ARCH_MACROS.values())


def known_false(name: str, arch: str) -> bool:
    """True when `name` is undefined on `arch` with default flags: an architecture macro of another
    architecture (for example __ARM_FEATURE_SVE on x86_64), or an ABI macro that another platform model
    defines and this one does not (for example __CHAR_UNSIGNED__ on x86_64). Flags such as
    -funsigned-char can still define it; command-line defines are applied on top of the model."""
    if name in ARCH_MACROS[arch] or name in COMMON:
        return False
    if name in MODELLED:
        return True
    return any(name.startswith(p) for a, prefixes in ARCH_PREFIXES.items() if a != arch for p in prefixes)


def model(arch: str) -> dict:
    arch = FAMILY.get(arch, arch)
    return {"arch": arch, "macros": {**COMMON, **ARCH_MACROS[arch]}}
