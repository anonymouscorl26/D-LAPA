"""Clear the PF_X (executable stack) ELF flag from all .so files.

Some jaxlib binaries ship with PT_GNU_STACK marked executable, which causes
modern hardened kernels to reject mprotect(PROT_EXEC) with EINVAL.
Clearing the flag is safe — JAX does not actually require an executable stack.
"""
import struct
import pathlib

PT_GNU_STACK = 0x6474E551
PF_X = 1

site_packages = pathlib.Path("/usr/local/lib/python3.11/site-packages")
for so in site_packages.rglob("*.so"):
    try:
        data = bytearray(so.read_bytes())
        if data[:4] != b"\x7fELF" or data[4] != 2:  # must be 64-bit ELF
            continue
        endian = "<" if data[5] == 1 else ">"
        e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
        e_phentsize = struct.unpack_from(endian + "H", data, 54)[0]
        e_phnum = struct.unpack_from(endian + "H", data, 56)[0]
        changed = False
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if struct.unpack_from(endian + "I", data, off)[0] == PT_GNU_STACK:
                flags_off = off + 4  # p_flags is at offset 4 in Elf64_Phdr
                flags = struct.unpack_from(endian + "I", data, flags_off)[0]
                if flags & PF_X:
                    struct.pack_into(endian + "I", data, flags_off, flags & ~PF_X)
                    changed = True
        if changed:
            so.write_bytes(data)
            print(f"Cleared execstack: {so}")
    except Exception as exc:
        print(f"Skip {so}: {exc}")
