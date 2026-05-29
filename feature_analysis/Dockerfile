# ── Stage 1: base ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

WORKDIR /app

# System deps for opencv-headless and other C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: builder ───────────────────────────────────────────────────────
FROM base AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv

COPY pyproject.toml README.md ./
COPY src/ src/
COPY vendor/ vendor/

# Install only the core (non-LAPA-runtime) deps and the package itself.
# For the GPU / LAPA-runtime variant, build with --build-arg EXTRAS=lapa-runtime
# For the depth / LAQ variant, build with --build-arg EXTRAS=lapa-runtime,laq-runtime
ARG EXTRAS=""

RUN if [ -n "$EXTRAS" ]; then \
        uv pip install --system -e ".[$EXTRAS]"; \
    else \
        uv pip install --system -e .; \
    fi

# Force-reinstall CUDA torch/torchvision AFTER all other extras so that
# any CPU torch pulled in by transitive deps (e.g. ema-pytorch) is overridden.
# --no-deps prevents the resolver from downgrading torch back to a CPU wheel.
RUN if echo "$EXTRAS" | grep -q "laq"; then \
        pip install --force-reinstall --no-deps \
          --extra-index-url https://download.pytorch.org/whl/cu121 \
          "torch==2.2.0+cu121" \
          "torchvision==0.17.0+cu121"; \
    fi

# Register all CUDA libs from nvidia Python packages (e.g. libnvToolsExt.so.1,
# libcurand.so) so that ctypes can find them at runtime without LD_LIBRARY_PATH.
RUN if echo "$EXTRAS" | grep -q "laq"; then \
        find /usr/local/lib/python3.11/site-packages/nvidia \
             -maxdepth 4 -name "*.so*" -type f \
             -exec dirname {} \; 2>/dev/null | sort -u \
             > /etc/ld.so.conf.d/nvidia-python.conf \
        && ldconfig; \
    fi

# ── Stage 3: runtime ───────────────────────────────────────────────────────
FROM base AS runtime

COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin/lapa-geom  /usr/local/bin/lapa-geom
COPY --from=builder /app /app

# Clear PT_GNU_STACK PF_X (executable-stack) from jaxlib .so files.
# jaxlib ships with this flag set, but modern hardened kernels refuse to load
# such objects.  The flag is meaningless for a shared library — JAX does not
# need an executable stack.  Inline script avoids a COPY + separate file.
RUN python3 - <<'PYEOF'
import struct, pathlib
PT_GNU_STACK, PF_X = 0x6474E551, 1
for p in pathlib.Path("/usr/local/lib/python3.11/site-packages").rglob("*.so"):
    try:
        d = bytearray(p.read_bytes())
        if d[:4] != b"\x7fELF" or d[4] != 2:
            continue
        e = "<" if d[5] == 1 else ">"
        ph_off   = struct.unpack_from(e + "Q", d, 32)[0]
        ph_esz   = struct.unpack_from(e + "H", d, 54)[0]
        ph_num   = struct.unpack_from(e + "H", d, 56)[0]
        changed  = False
        for i in range(ph_num):
            o = ph_off + i * ph_esz
            if struct.unpack_from(e + "I", d, o)[0] == PT_GNU_STACK:
                fo = o + 4
                f  = struct.unpack_from(e + "I", d, fo)[0]
                if f & PF_X:
                    struct.pack_into(e + "I", d, fo, f & ~PF_X)
                    changed = True
        if changed:
            p.write_bytes(d)
            print(f"Cleared execstack: {p}")
    except Exception as exc:
        print(f"Skip {p}: {exc}")
PYEOF

# Refresh the dynamic-linker cache for nvidia Python packages.
RUN find /usr/local/lib/python3.11/site-packages/nvidia \
         -maxdepth 4 -name "*.so*" -type f \
         -exec dirname {} \; 2>/dev/null | sort -u \
         > /etc/ld.so.conf.d/nvidia-python.conf \
    && ldconfig \
    || true

WORKDIR /app

ENTRYPOINT ["lapa-geom"]
CMD ["--help"]
