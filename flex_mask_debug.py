"""Host-side BlockMask dump for FlexAttention NPU kernels.

Drop this file next to the kernel module and call dump_block_mask() right
before the kernel launch. Everything runs on the host, so the compiled kernel
is not affected. Enable with FLEX_MASK_DEBUG=1.
"""

import os

import torch

_ENV = "FLEX_MASK_DEBUG"
_MAP_ROWS = 48
_MAP_COLS = 96
_ROWS_SHOWN = 8


def enabled():
    return os.environ.get(_ENV, "") not in ("", "0", "false", "False")


def _stats(name, t):
    flat = t.reshape(-1).to(torch.int64)
    n = flat.numel()
    print(f"  {name} shape={tuple(t.shape)} dtype={t.dtype} numel={n}")
    if n == 0:
        print("    EMPTY")
        return flat
    mn, mx, sm = int(flat.min()), int(flat.max()), int(flat.sum())
    print(f"    min={mn} max={mx} mean={sm / n:.3f} sum={sm}")
    if mx - mn <= 64:
        hist = torch.bincount(flat - mn)
        pairs = [(mn + i, int(c)) for i, c in enumerate(hist) if c]
        print(f"    histogram {{value: q_blocks}} = {dict(pairs)}")
    else:
        qs = torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0])
        vals = torch.quantile(flat.to(torch.float32), qs).tolist()
        print("    quantiles p0/p50/p90/p99/p100 = " + ", ".join(f"{v:.1f}" for v in vals))
    if mn == mx == 0:
        print("    >>> ALL ZERO")
    return flat


def _runs(values):
    """Compact a sorted index list into runs: [0,1,2,5] -> '0-2,5'."""
    if not values:
        return "-"
    out, start, prev = [], values[0], values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = v
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def _trip_counts(num_blks, sparse_multiple, kv_len, block_n):
    """Reproduce the kernel's block_n_end for every q-block."""
    cap = max((kv_len + block_n - 1) // block_n, 1)
    return torch.clamp(num_blks.to(torch.int64) * sparse_multiple, max=cap)


def _rows(num_blks, idx, q_blocks):
    """Per-q-block list of valid KV block indices, as python lists."""
    counts = num_blks.reshape(-1)[:q_blocks].tolist()
    table = idx.reshape(-1, idx.shape[-1])[:q_blocks]
    return counts, table


def _print_rows(label, counts, table, q_blocks):
    print(f"  {label} (first/last {_ROWS_SHOWN} q-blocks, valid entries only)")
    shown = list(range(min(_ROWS_SHOWN, q_blocks)))
    tail = [i for i in range(max(0, q_blocks - _ROWS_SHOWN), q_blocks) if i not in shown]
    for i in shown:
        n = counts[i]
        print(f"    q_blk {i:>6} | n={n:<6} | kv={_runs(table[i, :n].tolist())}")
    if tail:
        print("    ...")
        for i in tail:
            n = counts[i]
            print(f"    q_blk {i:>6} | n={n:<6} | kv={_runs(table[i, :n].tolist())}")


def _print_map(p_counts, p_table, f_counts, f_table, q_blocks, kv_blocks):
    rows = min(_MAP_ROWS, q_blocks)
    cols = min(_MAP_COLS, kv_blocks)
    grid = [[" "] * cols for _ in range(rows)]
    for r in range(rows):
        q = min(q_blocks - 1, (r * q_blocks) // rows)
        for sym, counts, table in (("+", p_counts, p_table), ("#", f_counts, f_table)):
            n = counts[q]
            if n <= 0:
                continue
            for kv in table[q, :n].tolist():
                if 0 <= kv < kv_blocks:
                    c = min(cols - 1, (kv * cols) // kv_blocks)
                    if grid[r][c] != "#":
                        grid[r][c] = sym
    print(f"  block map {rows}x{cols} (rows=q-blocks, cols=kv-blocks, '#'=full '+'=partial '.'=empty)")
    print("    +" + "-" * cols + "+")
    for r in range(rows):
        line = "".join(ch if ch != " " else "." for ch in grid[r])
        print(f"    |{line}|")
    print("    +" + "-" * cols + "+")


def dump_block_mask(
    tag,
    bm,
    block_mask,
    *,
    Z,
    Hq,
    Hkv,
    M,
    N,
    num_q_blocks,
    num_kv_blocks,
    num_tasks,
    grid,
    BLOCK_M,
    BLOCK_N,
    SPARSE_Q_BLOCK_SIZE,
    SPARSE_KV_BLOCK_SIZE,
    q_side=False,
    extra=None,
):
    if not enabled():
        return

    q_mult = SPARSE_Q_BLOCK_SIZE // BLOCK_M
    kv_mult = SPARSE_KV_BLOCK_SIZE // BLOCK_N
    cores = grid[0] if isinstance(grid, (tuple, list)) else int(grid)

    print(f"\n{'=' * 78}")
    print(f"FLEX MASK DEBUG [{tag}]")
    print(f"{'=' * 78}")
    print(f"  geometry   Z={Z} Hq={Hq} Hkv={Hkv} Q_LEN={M} KV_LEN={N}")
    print(f"  tiles      BLOCK_M={BLOCK_M} BLOCK_N={BLOCK_N} "
          f"SPARSE_Q={SPARSE_Q_BLOCK_SIZE} SPARSE_KV={SPARSE_KV_BLOCK_SIZE}")
    print(f"  multiples  SPARSE_Q_MULTIPLE={q_mult} SPARSE_KV_MULTIPLE={kv_mult}")
    print(f"  blocks     num_q_blocks={num_q_blocks} num_kv_blocks={num_kv_blocks}")
    print(f"  launch     num_tasks={num_tasks} grid={grid} "
          f"outer_iters_per_core~{-(-num_tasks // max(cores, 1))}")
    attr = getattr(block_mask, "has_full_blocks", "<missing>")
    print(f"  flags      has_full_blocks(attr)={attr} passed={bm.get('has_full_blocks')} "
          f"use_packed_partial_mask={bm.get('use_packed_partial_mask')}")
    if extra:
        for k, v in extra.items():
            print(f"             {k}={v}")

    if q_side:
        pn, pi = bm["q_num_blks"].cpu(), bm["q_idx"].cpu()
        fn, fi = bm["full_q_num_blks"].cpu(), bm["full_q_idx"].cpu()
        outer, inner, o_mult, o_len, o_blk = num_kv_blocks, num_q_blocks, q_mult, M, BLOCK_M
        names = ("q_num_blks", "full_q_num_blks", "q_idx", "full_q_idx")
    else:
        pn, pi = bm["kv_num_blks"].cpu(), bm["kv_idx"].cpu()
        fn, fi = bm["full_kv_num_blks"].cpu(), bm["full_kv_idx"].cpu()
        outer, inner, o_mult, o_len, o_blk = num_q_blocks, num_kv_blocks, kv_mult, N, BLOCK_N
        names = ("kv_num_blks", "full_kv_num_blks", "kv_idx", "full_kv_idx")

    print("\n  --- block counts (device -> host, one sync) ---")
    p_flat = _stats(names[0], pn)
    f_flat = _stats(names[1], fn)

    p_trip = _trip_counts(p_flat, o_mult, o_len, o_blk)
    f_trip = _trip_counts(f_flat, o_mult, o_len, o_blk)
    reps = max(num_tasks // max(outer, 1), 1)
    p_tot, f_tot = int(p_trip.sum()) * reps, int(f_trip.sum()) * reps
    print("\n  --- inner-loop trip counts (same formula as kernel block_n_end) ---")
    print(f"    partial per outer iter: min={int(p_trip.min())} max={int(p_trip.max())} "
          f"mean={float(p_trip.float().mean()):.3f}")
    print(f"    full    per outer iter: min={int(f_trip.min())} max={int(f_trip.max())} "
          f"mean={float(f_trip.float().mean()):.3f}")
    print(f"    totals over all {num_tasks} tasks: partial={p_tot} full={f_tot} "
          f"all={p_tot + f_tot}")
    print(f"    inner iters per outer iter = {(p_tot + f_tot) / max(num_tasks, 1):.3f}")

    if int(f_flat.sum()) == 0 and bm.get("has_full_blocks"):
        print("    >>> MISMATCH: no full blocks, but HAS_FULL_BLOCKS=True was passed")
    if int(f_flat.sum()) > 0 and not bm.get("has_full_blocks"):
        print("    >>> BUG: full blocks exist, but HAS_FULL_BLOCKS=False was passed")

    print("\n  --- index tables ---")
    p_counts, p_table = _rows(p_flat, pi, outer)
    f_counts, f_table = _rows(f_flat, fi, outer)
    _print_rows(names[2], p_counts, p_table, outer)
    _print_rows(names[3], f_counts, f_table, outer)

    print()
    _print_map(p_counts, p_table, f_counts, f_table, outer, inner)
    print(f"{'=' * 78}\n", flush=True)
