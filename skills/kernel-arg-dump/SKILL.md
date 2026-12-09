---
name: kernel-arg-dump
description: Intercept and dump the arguments of a GPU/NPU kernel at launch time, to find out why "the same" kernel behaves differently in two runs, or to reproduce one kernel in a standalone single-launch script. Use when comparing performance between two test paths, when a kernel is slower/faster than expected, before building a minimal reproducer, or before a simulator run that must contain only one kernel. Covers Triton (`JITFunction.run`) and the general pattern for any launcher API.
---

# Dumping kernel launch arguments

## When to reach for this

- Two runs call "the same" kernel and the durations differ. Do **not** theorise about why. Dump both argument sets and diff them.
- You need a standalone reproducer with exactly one kernel launch (simulator runs, `msprof op`, cycle-accurate tools). A simulator pass can cost minutes to hours per kernel, so stripping the host harness down to one launch is usually the single biggest time saver available.
- You are about to assert something about what a kernel receives. Measure it instead.

## The method

Wrap the launcher at the **class** level, filter by kernel name, print, call through.

Triton:

```python
from triton.runtime.jit import JITFunction

KERNEL = "<kernel function name>"
_orig = JITFunction.run

def run(self, *args, **kwargs):
    if self.fn.__name__ == KERNEL:
        print("grid:", kwargs.get("grid"))
        for name, val in zip(self.arg_names, args):
            print(f"  {name:24} {getattr(val, 'shape', val)} "
                  f"{getattr(val, 'dtype', '')} "
                  f"{tuple(val.stride()) if hasattr(val, 'stride') else ''}")
        for k, v in kwargs.items():
            if k not in ("grid", "warmup"):
                print(f"  {k:24} = {v!r}")
    return _orig(self, *args, **kwargs)

JITFunction.run = run
```

`self.arg_names` holds the kernel's parameter names in declaration order, so positional
arguments get labelled. Keyword arguments split into two groups: names present in
`arg_names` are kernel parameters (typically `constexpr`), everything else is a compile
option. Note the split in the dump — it matters.

Install it without editing the target: a launcher that patches, then `runpy.run_path`.

```python
import sys, runpy
# ... patch here ...
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
```

Then `python launcher.py target.py`, substituted for `python target.py` in whatever
profiling command already exists.

## Pitfalls, in order of how often they bite

**1. You hooked the wrong object.**
Grabbing `some_module.my_kernel` and wrapping its `.run` is the obvious approach and it
is unreliable. Projects commonly keep several modules exposing the same kernel name —
per-architecture variants, re-exports, aliases written straight into `sys.modules` by a
dispatch layer — and only one of those objects is actually launched. Patching the
launcher class instead and filtering on the function name is immune to this. Symptom if
you get it wrong: the hook reports "installed", the target runs, and no dump appears.
Always print which module the launch came from (`self.fn.__module__`) so a wrong hook is
visible rather than silent.

**2. You added kernels to the thing you are measuring.**
Any arithmetic on a device tensor inside the hook (`.sum()`, `.max()`, a comparison) is
another kernel in the profile and another entry in the simulator. Move to the host
first — `t.detach().cpu()` is a memcpy, not a compute task — and reduce there.
Allocations (`empty`, `empty_like`) are usually free, but `zeros`/`ones` may lower to a
fill kernel, so avoid them too.

**3. You dumped contents instead of metadata.**
For anything large, print `shape / dtype / stride / device / contiguity`. Strides deserve
attention: a non-contiguous or dynamically strided buffer changes the generated DMA and
is easy to miss. Pull contents to the host only for small index/metadata tensors.

**4. You dumped every launch.**
Harnesses call kernels repeatedly for warm-up and averaging. Keep a counter and dump the
first launch only, with an env override for "all" when you need to confirm the launches
are identical.

**5. Reentrancy, if you use an import hook.**
Arming the patch before the target's imports (so it is in place no matter when the kernel
module loads) usually means wrapping `builtins.__import__`. The patch body itself imports
the launcher module, which re-enters the hook. Guard with a flag or you will patch and
log dozens of times.

## Reconstruct the work, not just the arguments

Shapes alone rarely explain a duration. Most sparse or blocked kernels take their trip
counts from small index tensors — per-tile block counts, offset tables, task lists. Pull
those to the host and recompute the loop bounds exactly as the kernel does, by reading the
kernel source and copying the expression, including every clamp. Report the resulting
total work (iterations, or FLOPs).

That single line is what makes two durations comparable. A ratio of durations is
meaningless until you know the ratio of work, and the usual outcome of this exercise is
that the two runs were never solving the same problem.

## Then build the single-launch reproducer

With the dump in hand, write a standalone script that constructs those exact arguments
and launches the kernel once:

- do all host-side preparation on the CPU — input tensors, masks, index tables, schedules
  — and move only the buffers the kernel reads to the device, immediately before the
  launch;
- assert that nothing leaked to the device early (check `.device.type` on every prepared
  tensor);
- no warm-up, no loop, no autotune;
- verify numerics against a host reference computed **after** the launch, behind a flag,
  so the measurement path stays clean.

Validate the reproducer by dumping its launch with the same hook and diffing against the
original. Identical dump means you are in the same coordinate system and any remaining
difference in duration is real.
