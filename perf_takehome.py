"""
# Anthropic's Original Performance Engineering Take-home (Release version)
"""
from collections import defaultdict
import random
import unittest

from problem import (
    Engine, DebugInfo, SLOT_LIMITS, VLEN, N_CORES, SCRATCH_SIZE,
    Machine, Tree, Input, HASH_STAGES, reference_kernel, build_mem_image, reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots, vliw=False):
        return [{e: [s]} for e, s in slots]

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def emit(self, bundle):
        self.instrs.append(bundle)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def pc(self):
        return len(self.instrs)

    def build_kernel(self, forest_height, n_nodes, batch_size, rounds):
        NG = batch_size // VLEN  # 32

        t1 = self.alloc_scratch("t1")
        t2 = self.alloc_scratch("t2")

        init_vars = ["rounds","n_nodes","batch_size","forest_height",
                     "forest_values_p","inp_indices_p","inp_values_p"]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", t1, i))
            self.add("load", ("load", self.scratch[v], t1))

        S = self.scratch
        z = self.scratch_const(0)
        one = self.scratch_const(1)

        V1 = self.alloc_scratch("V1", VLEN)
        V2 = self.alloc_scratch("V2", VLEN)
        V0 = self.alloc_scratch("V0", VLEN)
        VN = self.alloc_scratch("VN", VLEN)
        VF = self.alloc_scratch("VF", VLEN)

        hcv = []
        for hi in range(6):
            c1 = self.alloc_scratch(f"h1_{hi}", VLEN)
            c3 = self.alloc_scratch(f"h3_{hi}", VLEN)
            hcv.append((c1, c3))

        # Compute set
        c_idx = self.alloc_scratch("c_idx", VLEN)
        c_val = self.alloc_scratch("c_val", VLEN)
        c_nv  = self.alloc_scratch("c_nv", VLEN)
        c_adr = self.alloc_scratch("c_adr", VLEN)
        c_t1  = self.alloc_scratch("c_t1", VLEN)
        c_t2  = self.alloc_scratch("c_t2", VLEN)
        c_cmp = self.alloc_scratch("c_cmp", VLEN)

        # Next-load set
        n_idx = self.alloc_scratch("n_idx", VLEN)
        n_val = self.alloc_scratch("n_val", VLEN)
        n_nv  = self.alloc_scratch("n_nv", VLEN)
        n_adr = self.alloc_scratch("n_adr", VLEN)

        rc  = self.alloc_scratch("rc")
        gc  = self.alloc_scratch("gc")
        ip  = self.alloc_scratch("ip")   # load pointer (next group to load)
        vp  = self.alloc_scratch("vp")
        sip = self.alloc_scratch("sip")  # store pointer (current compute group)
        svp = self.alloc_scratch("svp")
        RS  = self.alloc_scratch("RS")
        GS  = self.alloc_scratch("GS")
        VL  = self.alloc_scratch("VL")

        # Init
        self.emit({"load": [("const", RS, rounds), ("const", GS, NG - 1)]})
        self.emit({"load": [("const", VL, VLEN)]})
        self.emit({"valu": [("vbroadcast", V1, one)], "load": [("const", t1, 2)]})
        self.emit({"valu": [("vbroadcast", V2, t1), ("vbroadcast", V0, z)]})
        self.emit({"valu": [("vbroadcast", VN, S["n_nodes"]),
                            ("vbroadcast", VF, S["forest_values_p"])]})
        for hi, (o1, v1, o2, o3, v3) in enumerate(HASH_STAGES):
            self.emit({"valu": [("vbroadcast", hcv[hi][0], self.scratch_const(v1)),
                                ("vbroadcast", hcv[hi][1], self.scratch_const(v3))]})

        self.add("flow", ("pause",))
        self.emit({"load": [("const", rc, 0)]})

        round_top = self.pc()
        # sip/svp = group 0, ip/vp = group 1
        self.emit({"alu": [("+", sip, S["inp_indices_p"], z),
                           ("+", svp, S["inp_values_p"], z)],
                   "load": [("const", gc, 0)]})
        self.emit({"alu": [("+", ip, sip, VL), ("+", vp, svp, VL)]})

        # === PROLOGUE: Load group 0 into c_ ===
        self.emit({"load": [("vload", c_idx, sip), ("vload", c_val, svp)]})
        # compute addresses (c_idx available next cycle)
        self.emit({"valu": [("+", c_adr, c_idx, VF)]})
        # gather
        for p in range(0, 8, 2):
            self.emit({"load": [("load_offset", c_nv, c_adr, p),
                                ("load_offset", c_nv, c_adr, p + 1)]})

        # === PIPELINED LOOP: 31 iterations (groups 0..30 compute, loading 1..31) ===
        group_top = self.pc()
        H = HASH_STAGES

        # Cy1: XOR c | vload next idx,val
        self.emit({"valu": [("^", c_val, c_val, c_nv)],
                   "load": [("vload", n_idx, ip), ("vload", n_val, vp)]})

        # Cy2: hash0 part1 (reads c_val from cy1 end? No - reads c_val from START of cy2
        #   which is the XOR result from cy1. YES, cy1 writes c_val at end, cy2 reads at start = XOR'd value.)
        self.emit({"valu": [(H[0][0], c_t1, c_val, hcv[0][0]),
                            (H[0][3], c_t2, c_val, hcv[0][1])]})

        # Cy3: hash0 merge | compute n_adr (n_idx available from cy1 load, written end cy1, available start cy3?
        #   cy1 writes n_idx end of cy1. Start of cy2, n_idx has new value. Start of cy3, n_idx has new value. YES.)
        #   Wait: n_idx is written by vload in cy1. At end of cy1, n_idx gets updated.
        #   At start of cy2, n_idx IS updated (reads see values from before current cycle,
        #   which for cy2 means values after cy1 completed). So n_idx IS available at cy2.
        #   But I put addr computation at cy3 just to be safe and because cy2 valu is full.
        self.emit({"valu": [(H[0][2], c_val, c_t1, c_t2),
                            ("+", n_adr, n_idx, VF)]})

        # Cy4: hash1 p1 | gather n[0:2] (n_adr written end cy3, available start cy4)
        self.emit({"valu": [(H[1][0], c_t1, c_val, hcv[1][0]),
                            (H[1][3], c_t2, c_val, hcv[1][1])],
                   "load": [("load_offset", n_nv, n_adr, 0),
                            ("load_offset", n_nv, n_adr, 1)]})

        # Cy5: hash1 merge | gather n[2:4]
        self.emit({"valu": [(H[1][2], c_val, c_t1, c_t2)],
                   "load": [("load_offset", n_nv, n_adr, 2),
                            ("load_offset", n_nv, n_adr, 3)]})

        # Cy6: hash2 p1 | gather n[4:6]
        self.emit({"valu": [(H[2][0], c_t1, c_val, hcv[2][0]),
                            (H[2][3], c_t2, c_val, hcv[2][1])],
                   "load": [("load_offset", n_nv, n_adr, 4),
                            ("load_offset", n_nv, n_adr, 5)]})

        # Cy7: hash2 merge | gather n[6:8]
        self.emit({"valu": [(H[2][2], c_val, c_t1, c_t2)],
                   "load": [("load_offset", n_nv, n_adr, 6),
                            ("load_offset", n_nv, n_adr, 7)]})

        # Cy8-13: hash3-5
        for hi in range(3, 6):
            self.emit({"valu": [(H[hi][0], c_t1, c_val, hcv[hi][0]),
                                (H[hi][3], c_t2, c_val, hcv[hi][1])]})
            self.emit({"valu": [(H[hi][2], c_val, c_t1, c_t2)]})

        # Cy14: val&1, 2*idx
        self.emit({"valu": [("&", c_t1, c_val, V1), ("*", c_idx, c_idx, V2)]})
        # Cy15: idx = 2*idx + 1
        self.emit({"valu": [("+", c_idx, c_idx, V1)]})
        # Cy16: idx += (val&1)
        self.emit({"valu": [("+", c_idx, c_idx, c_t1)]})
        # Cy17: compare
        self.emit({"valu": [("<", c_cmp, c_idx, VN)]})
        # Cy18: vselect + store val
        self.emit({"flow": [("vselect", c_idx, c_cmp, c_idx, V0)],
                   "store": [("vstore", svp, c_val)]})
        # Cy19: store idx | copy n->c | advance sip/svp and ip/vp | gc++
        self.emit({"store": [("vstore", sip, c_idx)],
                   "valu": [("+", c_idx, n_idx, V0),
                            ("+", c_val, n_val, V0),
                            ("+", c_nv, n_nv, V0)],
                   "alu": [("+", sip, ip, z), ("+", svp, vp, z),
                           ("+", ip, ip, VL), ("+", vp, vp, VL),
                           ("+", gc, gc, one)]})

        # Cy20-21: loop
        self.emit({"alu": [("<", t1, gc, GS)]})
        self.emit({"flow": [("cond_jump", t1, group_top)]})

        # === EPILOGUE: last group in c_ (copied from n_ in last iter) ===
        # sip/svp point to last group's address (set in cy19 of last iter)
        self.emit({"valu": [("^", c_val, c_val, c_nv)]})
        for hi in range(6):
            self.emit({"valu": [(H[hi][0], c_t1, c_val, hcv[hi][0]),
                                (H[hi][3], c_t2, c_val, hcv[hi][1])]})
            self.emit({"valu": [(H[hi][2], c_val, c_t1, c_t2)]})
        self.emit({"valu": [("&", c_t1, c_val, V1), ("*", c_idx, c_idx, V2)]})
        self.emit({"valu": [("+", c_idx, c_idx, V1)]})
        self.emit({"valu": [("+", c_idx, c_idx, c_t1)]})
        self.emit({"valu": [("<", c_cmp, c_idx, VN)]})
        self.emit({"flow": [("vselect", c_idx, c_cmp, c_idx, V0)],
                   "store": [("vstore", svp, c_val)]})
        self.emit({"store": [("vstore", sip, c_idx)]})

        # Round loop
        self.emit({"alu": [("+", rc, rc, one)]})
        self.emit({"alu": [("<", t1, rc, RS)]})
        self.emit({"flow": [("cond_jump", t1, round_top)]})
        self.emit({"flow": [("pause",)]})


BASELINE = 147734

def do_kernel_test(forest_height, rounds, batch_size, seed=123, trace=False, prints=False):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)
    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    value_trace = {}
    machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=N_CORES,
                      value_trace=value_trace, trace=trace)
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        assert (machine.mem[inp_values_p:inp_values_p+len(inp.values)]
                == ref_mem[inp_values_p:inp_values_p+len(inp.values)]), f"Incorrect round {i}"
    print("CYCLES:", machine.cycle)
    print("Speedup:", BASELINE / machine.cycle)
    return machine.cycle

class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5]:mem[5]+len(inp.indices)]
            assert inp.values == mem[mem[6]:mem[6]+len(inp.values)]
    def test_kernel_trace(self):
        do_kernel_test(10, 16, 256, trace=True, prints=False)
    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)

if __name__ == "__main__":
    unittest.main()
