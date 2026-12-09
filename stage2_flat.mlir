module attributes {ascend.cv_pipeline_blocks = [{bottleneck = "scalar_cube", core = "MIXED", cycles = 0 : i64, depends_on = [], id = -1 : i64, iter_cycles = 0 : i64, iter_finish = 0 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 37 : i64, segments = 2 : i64, sync_depends_on = [], work_cycles = 0 : i64}, {bottleneck = "vector", core = "VECTOR", cycles = 453 : i64, depends_on = [], id = 7 : i64, iter_cycles = 453 : i64, iter_finish = 453 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 7 : i64, segments = 1 : i64, sync_depends_on = [], work_cycles = 453 : i64}, {bottleneck = "scalar_cube", core = "MIXED", cycles = 0 : i64, depends_on = [], id = 16 : i64, iter_cycles = 0 : i64, iter_finish = 0 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 12 : i64, segments = 0 : i64, sync_depends_on = [], work_cycles = 0 : i64}, {bottleneck = "scalar_cube", core = "MIXED", cycles = 0 : i64, depends_on = [], id = 8 : i64, iter_cycles = 0 : i64, iter_finish = 0 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 3 : i64, segments = 1 : i64, sync_depends_on = [], work_cycles = 0 : i64}, {bottleneck = "vector", core = "VECTOR", cycles = 2034 : i64, depends_on = [4], id = 12 : i64, iter_cycles = 2034 : i64, iter_finish = 2988 : i64, iter_start = 954 : i64, iterations = 1 : i64, ops = 32 : i64, segments = 3 : i64, sync_depends_on = [4], work_cycles = 2832 : i64}, {bottleneck = "vector", core = "VECTOR", cycles = 433 : i64, depends_on = [6], id = 14 : i64, iter_cycles = 433 : i64, iter_finish = 4375 : i64, iter_start = 3942 : i64, iterations = 1 : i64, ops = 9 : i64, segments = 1 : i64, sync_depends_on = [6, 12], work_cycles = 433 : i64}, {bottleneck = "vector", core = "VECTOR", cycles = 569 : i64, depends_on = [], id = 10 : i64, iter_cycles = 569 : i64, iter_finish = 4944 : i64, iter_start = 4375 : i64, iterations = 1 : i64, ops = 9 : i64, segments = 1 : i64, sync_depends_on = [], work_cycles = 569 : i64}, {bottleneck = "cube", core = "CUBE", cycles = 0 : i64, depends_on = [], id = 1 : i64, iter_cycles = 0 : i64, iter_finish = 0 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 1 : i64, segments = 1 : i64, sync_depends_on = [], work_cycles = 0 : i64}, {bottleneck = "cube", core = "CUBE", cycles = 0 : i64, depends_on = [], id = 2 : i64, iter_cycles = 0 : i64, iter_finish = 0 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 2 : i64, segments = 1 : i64, sync_depends_on = [], work_cycles = 0 : i64}, {bottleneck = "cube", core = "CUBE", cycles = 954 : i64, depends_on = [], id = 4 : i64, iter_cycles = 954 : i64, iter_finish = 954 : i64, iter_start = 0 : i64, iterations = 1 : i64, ops = 11 : i64, segments = 2 : i64, sync_depends_on = [], work_cycles = 1238 : i64}, {bottleneck = "cube", core = "CUBE", cycles = 954 : i64, depends_on = [12], id = 6 : i64, iter_cycles = 954 : i64, iter_finish = 3942 : i64, iter_start = 2988 : i64, iterations = 1 : i64, ops = 15 : i64, segments = 3 : i64, sync_depends_on = [12], work_cycles = 1238 : i64}], ascend.cv_pipeline_cost_dynamic_loops = 2 : i64, ascend.cv_pipeline_cost_generic_ops = 0 : i64, ascend.cv_pipeline_cost_hardware = "Ascend custom (PLACEHOLDER: values inherited from 910B)", ascend.cv_pipeline_cost_loop_extension = 0 : i64, ascend.cv_pipeline_cost_pipeline_depth = 1 : i64, ascend.cv_pipeline_cost_pipeline_stages = 0 : i64, ascend.cv_pipeline_cost_recurrence = 1494 : i64, ascend.cv_pipeline_cost_resource = 2955 : i64, ascend.cv_pipeline_cost_roofline = 2955 : i64, ascend.cv_pipeline_cost_ub_bytes = 527360 : i64, ascend.cv_pipeline_cost_ub_capacity = 253952 : i64, ascend.cv_pipeline_cost_ub_copies = 1 : i64, ascend.cv_pipeline_cost_ub_in_flight = 527360 : i64, ascend.cv_pipeline_cost_ub_peak = 134144 : i64, ascend.cv_pipeline_cost_ub_peak_cube = 131072 : i64, ascend.cv_pipeline_cost_ub_peak_vector = 134144 : i64, ascend.cv_pipeline_cost_unknown_ops = 5 : i64, ascend.cv_pipeline_estimated_cycles = 2955 : i64, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.dynamic_plan = true, hivm.load_buffer_pool = true} {
  func.func @flex_attention_kernel(%arg0: memref<?xi8> loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg1: memref<?xi8> loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %Q: memref<?xbf16> {tt.tensor_kind = 0 : i32} loc("Q"(#loc)), %K: memref<?xbf16> {tt.tensor_kind = 0 : i32} loc("K"(#loc)), %V: memref<?xbf16> {tt.tensor_kind = 0 : i32} loc("V"(#loc)), %KV_NUM_BLKS: memref<?xi32> {tt.tensor_kind = 0 : i32} loc("KV_NUM_BLKS"(#loc)), %KV_IDX: memref<?xi32> {tt.tensor_kind = 0 : i32} loc("KV_IDX"(#loc)), %FULL_KV_NUM_BLKS: memref<?xi32> loc("FULL_KV_NUM_BLKS"(#loc)), %FULL_KV_IDX: memref<?xi32> loc("FULL_KV_IDX"(#loc)), %Q_TASK_IDS: memref<?xi32> loc("Q_TASK_IDS"(#loc)), %DENSE_MASK: memref<?xi8> loc("DENSE_MASK"(#loc)), %stride_mask_m: i32 loc("stride_mask_m"(#loc)), %PARTIAL_MASK_PACKED: memref<?xi8> {tt.tensor_kind = 0 : i32} loc("PARTIAL_MASK_PACKED"(#loc)), %PARTIAL_MASK_OFFSETS: memref<?xi32> {tt.tensor_kind = 0 : i32} loc("PARTIAL_MASK_OFFSETS"(#loc)), %stride_partial_p: i32 loc("stride_partial_p"(#loc)), %stride_partial_m: i32 loc("stride_partial_m"(#loc)), %OUT: memref<?xbf16> {tt.tensor_kind = 1 : i32} loc("OUT"(#loc)), %LSE: memref<?xf32> {tt.tensor_kind = 1 : i32} loc("LSE"(#loc)), %stride_qz: i32 loc("stride_qz"(#loc)), %stride_qh: i32 loc("stride_qh"(#loc)), %stride_qm: i32 loc("stride_qm"(#loc)), %stride_kz: i32 loc("stride_kz"(#loc)), %stride_kh: i32 loc("stride_kh"(#loc)), %stride_kn: i32 loc("stride_kn"(#loc)), %stride_vz: i32 loc("stride_vz"(#loc)), %stride_vh: i32 loc("stride_vh"(#loc)), %stride_vn: i32 loc("stride_vn"(#loc)), %stride_out_z: i32 loc("stride_out_z"(#loc)), %stride_out_h: i32 loc("stride_out_h"(#loc)), %stride_out_m: i32 loc("stride_out_m"(#loc)), %stride_lse_z: i32 loc("stride_lse_z"(#loc)), %stride_lse_h: i32 loc("stride_lse_h"(#loc)), %stride_kv_idx_m: i32 loc("stride_kv_idx_m"(#loc)), %SM_SCALE: f32 loc("SM_SCALE"(#loc)), %NUM_TASKS: i32 loc("NUM_TASKS"(#loc)), %NUM_Q_BLOCKS: i32 loc("NUM_Q_BLOCKS"(#loc)), %Q_HEAD: i32 loc("Q_HEAD"(#loc)), %Q_LEN: i32 loc("Q_LEN"(#loc)), %KV_LEN: i32 loc("KV_LEN"(#loc)), %GQA_SHARED_HEADS: i32 loc("GQA_SHARED_HEADS"(#loc)), %arg40: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg41: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg42: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg43: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg44: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0), %arg45: i32 loc("/data/k60128028/triton_cv/tests/flexAttn/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py":681:0)) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0xFF800000 : f32 loc(#loc1)
    %c128 = arith.constant 128 : index loc(#loc1)
    %cst_0 = arith.constant 0.000000e+00 : bf16 loc(#loc1)
    %c0 = arith.constant 0 : index loc(#loc1)
    %c128_i32 = arith.constant 128 : i32 loc(#loc1)
    %c1_i32 = arith.constant 1 : i32 loc(#loc1)
    %cst_1 = arith.constant 0.000000e+00 : f32 loc(#loc1)
    %c0_i8 = arith.constant 0 : i8 loc(#loc1)
    %cst_2 = arith.constant 1.000000e+00 : f32 loc(#loc1)
    %c0_i32 = arith.constant 0 : i32 loc(#loc1)
    %c127_i32 = arith.constant 127 : i32 loc(#loc1)
    %cst_3 = arith.constant dense<[8, 8, 16, 16]> : tensor<4xi64> loc(#loc1)
    %cst_4 = arith.constant dense<[128, 8, 16]> : tensor<3xi64> loc(#loc1)
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    %c0_i32_5 = arith.constant 0 : i32 loc(#loc1)
    %c24_i64 = arith.constant 24 : i64 loc(#loc1)
    %0 = hivm.hir.pointer_cast(%c24_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %0[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    %c1048_i64 = arith.constant 1048 : i64 loc(#loc1)
    %1 = hivm.hir.pointer_cast(%c1048_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %1[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    %c32_i64 = arith.constant 32 : i64 loc(#loc1)
    %2 = hivm.hir.pointer_cast(%c32_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %2[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    %c1056_i64 = arith.constant 1056 : i64 loc(#loc1)
    %3 = hivm.hir.pointer_cast(%c1056_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %3[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    %c40_i64 = arith.constant 40 : i64 loc(#loc1)
    %4 = hivm.hir.pointer_cast(%c40_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %4[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    %c48_i64 = arith.constant 48 : i64 loc(#loc1)
    %5 = hivm.hir.pointer_cast(%c48_i64) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    memref.store %c0_i32_5, %5[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc1)
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15 loc(#loc1)
    scope.scope : () -> () {
      %acc = arith.constant 1024 : i64 loc(#loc217)
      %acc_6 = hivm.hir.get_sub_block_idx -> i64 loc(#loc217)
      %acc_7 = arith.muli %acc_6, %acc : i64 loc(#loc217)
      %acc_8 = arith.constant 24 : i64 loc(#loc217)
      %acc_9 = arith.addi %acc_8, %acc_7 : i64 loc(#loc217)
      %acc_10 = hivm.hir.pointer_cast(%acc_9) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
      %acc_11 = arith.constant 32 : i64 loc(#loc217)
      %acc_12 = arith.addi %acc_11, %acc_7 : i64 loc(#loc217)
      %acc_13 = hivm.hir.pointer_cast(%acc_12) : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
      %m_ij = tensor.empty() : tensor<128xf32> loc(#loc210)
      %m_ij_14 = linalg.fill ins(%cst : f32) outs(%m_ij : tensor<128xf32>) -> tensor<128xf32> loc(#loc210)
      %qk = tensor.empty() : tensor<128x128xf32> loc(#loc133)
      %qk_15 = linalg.fill ins(%cst_1 : f32) outs(%qk : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc134)
      %qk_16 = tensor.empty() : tensor<128x128xi8> loc(#loc135)
      %qk_17 = linalg.fill ins(%c0_i8 : i8) outs(%qk_16 : tensor<128x128xi8>) -> tensor<128x128xi8> loc(#loc135)
      %qk_18 = linalg.fill ins(%cst : f32) outs(%qk : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc135)
      %l_i = linalg.fill ins(%cst_1 : f32) outs(%m_ij : tensor<128xf32>) -> tensor<128xf32> loc(#loc211)
      %l_i_19 = linalg.fill ins(%cst_2 : f32) outs(%m_ij : tensor<128xf32>) -> tensor<128xf32> loc(#loc137)
      %stride_out_m_20 = arith.index_cast %stride_out_m : i32 to index loc(#loc120)
      %stride_partial_m_21 = arith.index_cast %stride_partial_m : i32 to index loc(#loc106)
      %out_offset = arith.extsi %stride_out_z : i32 to i64 loc(#loc138)
      %out_offset_22 = arith.extsi %stride_out_h : i32 to i64 loc(#loc139)
      %lse_offset = arith.extsi %stride_lse_z : i32 to i64 loc(#loc140)
      %lse_offset_23 = arith.extsi %stride_lse_h : i32 to i64 loc(#loc141)
      %block_n_end = arith.addi %KV_LEN, %c127_i32 : i32 loc(#loc212)
      %block_n_end_24 = arith.divsi %block_n_end, %c128_i32 : i32 loc(#loc213)
      %block_n_end_25 = arith.maxsi %block_n_end_24, %c1_i32 : i32 loc(#loc143)
      %qk_26 = linalg.fill ins(%SM_SCALE : f32) outs(%qk : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc133)
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1 loc(#loc134)
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4 loc(#loc134)
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2 loc(#loc144)
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5 loc(#loc144)
      // ===== [stage2] цикла по задачам больше нет: буферы вынесены, все задачи ядра идут одним потоком элементов =====
      %pv = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc151)
      %alloc = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc1)
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc1)
      annotation.mark %pv {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc151)
      %qk_31 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc134)
      %alloc_32 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %alloc_32 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %qk_31 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc134)
      %pv_33 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc144)
      %alloc_34 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %alloc_34 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %pv_33 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc144)
      %acc_35 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_36 = memref.memory_space_cast %acc_35 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      %acc_37 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_38 = memref.memory_space_cast %acc_37 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      %acc_39 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_40 = memref.memory_space_cast %acc_39 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      %acc_41 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_42 = memref.memory_space_cast %acc_41 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      %acc_43 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_44 = memref.memory_space_cast %acc_43 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      %acc_45 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>> loc(#loc217)
      %acc_46 = memref.memory_space_cast %acc_45 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32> loc(#loc217)
      // [stage2] кольцо для m (финальный максимум задачи нужен для LSE, а softmax к этому моменту может уйти в следующую задачу)
      %mr0 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>>
      %mr0c = memref.memory_space_cast %mr0 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32>
      %mr1 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>>
      %mr1c = memref.memory_space_cast %mr1 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32>
      %mr2 = memref.alloc() : memref<128xf32, #hivm.address_space<ub>>
      %mr2c = memref.memory_space_cast %mr2 : memref<128xf32, #hivm.address_space<ub>> to memref<128xf32>
      // [stage2] начальные курсоры: оба стоят на первой задаче ядра; пустые задачи softmax-курсор пропускает, курсор обработки O пишет для них нулевой выход
      %vci_valid = arith.cmpi slt, %arg43, %NUM_TASKS : i32
      %vci_gn = scf.if %vci_valid -> (i32) {
        %vcix_qs = arith.remsi %arg43, %NUM_Q_BLOCKS : i32
        %vcix_qsi = arith.index_cast %vcix_qs : i32 to index
        %vcix_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%vcix_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %vcix_ld = memref.load %vcix_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %vcix_n = arith.minsi %vcix_ld, %block_n_end_25 : i32
        scf.yield %vcix_n : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      %acc_49:12 = scf.while (%acc_73 = %c0_i32, %m_ij_74 = %m_ij_14, %l_i_75 = %l_i, %qk_76 = %qk_15, %sm_t = %arg43, %sm_b = %c0_i32, %sm_n = %vci_gn, %cs_t = %arg43, %cs_b = %c0_i32, %cs_n = %vci_gn, %acc_77 = %c0_i32, %acc_78 = %c0_i32) : (i32, tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32, i32, i32, i32) -> (i32, tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32, i32, i32, i32) {
        %vw_c0 = arith.cmpi slt, %sm_t, %NUM_TASKS : i32
        %vw_c1 = arith.cmpi slt, %cs_t, %NUM_TASKS : i32
        %vw_c = arith.ori %vw_c0, %vw_c1 : i1
        scf.condition(%vw_c) %acc_73, %m_ij_74, %l_i_75, %qk_76, %sm_t, %sm_b, %sm_n, %cs_t, %cs_b, %cs_n, %acc_77, %acc_78 : i32, tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32, i32, i32, i32
      } do {
      ^bb0(%acc_73: i32, %m_ij_74: tensor<128xf32>, %l_i_75: tensor<128xf32>, %qk_76: tensor<128x128xf32>, %sm_t: i32, %sm_b: i32, %sm_n: i32, %cs_t: i32, %cs_b: i32, %cs_n: i32, %acc_77: i32, %acc_78: i32):
        // [stage2] softmax-курсор на пустой задаче -> шаг на следующую
        %vsk_v = arith.cmpi slt, %sm_t, %NUM_TASKS : i32
        %vsk_e = arith.cmpi eq, %sm_n, %c0_i32 : i32
        %vsk_do = arith.andi %vsk_v, %vsk_e : i1
        %vsk:3 = scf.if %vsk_do -> (i32, i32, i32) {
          %vsk_t0 = arith.addi %sm_t, %arg40 : i32
          %vskg_valid = arith.cmpi slt, %vsk_t0, %NUM_TASKS : i32
          %vskg_gn = scf.if %vskg_valid -> (i32) {
            %vskgx_qs = arith.remsi %vsk_t0, %NUM_Q_BLOCKS : i32
            %vskgx_qsi = arith.index_cast %vskgx_qs : i32 to index
            %vskgx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%vskgx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
            %vskgx_ld = memref.load %vskgx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
            %vskgx_n = arith.minsi %vskgx_ld, %block_n_end_25 : i32
            scf.yield %vskgx_n : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          scf.yield %vsk_t0, %c0_i32, %vskg_gn : i32, i32, i32
        } else {
          scf.yield %sm_t, %sm_b, %sm_n : i32, i32, i32
        }
        %acc_79 = arith.addi %acc_73, %c1_i32 : i32 loc(#loc217)
        %acc_80 = memref.load %4[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_80 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_81 = memref.load %acc_10[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_81 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_82 = memref.load %5[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_82 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_83 = memref.load %acc_13[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_83 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_84 = arith.constant true loc(#loc217)
        %acc_85 = arith.constant 0 : i32 loc(#loc217)
        %acc_86 = arith.constant 1 : i32 loc(#loc217)
        %acc_87 = arith.subi %acc_80, %acc_81 : i32 loc(#loc217)
        %acc_88 = arith.cmpi sgt, %acc_87, %acc_85 : i32 loc(#loc217)
        %acc_89 = arith.subi %acc_81, %acc_82 : i32 loc(#loc217)
        %acc_90 = arith.constant 2 : i32 loc(#loc217)
        %acc_91 = arith.cmpi slt, %acc_89, %acc_90 : i32 loc(#loc217)
        %acc_92 = arith.andi %acc_88, %acc_91 : i1 loc(#loc217)
        %acc_93 = arith.subi %acc_81, %acc_83 : i32 loc(#loc217)
        %acc_94 = arith.constant 2 : i32 loc(#loc217)
        %acc_95 = arith.cmpi sle, %acc_93, %acc_94 : i32 loc(#loc217)
        %acc_96 = arith.constant 3 : i32 loc(#loc217)
        %acc_97 = arith.cmpi slt, %acc_77, %acc_96 : i32 loc(#loc217)
        %acc_98 = arith.constant 3 : i32 loc(#loc217)
        %acc_99 = arith.cmpi slt, %acc_78, %acc_98 : i32 loc(#loc217)
        %acc_100 = arith.andi %acc_97, %acc_99 : i1 loc(#loc217)
        %acc_101a = arith.cmpi slt, %vsk#0, %NUM_TASKS : i32
        %acc_101b = arith.cmpi sgt, %vsk#2, %c0_i32 : i32
        %acc_101 = arith.andi %acc_101a, %acc_101b : i1
        %acc_102 = arith.andi %acc_92, %acc_95 : i1 loc(#loc217)
        %acc_103 = arith.andi %acc_102, %acc_100 : i1 loc(#loc217)
        %acc_104 = arith.andi %acc_103, %acc_101 : i1 loc(#loc217)
        %acc_105:6 = scf.if %acc_104 -> (tensor<128xf32>, i32, i32, i32, i32, i32) {
          // [stage2] слот S/P выбирается по глобальному номеру элемента (собственный счётчик softmax), а не по номеру блока в задаче
          %acc_119 = arith.divsi %acc_81, %c1_i32 : i32 loc(#loc217)
          %acc_120 = arith.constant 2 : i32 loc(#loc217)
          %acc_121 = arith.remsi %acc_119, %acc_120 : i32 loc(#loc217)
          %acc_122 = arith.constant 0 : i32 loc(#loc217)
          %acc_123 = arith.cmpi eq, %acc_121, %acc_122 : i32 loc(#loc217)
          scf.if %acc_123 {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 1 loc(#loc134)
          } else {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4 loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          %qk_124 = scf.if %acc_123 -> (tensor<128x128xf32>) {
            %qk_163 = memref.memory_space_cast %qk_31 : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32> loc(#loc134)
            %qk_164 = bufferization.to_tensor %qk_163 restrict writable : memref<128x128xf32> loc(#loc134)
            scf.yield %qk_164 : tensor<128x128xf32> loc(#loc134)
          } else {
            %qk_163 = memref.memory_space_cast %alloc_32 : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32> loc(#loc134)
            %qk_164 = bufferization.to_tensor %qk_163 restrict writable : memref<128x128xf32> loc(#loc134)
            scf.yield %qk_164 : tensor<128x128xf32> loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          %sm_qs = arith.remsi %vsk#0, %NUM_Q_BLOCKS : i32
          %sm_qsi = arith.index_cast %sm_qs : i32 to index
          %sm_pmo_rc = memref.reinterpret_cast %PARTIAL_MASK_OFFSETS to offset: [%sm_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %sm_pmo = memref.load %sm_pmo_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %partial_block_idx = arith.addi %sm_pmo, %vsk#1 : i32
          %ptrs = arith.muli %partial_block_idx, %stride_partial_p : i32 loc(#loc214)
          %ptrs_125 = arith.index_cast %ptrs : i32 to index loc(#loc215)
          %mask = memref.reinterpret_cast %PARTIAL_MASK_PACKED to offset: [%ptrs_125], sizes: [128, 128], strides: [%stride_partial_m_21, 1] : memref<?xi8> to memref<128x128xi8, strided<[?, 1], offset: ?>> loc(#loc216)
          %mask_126 = memref.alloc() : memref<128x128xi8> loc(#loc216)
          annotation.mark %mask_126 {hivm.multi_buffer = 2 : i32} : memref<128x128xi8> loc(#loc216)
          memref.copy %mask, %mask_126 {was_bool_to_int8 = true} : memref<128x128xi8, strided<[?, 1], offset: ?>> to memref<128x128xi8> loc(#loc216)
          %mask_127 = bufferization.to_tensor %mask_126 restrict writable {was_bool_to_int8 = true} : memref<128x128xi8> loc(#loc216)
          %qk_128 = arith.cmpi ne, %mask_127, %qk_17 : tensor<128x128xi8> loc(#loc135)
          %qk_129 = arith.mulf %qk_124, %qk_26 : tensor<128x128xf32> loc(#loc133)
          %qk_130 = arith.select %qk_128, %qk_129, %qk_18 : tensor<128x128xi1>, tensor<128x128xf32> loc(#loc135)
          %m_ij_131 = linalg.reduce ins(%qk_130 : tensor<128x128xf32>) outs(%m_ij_14 : tensor<128xf32>) dimensions = [1] 
            (%qk_163: f32 loc("qk"(#loc7)), %m_ij_164: f32 loc(callsite(#loc3 at #loc132))) {
              %m_ij_165 = arith.maximumf %qk_163, %m_ij_164 : f32 loc(#loc218)
              linalg.yield %m_ij_165 : f32 loc(#loc210)
            } loc(#loc210)
          // [stage2] на первом блоке задачи максимум начинается с -inf (раньше это делал сброс while на каждую задачу)
          %sm_first = arith.cmpi eq, %vsk#1, %c0_i32 : i32
          %sm_m_old = scf.if %sm_first -> (tensor<128xf32>) {
            scf.yield %m_ij_14 : tensor<128xf32>
          } else {
            scf.yield %m_ij_74 : tensor<128xf32>
          }
          %m_ij_132 = arith.maximumf %sm_m_old, %m_ij_131 : tensor<128xf32> loc(#loc156)
          %masked_out_rows = arith.cmpf oeq, %m_ij_132, %m_ij_14 : tensor<128xf32> loc(#loc157)
          %m_ij_masked = arith.select %masked_out_rows, %l_i, %m_ij_132 : tensor<128xi1>, tensor<128xf32> loc(#loc158)
          %p = linalg.broadcast ins(%m_ij_masked : tensor<128xf32>) outs(%qk : tensor<128x128xf32>) dimensions = [1]  loc(#loc159)
          %p_133 = arith.subf %qk_130, %p : tensor<128x128xf32> loc(#loc159)
          %p_134 = math.exp %p_133 : tensor<128x128xf32> loc(#loc160)
          %pv_135 = arith.truncf %p_134 : tensor<128x128xf32> to tensor<128x128xbf16> loc(#loc151)
          %alpha = arith.subf %sm_m_old, %m_ij_masked : tensor<128xf32> loc(#loc161)
          %alpha_136 = arith.constant 3 : i32 loc(#loc162)
          %alpha_137 = arith.remsi %acc_81, %alpha_136 : i32 loc(#loc162)
          %alpha_138 = arith.constant 1 : i32 loc(#loc162)
          %alpha_139 = arith.cmpi eq, %alpha_137, %alpha_138 : i32 loc(#loc162)
          %alpha_140 = arith.select %alpha_139, %acc_38, %acc_36 : memref<128xf32> loc(#loc162)
          %alpha_141 = arith.constant 2 : i32 loc(#loc162)
          %alpha_142 = arith.cmpi eq, %alpha_137, %alpha_141 : i32 loc(#loc162)
          %alpha_143 = arith.select %alpha_142, %acc_40, %alpha_140 : memref<128xf32> loc(#loc162)
          %alpha_144 = math.exp %alpha : tensor<128xf32> loc(#loc162)
          %l_i_145 = arith.constant 3 : i32 loc(#loc211)
          %l_i_146 = arith.remsi %acc_81, %l_i_145 : i32 loc(#loc211)
          %l_i_147 = arith.constant 1 : i32 loc(#loc211)
          %l_i_148 = arith.cmpi eq, %l_i_146, %l_i_147 : i32 loc(#loc211)
          %l_i_149 = arith.select %l_i_148, %acc_44, %acc_42 : memref<128xf32> loc(#loc211)
          %l_i_150 = arith.constant 2 : i32 loc(#loc211)
          %l_i_151 = arith.cmpi eq, %l_i_146, %l_i_150 : i32 loc(#loc211)
          %l_i_152 = arith.select %l_i_151, %acc_46, %l_i_149 : memref<128xf32> loc(#loc211)
          %l_i_153 = linalg.reduce ins(%p_134 : tensor<128x128xf32>) outs(%l_i : tensor<128xf32>) dimensions = [1] 
            (%p_163: f32 loc("p"(#loc38)), %l_i_164: f32 loc(callsite(#loc8 at #loc136))) {
              %l_i_165 = arith.addf %p_163, %l_i_164 : f32 loc(#loc219)
              linalg.yield %l_i_165 : f32 loc(#loc211)
            } loc(#loc211)
          %pv_154 = tensor.reshape %pv_135(%cst_4) : (tensor<128x128xbf16>, tensor<3xi64>) -> tensor<128x8x16xbf16> loc(#loc151)
          %pv_155 = tensor.empty() : tensor<8x128x16xbf16> loc(#loc151)
          %pv_156 = linalg.transpose ins(%pv_154 : tensor<128x8x16xbf16>) outs(%pv_155 : tensor<8x128x16xbf16>) permutation = [1, 0, 2]  loc(#loc151)
          %pv_157 = tensor.reshape %pv_156(%cst_3) : (tensor<8x128x16xbf16>, tensor<4xi64>) -> tensor<8x8x16x16xbf16> loc(#loc151)
          scf.if %acc_123 {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0 loc(#loc151)
          } else {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 3 loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          scf.if %acc_123 {
            hivm.hir.copy ins(%pv_157 : tensor<8x8x16x16xbf16>) outs(%pv : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) loc(#loc151)
          } else {
            hivm.hir.copy ins(%pv_157 : tensor<8x8x16x16xbf16>) outs(%alloc : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          scf.if %acc_123 {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0 loc(#loc151)
          } else {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 3 loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          scf.if %acc_123 {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1 loc(#loc134)
          } else {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4 loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          bufferization.materialize_in_destination %alpha_144 in restrict writable %alpha_143 : (tensor<128xf32>, memref<128xf32>) -> () loc(#loc162)
          bufferization.materialize_in_destination %l_i_153 in restrict writable %l_i_152 : (tensor<128xf32>, memref<128xf32>) -> () loc(#loc211)
          // [stage2] m этого элемента -> кольцо m (тот же индекс, что у alpha)
          %mr_s1 = arith.select %alpha_139, %mr1c, %mr0c : memref<128xf32>
          %mr_s = arith.select %alpha_142, %mr2c, %mr_s1 : memref<128xf32>
          bufferization.materialize_in_destination %m_ij_132 in restrict writable %mr_s : (tensor<128xf32>, memref<128xf32>) -> ()
          %acc_158 = arith.addi %acc_81, %acc_86 : i32 loc(#loc217)
          memref.store %acc_158, %acc_10[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
          %acc_159 = arith.constant 1 : i32 loc(#loc217)
          %acc_160 = arith.addi %acc_77, %acc_159 : i32 loc(#loc217)
          %acc_161 = arith.addi %acc_78, %acc_159 : i32 loc(#loc217)
          %vsa_b1 = arith.addi %vsk#1, %c1_i32 : i32
          %vsa_more = arith.cmpi slt, %vsa_b1, %vsk#2 : i32
          %vsa_r:3 = scf.if %vsa_more -> (i32, i32, i32) {
            scf.yield %vsk#0, %vsa_b1, %vsk#2 : i32, i32, i32
          } else {
            %vsa_t0 = arith.addi %vsk#0, %arg40 : i32
            %vsag_valid = arith.cmpi slt, %vsa_t0, %NUM_TASKS : i32
            %vsag_gn = scf.if %vsag_valid -> (i32) {
              %vsagx_qs = arith.remsi %vsa_t0, %NUM_Q_BLOCKS : i32
              %vsagx_qsi = arith.index_cast %vsagx_qs : i32 to index
              %vsagx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%vsagx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
              %vsagx_ld = memref.load %vsagx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
              %vsagx_n = arith.minsi %vsagx_ld, %block_n_end_25 : i32
              scf.yield %vsagx_n : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            scf.yield %vsa_t0, %c0_i32, %vsag_gn : i32, i32, i32
          }
          scf.yield %m_ij_132, %acc_160, %acc_161, %vsa_r#0, %vsa_r#1, %vsa_r#2 : tensor<128xf32>, i32, i32, i32, i32, i32
        } else {
          scf.yield %m_ij_74, %acc_77, %acc_78, %vsk#0, %vsk#1, %vsk#2 : tensor<128xf32>, i32, i32, i32, i32, i32
        } {hivm.matmul_limited_in_cube, ssbuffer.if = 12 : i32}
        %acc_106 = arith.constant true loc(#loc217)
        %acc_107 = arith.constant 0 : i32 loc(#loc217)
        %acc_108 = arith.constant 1 : i32 loc(#loc217)
        %acc_109 = arith.subi %acc_82, %acc_83 : i32 loc(#loc217)
        %acc_110 = arith.cmpi sgt, %acc_109, %acc_107 : i32 loc(#loc217)
        %acc_111 = arith.constant 0 : i32 loc(#loc217)
        %acc_112 = arith.cmpi sgt, %acc_105#1, %acc_111 : i32 loc(#loc217)
        %acc_113 = arith.cmpi sgt, %acc_105#2, %acc_111 : i32 loc(#loc217)
        %acc_114 = arith.andi %acc_112, %acc_113 : i1 loc(#loc217)
        %acc_115a = arith.cmpi slt, %cs_t, %NUM_TASKS : i32
        %acc_115b = arith.cmpi sgt, %cs_n, %c0_i32 : i32
        %acc_115 = arith.andi %acc_115a, %acc_115b : i1
        %acc_116 = arith.andi %acc_110, %acc_114 : i1 loc(#loc217)
        %acc_117 = arith.andi %acc_116, %acc_115 : i1 loc(#loc217)
        %acc_118:7 = scf.if %acc_117 -> (tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32) {
          %acc_119 = arith.divsi %acc_83, %c1_i32 : i32 loc(#loc217)
          %acc_120 = arith.constant 2 : i32 loc(#loc217)
          %acc_121 = arith.remsi %acc_119, %acc_120 : i32 loc(#loc217)
          %acc_122 = arith.constant 0 : i32 loc(#loc217)
          %acc_123 = arith.cmpi eq, %acc_121, %acc_122 : i32 loc(#loc217)
          %pv_124 = arith.constant 3 : i32 loc(#loc144)
          %pv_125 = arith.remsi %acc_83, %pv_124 : i32 loc(#loc144)
          %pv_126 = arith.constant 0 : i32 loc(#loc144)
          %pv_127 = arith.cmpi eq, %pv_125, %pv_126 : i32 loc(#loc144)
          %pv_128 = scf.if %pv_127 -> (tensor<128xf32>) {
            %pv_145 = bufferization.to_tensor %acc_42 restrict writable : memref<128xf32> loc(#loc144)
            scf.yield %pv_145 : tensor<128xf32> loc(#loc144)
          } else {
            %pv_145 = arith.constant 1 : i32 loc(#loc144)
            %pv_146 = arith.cmpi eq, %pv_125, %pv_145 : i32 loc(#loc144)
            %pv_147 = scf.if %pv_146 -> (tensor<128xf32>) {
              %pv_148 = bufferization.to_tensor %acc_44 restrict writable : memref<128xf32> loc(#loc144)
              scf.yield %pv_148 : tensor<128xf32> loc(#loc144)
            } else {
              %pv_148 = bufferization.to_tensor %acc_46 restrict writable : memref<128xf32> loc(#loc144)
              scf.yield %pv_148 : tensor<128xf32> loc(#loc144)
            } loc(#loc144)
            scf.yield %pv_147 : tensor<128xf32> loc(#loc144)
          } loc(#loc144)
          %pv_129 = arith.constant 3 : i32 loc(#loc144)
          %pv_130 = arith.remsi %acc_83, %pv_129 : i32 loc(#loc144)
          %pv_131 = arith.constant 0 : i32 loc(#loc144)
          %pv_132 = arith.cmpi eq, %pv_130, %pv_131 : i32 loc(#loc144)
          %pv_133 = scf.if %pv_132 -> (tensor<128xf32>) {
            %pv_145 = bufferization.to_tensor %acc_36 restrict writable : memref<128xf32> loc(#loc144)
            scf.yield %pv_145 : tensor<128xf32> loc(#loc144)
          } else {
            %pv_145 = arith.constant 1 : i32 loc(#loc144)
            %pv_146 = arith.cmpi eq, %pv_130, %pv_145 : i32 loc(#loc144)
            %pv_147 = scf.if %pv_146 -> (tensor<128xf32>) {
              %pv_148 = bufferization.to_tensor %acc_38 restrict writable : memref<128xf32> loc(#loc144)
              scf.yield %pv_148 : tensor<128xf32> loc(#loc144)
            } else {
              %pv_148 = bufferization.to_tensor %acc_40 restrict writable : memref<128xf32> loc(#loc144)
              scf.yield %pv_148 : tensor<128xf32> loc(#loc144)
            } loc(#loc144)
            scf.yield %pv_147 : tensor<128xf32> loc(#loc144)
          } loc(#loc144)
          scf.if %acc_123 {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2 loc(#loc144)
          } else {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 5 loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          %pv_134 = scf.if %acc_123 -> (tensor<128x128xf32>) {
            %pv_145 = memref.memory_space_cast %pv_33 : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32> loc(#loc144)
            %pv_146 = bufferization.to_tensor %pv_145 restrict writable : memref<128x128xf32> loc(#loc144)
            scf.yield %pv_146 : tensor<128x128xf32> loc(#loc144)
          } else {
            %pv_145 = memref.memory_space_cast %alloc_34 : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32> loc(#loc144)
            %pv_146 = bufferization.to_tensor %pv_145 restrict writable : memref<128x128xf32> loc(#loc144)
            scf.yield %pv_146 : tensor<128x128xf32> loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          %l_i_135 = arith.mulf %l_i_75, %pv_133 : tensor<128xf32> loc(#loc163)
          %l_i_136 = arith.addf %l_i_135, %pv_128 : tensor<128xf32> loc(#loc164)
          %acc_137 = linalg.broadcast ins(%pv_133 : tensor<128xf32>) outs(%qk : tensor<128x128xf32>) dimensions = [1]  loc(#loc165)
          %acc_138 = arith.mulf %qk_76, %acc_137 : tensor<128x128xf32> loc(#loc165)
          %pv_139 = arith.addf %pv_134, %acc_138 : tensor<128x128xf32> loc(#loc144)
          // [stage2] последний блок задачи -> эпилог (OUT, LSE) прямо здесь, до освобождения слота O
          %ce_b1 = arith.addi %cs_b, %c1_i32 : i32
          %ce_last = arith.cmpi eq, %ce_b1, %cs_n : i32
          scf.if %ce_last {
            %cmr_i1 = arith.cmpi eq, %pv_125, %c1_i32 : i32
            %cmr = scf.if %pv_127 -> (tensor<128xf32>) {
              %cmr_0 = bufferization.to_tensor %mr0c restrict writable : memref<128xf32>
              scf.yield %cmr_0 : tensor<128xf32>
            } else {
              %cmr_12 = scf.if %cmr_i1 -> (tensor<128xf32>) {
                %cmr_1 = bufferization.to_tensor %mr1c restrict writable : memref<128xf32>
                scf.yield %cmr_1 : tensor<128xf32>
              } else {
                %cmr_2 = bufferization.to_tensor %mr2c restrict writable : memref<128xf32>
                scf.yield %cmr_2 : tensor<128xf32>
              }
              scf.yield %cmr_12 : tensor<128xf32>
            }
            %ce_qs = arith.remsi %cs_t, %NUM_Q_BLOCKS : i32
            %ce_oz = arith.divsi %cs_t, %NUM_Q_BLOCKS : i32
            %ce_z = arith.divsi %ce_oz, %Q_HEAD : i32
            %ce_h = arith.remsi %ce_oz, %Q_HEAD : i32
            %ce_z64 = arith.extsi %ce_z : i32 to i64
            %ce_h64 = arith.extsi %ce_h : i32 to i64
            %ce_oo0 = arith.muli %ce_z64, %out_offset : i64
            %ce_oo1 = arith.muli %ce_h64, %out_offset_22 : i64
            %ce_oo = arith.addi %ce_oo0, %ce_oo1 : i64
            %ce_lo0 = arith.muli %ce_z64, %lse_offset : i64
            %ce_lo1 = arith.muli %ce_h64, %lse_offset_23 : i64
            %ce_lo = arith.addi %ce_lo0, %ce_lo1 : i64
            %ce_optr = arith.index_cast %ce_oo : i64 to index
            %ce_lptr = arith.index_cast %ce_lo : i64 to index
            %ce_m0 = arith.muli %ce_qs, %c128_i32 : i32
            %ce_m = arith.index_cast %ce_m0 : i32 to index
            %ce_qe = arith.addi %ce_m, %c128 : index
            %ce_qlen = arith.index_cast %Q_LEN : i32 to index
            %ce_qhi = arith.maxsi %ce_m, %ce_qlen : index
            %ce_qlim = arith.minsi %ce_qe, %ce_qhi : index
            %ce_rows = arith.subi %ce_qlim, %ce_m : index
            %ce_o6 = arith.muli %ce_m, %stride_out_m_20 : index
            %ce_o7 = arith.addi %ce_optr, %ce_o6 : index
            %ce_orc = memref.reinterpret_cast %OUT to offset: [%ce_o7], sizes: [128, 128], strides: [%stride_out_m_20, 1] : memref<?xbf16> to memref<128x128xbf16, strided<[?, 1], offset: ?>>
            %ce_r8 = arith.minsi %ce_rows, %c128 : index
            %ce_r9 = arith.maxsi %ce_r8, %c0 : index
            %ce_osv = memref.subview %ce_orc[0, 0] [%ce_r9, 128] [1, 1] : memref<128x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[?, 1], offset: ?>>
            %ce_l10 = arith.addi %ce_lptr, %ce_m : index
            %ce_lrc = memref.reinterpret_cast %LSE to offset: [%ce_l10], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
            %ce_lsv = memref.subview %ce_lrc[0] [%ce_rows] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
            %ce_lz = arith.cmpf oeq, %l_i_136, %l_i : tensor<128xf32>
            %ce_ls = arith.select %ce_lz, %l_i_19, %l_i_136 : tensor<128xi1>, tensor<128xf32>
            %ce_rcp = arith.divf %l_i_19, %ce_ls : tensor<128xf32>
            %ce_rcpb = linalg.broadcast ins(%ce_rcp : tensor<128xf32>) outs(%qk : tensor<128x128xf32>) dimensions = [1]
            %ce_of = arith.mulf %pv_139, %ce_rcpb : tensor<128x128xf32>
            %ce_ob = arith.truncf %ce_of : tensor<128x128xf32> to tensor<128x128xbf16>
            %ce_os = tensor.extract_slice %ce_ob[0, 0] [%ce_r9, 128] [1, 1] : tensor<128x128xbf16> to tensor<?x128xbf16>
            %ce_lg = math.log %ce_ls : tensor<128xf32>
            %ce_lse = arith.addf %cmr, %ce_lg : tensor<128xf32>
            %ce_lses = tensor.extract_slice %ce_lse[0] [%ce_rows] [1] : tensor<128xf32> to tensor<?xf32>
            bufferization.materialize_in_destination %ce_os in writable %ce_osv : (tensor<?x128xbf16>, memref<?x128xbf16, strided<[?, 1], offset: ?>>) -> ()
            bufferization.materialize_in_destination %ce_lses in writable %ce_lsv : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
          }
          scf.if %acc_123 {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2 loc(#loc144)
          } else {
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5 loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          %acc_140 = arith.addi %acc_83, %acc_108 : i32 loc(#loc217)
          memref.store %acc_140, %acc_13[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
          %acc_141 = arith.constant 1 : i32 loc(#loc217)
          %acc_142 = arith.subi %acc_105#1, %acc_141 : i32 loc(#loc217)
          %acc_143 = arith.subi %acc_105#2, %acc_141 : i32 loc(#loc217)
          %vca_b1 = arith.addi %cs_b, %c1_i32 : i32
          %vca_more = arith.cmpi slt, %vca_b1, %cs_n : i32
          %vca_r:3 = scf.if %vca_more -> (i32, i32, i32) {
            scf.yield %cs_t, %vca_b1, %cs_n : i32, i32, i32
          } else {
            %vca_t0 = arith.addi %cs_t, %arg40 : i32
            %vcag_valid = arith.cmpi slt, %vca_t0, %NUM_TASKS : i32
            %vcag_gn = scf.if %vcag_valid -> (i32) {
              %vcagx_qs = arith.remsi %vca_t0, %NUM_Q_BLOCKS : i32
              %vcagx_qsi = arith.index_cast %vcagx_qs : i32 to index
              %vcagx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%vcagx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
              %vcagx_ld = memref.load %vcagx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
              %vcagx_n = arith.minsi %vcagx_ld, %block_n_end_25 : i32
              scf.yield %vcagx_n : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            scf.yield %vca_t0, %c0_i32, %vcag_gn : i32, i32, i32
          }
          scf.yield %l_i_136, %pv_139, %acc_142, %acc_143, %vca_r#0, %vca_r#1, %vca_r#2 : tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32
        } else {
          scf.yield %l_i_75, %qk_76, %acc_105#1, %acc_105#2, %cs_t, %cs_b, %cs_n : tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32
        } {hivm.matmul_limited_in_cube, ssbuffer.if = 14 : i32}
        // [stage2] пустая задача (0 KV-блоков): OUT = 0, LSE = -inf, как в исходнике; межъядерной синхронизации не участвует
        %es_v = arith.cmpi slt, %acc_118#4, %NUM_TASKS : i32
        %es_e = arith.cmpi eq, %acc_118#6, %c0_i32 : i32
        %es_do = arith.andi %es_v, %es_e : i1
        %es_r:3 = scf.if %es_do -> (i32, i32, i32) {
          %ee_qs = arith.remsi %acc_118#4, %NUM_Q_BLOCKS : i32
          %ee_oz = arith.divsi %acc_118#4, %NUM_Q_BLOCKS : i32
          %ee_z = arith.divsi %ee_oz, %Q_HEAD : i32
          %ee_h = arith.remsi %ee_oz, %Q_HEAD : i32
          %ee_z64 = arith.extsi %ee_z : i32 to i64
          %ee_h64 = arith.extsi %ee_h : i32 to i64
          %ee_oo0 = arith.muli %ee_z64, %out_offset : i64
          %ee_oo1 = arith.muli %ee_h64, %out_offset_22 : i64
          %ee_oo = arith.addi %ee_oo0, %ee_oo1 : i64
          %ee_lo0 = arith.muli %ee_z64, %lse_offset : i64
          %ee_lo1 = arith.muli %ee_h64, %lse_offset_23 : i64
          %ee_lo = arith.addi %ee_lo0, %ee_lo1 : i64
          %ee_optr = arith.index_cast %ee_oo : i64 to index
          %ee_lptr = arith.index_cast %ee_lo : i64 to index
          %ee_m0 = arith.muli %ee_qs, %c128_i32 : i32
          %ee_m = arith.index_cast %ee_m0 : i32 to index
          %ee_qe = arith.addi %ee_m, %c128 : index
          %ee_qlen = arith.index_cast %Q_LEN : i32 to index
          %ee_qhi = arith.maxsi %ee_m, %ee_qlen : index
          %ee_qlim = arith.minsi %ee_qe, %ee_qhi : index
          %ee_rows = arith.subi %ee_qlim, %ee_m : index
          %ee_o6 = arith.muli %ee_m, %stride_out_m_20 : index
          %ee_o7 = arith.addi %ee_optr, %ee_o6 : index
          %ee_orc = memref.reinterpret_cast %OUT to offset: [%ee_o7], sizes: [128, 128], strides: [%stride_out_m_20, 1] : memref<?xbf16> to memref<128x128xbf16, strided<[?, 1], offset: ?>>
          %ee_r8 = arith.minsi %ee_rows, %c128 : index
          %ee_r9 = arith.maxsi %ee_r8, %c0 : index
          %ee_osv = memref.subview %ee_orc[0, 0] [%ee_r9, 128] [1, 1] : memref<128x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[?, 1], offset: ?>>
          %ee_l10 = arith.addi %ee_lptr, %ee_m : index
          %ee_lrc = memref.reinterpret_cast %LSE to offset: [%ee_l10], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
          %ee_lsv = memref.subview %ee_lrc[0] [%ee_rows] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
          %ee_of = linalg.broadcast ins(%l_i : tensor<128xf32>) outs(%qk : tensor<128x128xf32>) dimensions = [1]
          %ee_ob = arith.truncf %ee_of : tensor<128x128xf32> to tensor<128x128xbf16>
          %ee_os = tensor.extract_slice %ee_ob[0, 0] [%ee_r9, 128] [1, 1] : tensor<128x128xbf16> to tensor<?x128xbf16>
          %ee_lses = tensor.extract_slice %m_ij_14[0] [%ee_rows] [1] : tensor<128xf32> to tensor<?xf32>
          bufferization.materialize_in_destination %ee_os in writable %ee_osv : (tensor<?x128xbf16>, memref<?x128xbf16, strided<[?, 1], offset: ?>>) -> ()
          bufferization.materialize_in_destination %ee_lses in writable %ee_lsv : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
          %es_t0 = arith.addi %acc_118#4, %arg40 : i32
          %esg_valid = arith.cmpi slt, %es_t0, %NUM_TASKS : i32
          %esg_gn = scf.if %esg_valid -> (i32) {
            %esgx_qs = arith.remsi %es_t0, %NUM_Q_BLOCKS : i32
            %esgx_qsi = arith.index_cast %esgx_qs : i32 to index
            %esgx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%esgx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
            %esgx_ld = memref.load %esgx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
            %esgx_n = arith.minsi %esgx_ld, %block_n_end_25 : i32
            scf.yield %esgx_n : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          scf.yield %es_t0, %c0_i32, %esg_gn : i32, i32, i32
        } else {
          scf.yield %acc_118#4, %acc_118#5, %acc_118#6 : i32, i32, i32
        }
        scf.yield %acc_79, %acc_105#0, %acc_118#0, %acc_118#1, %acc_105#3, %acc_105#4, %acc_105#5, %es_r#0, %es_r#1, %es_r#2, %acc_118#2, %acc_118#3 : i32, tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, i32, i32, i32, i32, i32, i32, i32, i32
      }
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0 loc(#loc151)
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 3 loc(#loc151)
      scope.return loc(#loc1)
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<VECTOR>} loc(#loc1)
    scope.scope : () -> () {
      %qk = tensor.empty() : tensor<128x128xf32> loc(#loc133)
      %qk_6 = linalg.fill ins(%cst_1 : f32) outs(%qk : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc134)
      %stride_vn_7 = arith.index_cast %stride_vn : i32 to index loc(#loc117)
      %stride_kn_8 = arith.index_cast %stride_kn : i32 to index loc(#loc114)
      %stride_qm_9 = arith.index_cast %stride_qm : i32 to index loc(#loc111)
      %q_offset = arith.extsi %stride_qz : i32 to i64 loc(#loc181)
      %q_offset_10 = arith.extsi %stride_qh : i32 to i64 loc(#loc182)
      %k_offset = arith.extsi %stride_kz : i32 to i64 loc(#loc183)
      %k_offset_11 = arith.extsi %stride_kh : i32 to i64 loc(#loc184)
      %v_offset = arith.extsi %stride_vz : i32 to i64 loc(#loc185)
      %v_offset_12 = arith.extsi %stride_vh : i32 to i64 loc(#loc186)
      %block_n_end = arith.addi %KV_LEN, %c127_i32 : i32 loc(#loc212)
      %block_n_end_13 = arith.divsi %block_n_end, %c128_i32 : i32 loc(#loc213)
      %block_n_end_14 = arith.maxsi %block_n_end_13, %c1_i32 : i32 loc(#loc143)
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0 loc(#loc151)
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 3 loc(#loc151)
      // ===== [stage2] цикла по задачам больше нет: буферы вынесены, QK и PV идут одним потоком элементов =====
      %pv = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc151)
      %alloc = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc1)
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc1)
      annotation.mark %pv {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> loc(#loc151)
      %qk_44 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc134)
      %alloc_45 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %alloc_45 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %qk_44 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc134)
      %pv_46 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc144)
      %alloc_47 = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %alloc_47 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc1)
      annotation.mark %pv_46 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<128x128xf32, #hivm.address_space<ub>> loc(#loc144)
      %cci_valid = arith.cmpi slt, %arg43, %NUM_TASKS : i32
      %cci_gn = scf.if %cci_valid -> (i32) {
        %ccix_qs = arith.remsi %arg43, %NUM_Q_BLOCKS : i32
        %ccix_qsi = arith.index_cast %ccix_qs : i32 to index
        %ccix_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%ccix_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %ccix_ld = memref.load %ccix_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %ccix_n = arith.minsi %ccix_ld, %block_n_end_14 : i32
        scf.yield %ccix_n : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      %acc:7 = scf.while (%acc_48 = %c0_i32, %qk_t = %arg43, %qk_b = %c0_i32, %qk_n = %cci_gn, %pv_t = %arg43, %pv_b = %c0_i32, %pv_n = %cci_gn) : (i32, i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32, i32, i32, i32) {
        %cw_c0 = arith.cmpi slt, %qk_t, %NUM_TASKS : i32
        %cw_c1 = arith.cmpi slt, %pv_t, %NUM_TASKS : i32
        %cw_c = arith.ori %cw_c0, %cw_c1 : i1
        scf.condition(%cw_c) %acc_48, %qk_t, %qk_b, %qk_n, %pv_t, %pv_b, %pv_n : i32, i32, i32, i32, i32, i32, i32
      } do {
      ^bb0(%acc_48: i32, %qk_t: i32, %qk_b: i32, %qk_n: i32, %pv_t: i32, %pv_b: i32, %pv_n: i32):
        // [stage2] курсоры на пустых задачах -> шаг на следующую
        %cqk_v = arith.cmpi slt, %qk_t, %NUM_TASKS : i32
        %cqk_e = arith.cmpi eq, %qk_n, %c0_i32 : i32
        %cqk_do = arith.andi %cqk_v, %cqk_e : i1
        %cqk:3 = scf.if %cqk_do -> (i32, i32, i32) {
          %cqk_t0 = arith.addi %qk_t, %arg40 : i32
          %cqkg_valid = arith.cmpi slt, %cqk_t0, %NUM_TASKS : i32
          %cqkg_gn = scf.if %cqkg_valid -> (i32) {
            %cqkgx_qs = arith.remsi %cqk_t0, %NUM_Q_BLOCKS : i32
            %cqkgx_qsi = arith.index_cast %cqkgx_qs : i32 to index
            %cqkgx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%cqkgx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
            %cqkgx_ld = memref.load %cqkgx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
            %cqkgx_n = arith.minsi %cqkgx_ld, %block_n_end_14 : i32
            scf.yield %cqkgx_n : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          scf.yield %cqk_t0, %c0_i32, %cqkg_gn : i32, i32, i32
        } else {
          scf.yield %qk_t, %qk_b, %qk_n : i32, i32, i32
        }
        %cpk_v = arith.cmpi slt, %pv_t, %NUM_TASKS : i32
        %cpk_e = arith.cmpi eq, %pv_n, %c0_i32 : i32
        %cpk_do = arith.andi %cpk_v, %cpk_e : i1
        %cpk:3 = scf.if %cpk_do -> (i32, i32, i32) {
          %cpk_t0 = arith.addi %pv_t, %arg40 : i32
          %cpkg_valid = arith.cmpi slt, %cpk_t0, %NUM_TASKS : i32
          %cpkg_gn = scf.if %cpkg_valid -> (i32) {
            %cpkgx_qs = arith.remsi %cpk_t0, %NUM_Q_BLOCKS : i32
            %cpkgx_qsi = arith.index_cast %cpkgx_qs : i32 to index
            %cpkgx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%cpkgx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
            %cpkgx_ld = memref.load %cpkgx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
            %cpkgx_n = arith.minsi %cpkgx_ld, %block_n_end_14 : i32
            scf.yield %cpkgx_n : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          scf.yield %cpk_t0, %c0_i32, %cpkg_gn : i32, i32, i32
        } else {
          scf.yield %pv_t, %pv_b, %pv_n : i32, i32, i32
        }
        %acc_49 = arith.addi %acc_48, %c1_i32 : i32 loc(#loc217)
        %acc_50 = memref.load %4[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_50 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_51 = memref.load %0[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_51 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_52 = memref.load %1[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_52 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_53 = memref.load %5[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_53 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_54 = memref.load %2[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_54 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_55 = memref.load %3[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
        annotation.mark %acc_55 {memref_ext.volatile} : i32 loc(#loc217)
        %acc_56 = arith.constant true loc(#loc217)
        %acc_57 = arith.constant 0 : i32 loc(#loc217)
        %acc_58 = arith.constant 1 : i32 loc(#loc217)
        %acc_59 = arith.subi %acc_50, %acc_51 : i32 loc(#loc217)
        %acc_60 = arith.constant 2 : i32 loc(#loc217)
        %acc_61 = arith.cmpi slt, %acc_59, %acc_60 : i32 loc(#loc217)
        %acc_62 = arith.subi %acc_50, %acc_52 : i32 loc(#loc217)
        %acc_63 = arith.constant 2 : i32 loc(#loc217)
        %acc_64 = arith.cmpi slt, %acc_62, %acc_63 : i32 loc(#loc217)
        %acc_65 = arith.andi %acc_61, %acc_64 : i1 loc(#loc217)
        %acc_66 = arith.subi %acc_50, %acc_53 : i32 loc(#loc217)
        %acc_67 = arith.constant 2 : i32 loc(#loc217)
        %acc_68 = arith.cmpi sle, %acc_66, %acc_67 : i32 loc(#loc217)
        %acc_69a = arith.cmpi slt, %cqk#0, %NUM_TASKS : i32
        %acc_69b = arith.cmpi sgt, %cqk#2, %c0_i32 : i32
        %acc_69 = arith.andi %acc_69a, %acc_69b : i1
        %acc_70 = arith.andi %acc_65, %acc_68 : i1 loc(#loc217)
        %acc_71 = arith.andi %acc_70, %acc_69 : i1 loc(#loc217)
        %acc_72:3 = scf.if %acc_71 -> (i32, i32, i32) {
          // [stage2] слот S по глобальному номеру элемента (счётчик QK), а не по номеру блока в задаче
          %acc_101 = arith.divsi %acc_50, %c1_i32 : i32 loc(#loc217)
          %acc_102 = arith.constant 2 : i32 loc(#loc217)
          %acc_103 = arith.remsi %acc_101, %acc_102 : i32 loc(#loc217)
          %acc_104 = arith.constant 0 : i32 loc(#loc217)
          %acc_105 = arith.cmpi eq, %acc_103, %acc_104 : i32 loc(#loc217)
          // [stage2] разбор задачи и загрузка Q — теперь в стадии (Q грузится на каждый блок; при 1 блоке на задачу это то же самое)
          %q_start = arith.remsi %cqk#0, %NUM_Q_BLOCKS : i32 loc(#loc145)
          %off_z = arith.divsi %cqk#0, %NUM_Q_BLOCKS : i32 loc(#loc166)
          %off_z_15 = arith.divsi %off_z, %Q_HEAD : i32 loc(#loc167)
          %off_hq = arith.remsi %off_z, %Q_HEAD : i32 loc(#loc168)
          %off_hkv = arith.divsi %off_hq, %GQA_SHARED_HEADS : i32 loc(#loc187)
          %off_z_16 = arith.extsi %off_z_15 : i32 to i64 loc(#loc169)
          %off_hq_17 = arith.extsi %off_hq : i32 to i64 loc(#loc170)
          %off_hkv_18 = arith.extsi %off_hkv : i32 to i64 loc(#loc188)
          %q_offset_19 = arith.muli %off_z_16, %q_offset : i64 loc(#loc181)
          %q_offset_20 = arith.muli %off_hq_17, %q_offset_10 : i64 loc(#loc182)
          %q_offset_21 = arith.addi %q_offset_19, %q_offset_20 : i64 loc(#loc189)
          %k_offset_22 = arith.muli %off_z_16, %k_offset : i64 loc(#loc183)
          %k_offset_23 = arith.muli %off_hkv_18, %k_offset_11 : i64 loc(#loc184)
          %k_offset_24 = arith.addi %k_offset_22, %k_offset_23 : i64 loc(#loc190)
          %v_offset_25 = arith.muli %off_z_16, %v_offset : i64 loc(#loc185)
          %v_offset_26 = arith.muli %off_hkv_18, %v_offset_12 : i64 loc(#loc186)
          %v_offset_27 = arith.addi %v_offset_25, %v_offset_26 : i64 loc(#loc191)
          %Q_ptr = arith.index_cast %q_offset_21 : i64 to index loc(#loc192)
          %K_ptr = arith.index_cast %k_offset_24 : i64 to index loc(#loc193)
          %V_ptr = arith.index_cast %v_offset_27 : i64 to index loc(#loc194)
          %offs_m = arith.muli %q_start, %c128_i32 : i32 loc(#loc175)
          %offs_m_28 = arith.index_cast %offs_m : i32 to index loc(#loc175)
          %q = arith.muli %offs_m_28, %stride_qm_9 : index loc(#loc195)
          %q_29 = arith.addi %Q_ptr, %q : index loc(#loc196)
          %q_30 = memref.reinterpret_cast %Q to offset: [%q_29], sizes: [128, 128], strides: [%stride_qm_9, 1] : memref<?xbf16> to memref<128x128xbf16, strided<[?, 1], offset: ?>> loc(#loc196)
          %q_31 = memref.alloc() : memref<128x128xbf16> loc(#loc176)
          %q_32 = arith.addi %offs_m_28, %c128 : index loc(#loc176)
          %Q_LEN_33 = arith.index_cast %Q_LEN : i32 to index loc(#loc128)
          %q_34 = arith.maxsi %offs_m_28, %Q_LEN_33 : index loc(#loc176)
          %q_35 = arith.minsi %q_32, %q_34 : index loc(#loc176)
          %q_36 = arith.subi %q_35, %offs_m_28 : index loc(#loc176)
          %q_37 = arith.cmpi slt, %q_36, %c128 : index loc(#loc176)
          scf.if %q_37 {
            linalg.fill ins(%cst_0 : bf16) outs(%q_31 : memref<128x128xbf16>) loc(#loc176)
          } {hivm.unlikely_condition} loc(#loc176)
          %q_38 = memref.subview %q_30[0, 0] [%q_36, 128] [1, 1] : memref<128x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[?, 1], offset: ?>> loc(#loc176)
          %q_39 = memref.subview %q_31[0, 0] [%q_36, 128] [1, 1] : memref<128x128xbf16> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc176)
          memref.copy %q_38, %q_39 : memref<?x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc176)
          %q_40 = bufferization.to_tensor %q_31 restrict writable : memref<128x128xbf16> loc(#loc176)
          %sparse_kv_idx_offset = arith.muli %q_start, %stride_kv_idx_m : i32 loc(#loc197)
          %kv_indices = arith.index_cast %sparse_kv_idx_offset : i32 to index loc(#loc198)
          %kv_block = arith.index_cast %cqk#1 : i32 to index loc(#loc199)
          %kv_block_106 = arith.addi %kv_indices, %kv_block : index loc(#loc199)
          %kv_block_107 = memref.reinterpret_cast %KV_IDX to offset: [%kv_block_106], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>> loc(#loc199)
          %kv_block_108 = memref.load %kv_block_107[%c0] : memref<1xi32, strided<[1], offset: ?>> loc(#loc200)
          %kv_start = arith.muli %kv_block_108, %c128_i32 : i32 loc(#loc201)
          %kv_start_109 = arith.index_cast %kv_start : i32 to index loc(#loc201)
          %k = arith.muli %kv_start_109, %stride_kn_8 : index loc(#loc202)
          %k_110 = arith.addi %K_ptr, %k : index loc(#loc203)
          %k_111 = memref.reinterpret_cast %K to offset: [%k_110], sizes: [128, 128], strides: [%stride_kn_8, 1] : memref<?xbf16> to memref<128x128xbf16, strided<[?, 1], offset: ?>> loc(#loc203)
          %k_112 = memref.alloc() : memref<128x128xbf16> loc(#loc204)
          %k_113 = arith.addi %kv_start_109, %c128 : index loc(#loc204)
          %KV_LEN_114 = arith.index_cast %KV_LEN : i32 to index loc(#loc129)
          %k_115 = arith.maxsi %kv_start_109, %KV_LEN_114 : index loc(#loc204)
          %k_116 = arith.minsi %k_113, %k_115 : index loc(#loc204)
          %k_117 = arith.subi %k_116, %kv_start_109 : index loc(#loc204)
          %k_118 = arith.cmpi slt, %k_117, %c128 : index loc(#loc204)
          scf.if %k_118 {
            linalg.fill ins(%cst_0 : bf16) outs(%k_112 : memref<128x128xbf16>) loc(#loc204)
          } {hivm.unlikely_condition} loc(#loc204)
          %k_119 = memref.subview %k_111[0, 0] [%k_117, 128] [1, 1] : memref<128x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[?, 1], offset: ?>> loc(#loc204)
          %k_120 = memref.subview %k_112[0, 0] [%k_117, 128] [1, 1] : memref<128x128xbf16> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc204)
          memref.copy %k_119, %k_120 : memref<?x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc204)
          %k_121 = bufferization.to_tensor %k_112 restrict writable : memref<128x128xbf16> loc(#loc204)
          %k_122 = tensor.empty() : tensor<128x128xbf16> loc(#loc205)
          %k_123 = linalg.transpose ins(%k_121 : tensor<128x128xbf16>) outs(%k_122 : tensor<128x128xbf16>) permutation = [1, 0]  loc(#loc205)
          %qk_124 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%q_40, %k_123 : tensor<128x128xbf16>, tensor<128x128xbf16>) outs(%qk_6 : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc134)
          scf.if %acc_105 {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 1 loc(#loc134)
          } else {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4 loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          scf.if %acc_105 {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%qk_124 : tensor<128x128xf32>) outs(%qk_44 : memref<128x128xf32, #hivm.address_space<ub>>) loc(#loc134)
          } else {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%qk_124 : tensor<128x128xf32>) outs(%alloc_45 : memref<128x128xf32, #hivm.address_space<ub>>) loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          scf.if %acc_105 {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 1 loc(#loc134)
          } else {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 4 loc(#loc134)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc134)
          %acc_125 = arith.addi %acc_50, %acc_58 : i32 loc(#loc217)
          memref.store %acc_125, %4[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
          %cqa_b1 = arith.addi %cqk#1, %c1_i32 : i32
          %cqa_more = arith.cmpi slt, %cqa_b1, %cqk#2 : i32
          %cqa_r:3 = scf.if %cqa_more -> (i32, i32, i32) {
            scf.yield %cqk#0, %cqa_b1, %cqk#2 : i32, i32, i32
          } else {
            %cqa_t0 = arith.addi %cqk#0, %arg40 : i32
            %cqag_valid = arith.cmpi slt, %cqa_t0, %NUM_TASKS : i32
            %cqag_gn = scf.if %cqag_valid -> (i32) {
              %cqagx_qs = arith.remsi %cqa_t0, %NUM_Q_BLOCKS : i32
              %cqagx_qsi = arith.index_cast %cqagx_qs : i32 to index
              %cqagx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%cqagx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
              %cqagx_ld = memref.load %cqagx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
              %cqagx_n = arith.minsi %cqagx_ld, %block_n_end_14 : i32
              scf.yield %cqagx_n : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            scf.yield %cqa_t0, %c0_i32, %cqag_gn : i32, i32, i32
          }
          scf.yield %cqa_r#0, %cqa_r#1, %cqa_r#2 : i32, i32, i32
        } else {
          scf.yield %cqk#0, %cqk#1, %cqk#2 : i32, i32, i32
        } {hivm.matmul_limited_in_cube, ssbuffer.if = 4 : i32}
        %acc_73 = arith.constant true loc(#loc217)
        %acc_74 = arith.constant 0 : i32 loc(#loc217)
        %acc_75 = arith.constant 1 : i32 loc(#loc217)
        %acc_76 = arith.subi %acc_53, %acc_54 : i32 loc(#loc217)
        %acc_77 = arith.constant 2 : i32 loc(#loc217)
        %acc_78 = arith.cmpi slt, %acc_76, %acc_77 : i32 loc(#loc217)
        %acc_79 = arith.subi %acc_53, %acc_55 : i32 loc(#loc217)
        %acc_80 = arith.constant 2 : i32 loc(#loc217)
        %acc_81 = arith.cmpi slt, %acc_79, %acc_80 : i32 loc(#loc217)
        %acc_82 = arith.andi %acc_78, %acc_81 : i1 loc(#loc217)
        %acc_83 = arith.subi %acc_51, %acc_53 : i32 loc(#loc217)
        %acc_84 = arith.cmpi sgt, %acc_83, %acc_74 : i32 loc(#loc217)
        %acc_85 = arith.andi %acc_82, %acc_84 : i1 loc(#loc217)
        %acc_86 = arith.subi %acc_52, %acc_53 : i32 loc(#loc217)
        %acc_87 = arith.cmpi sgt, %acc_86, %acc_74 : i32 loc(#loc217)
        %acc_88 = arith.andi %acc_85, %acc_87 : i1 loc(#loc217)
        %acc_89 = arith.cmpi eq, %acc_51, %acc_52 : i32 loc(#loc217)
        %acc_90 = arith.andi %acc_88, %acc_89 : i1 loc(#loc217)
        // [stage2] прогрев: QK закончил весь поток ИЛИ всего выдано >= 2 QK (раньше — в пределах задачи)
        %acc_91 = arith.cmpi sge, %cqk#0, %NUM_TASKS : i32
        %acc_92 = arith.constant 2 : i32 loc(#loc217)
        %acc_93 = arith.muli %c1_i32, %acc_92 : i32 loc(#loc217)
        %acc_94 = arith.addi %c0_i32, %acc_93 : i32 loc(#loc217)
        %acc_95 = arith.cmpi sge, %acc_50, %acc_94 : i32 loc(#loc217)
        %acc_96 = arith.ori %acc_91, %acc_95 : i1 loc(#loc217)
        %acc_97a = arith.cmpi slt, %cpk#0, %NUM_TASKS : i32
        %acc_97b = arith.cmpi sgt, %cpk#2, %c0_i32 : i32
        %acc_97 = arith.andi %acc_97a, %acc_97b : i1
        %acc_98 = arith.andi %acc_90, %acc_96 : i1 loc(#loc217)
        %acc_99 = arith.andi %acc_98, %acc_97 : i1 loc(#loc217)
        %acc_100:3 = scf.if %acc_99 -> (i32, i32, i32) {
          // [stage2] слоты P/O по глобальному номеру элемента (счётчик PV)
          %acc_101 = arith.divsi %acc_53, %c1_i32 : i32 loc(#loc217)
          %acc_102 = arith.constant 2 : i32 loc(#loc217)
          %acc_103 = arith.remsi %acc_101, %acc_102 : i32 loc(#loc217)
          %acc_104 = arith.constant 0 : i32 loc(#loc217)
          %acc_105 = arith.cmpi eq, %acc_103, %acc_104 : i32 loc(#loc217)
          // [stage2] разбор задачи PV-курсора: нужны V_ptr и kv_indices
          %q_start = arith.remsi %cpk#0, %NUM_Q_BLOCKS : i32
          %off_z = arith.divsi %cpk#0, %NUM_Q_BLOCKS : i32
          %off_z_15 = arith.divsi %off_z, %Q_HEAD : i32
          %off_hq = arith.remsi %off_z, %Q_HEAD : i32
          %off_hkv = arith.divsi %off_hq, %GQA_SHARED_HEADS : i32
          %off_z_16 = arith.extsi %off_z_15 : i32 to i64
          %off_hkv_18 = arith.extsi %off_hkv : i32 to i64
          %v_offset_25 = arith.muli %off_z_16, %v_offset : i64
          %v_offset_26 = arith.muli %off_hkv_18, %v_offset_12 : i64
          %v_offset_27 = arith.addi %v_offset_25, %v_offset_26 : i64
          %V_ptr = arith.index_cast %v_offset_27 : i64 to index
          %sparse_kv_idx_offset = arith.muli %q_start, %stride_kv_idx_m : i32
          %kv_indices = arith.index_cast %sparse_kv_idx_offset : i32 to index
          %kv_block = arith.index_cast %cpk#1 : i32 to index loc(#loc199)
          %kv_block_106 = arith.addi %kv_indices, %kv_block : index loc(#loc199)
          %kv_block_107 = memref.reinterpret_cast %KV_IDX to offset: [%kv_block_106], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>> loc(#loc199)
          %kv_block_108 = memref.load %kv_block_107[%c0] : memref<1xi32, strided<[1], offset: ?>> loc(#loc200)
          %kv_start = arith.muli %kv_block_108, %c128_i32 : i32 loc(#loc201)
          %kv_start_109 = arith.index_cast %kv_start : i32 to index loc(#loc201)
          %k = arith.addi %kv_start_109, %c128 : index loc(#loc204)
          %KV_LEN_110 = arith.index_cast %KV_LEN : i32 to index loc(#loc129)
          %k_111 = arith.maxsi %kv_start_109, %KV_LEN_110 : index loc(#loc204)
          %k_112 = arith.minsi %k, %k_111 : index loc(#loc204)
          %k_113 = arith.subi %k_112, %kv_start_109 : index loc(#loc204)
          %k_114 = arith.cmpi slt, %k_113, %c128 : index loc(#loc204)
          %v = arith.muli %kv_start_109, %stride_vn_7 : index loc(#loc206)
          %v_115 = arith.addi %V_ptr, %v : index loc(#loc207)
          %v_116 = memref.reinterpret_cast %V to offset: [%v_115], sizes: [128, 128], strides: [%stride_vn_7, 1] : memref<?xbf16> to memref<128x128xbf16, strided<[?, 1], offset: ?>> loc(#loc207)
          %v_117 = memref.alloc() : memref<128x128xbf16> loc(#loc208)
          scf.if %k_114 {
            linalg.fill ins(%cst_0 : bf16) outs(%v_117 : memref<128x128xbf16>) loc(#loc208)
          } {hivm.unlikely_condition} loc(#loc208)
          %v_118 = memref.subview %v_116[0, 0] [%k_113, 128] [1, 1] : memref<128x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[?, 1], offset: ?>> loc(#loc208)
          %v_119 = memref.subview %v_117[0, 0] [%k_113, 128] [1, 1] : memref<128x128xbf16> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc208)
          memref.copy %v_118, %v_119 : memref<?x128xbf16, strided<[?, 1], offset: ?>> to memref<?x128xbf16, strided<[128, 1]>> loc(#loc208)
          %v_120 = bufferization.to_tensor %v_117 restrict writable : memref<128x128xbf16> loc(#loc208)
          %pv_121 = tensor.empty() : tensor<128x128xf32> loc(#loc144)
          %pv_122 = linalg.fill ins(%cst_1 : f32) outs(%pv_121 : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc144)
          scf.if %acc_105 {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0 loc(#loc151)
          } else {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 3 loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          %pv_123 = scf.if %acc_105 -> (tensor<128x128xbf16>) {
            %pv_127 = hivm.hir.convert_layout %pv output_shape [128, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<128x128xbf16, #hivm.address_space<cbuf>> loc(#loc151)
            %pv_128 = memref.memory_space_cast %pv_127 : memref<128x128xbf16, #hivm.address_space<cbuf>> to memref<128x128xbf16> loc(#loc151)
            %pv_129 = bufferization.to_tensor %pv_128 restrict writable : memref<128x128xbf16> loc(#loc151)
            scf.yield %pv_129 : tensor<128x128xbf16> loc(#loc151)
          } else {
            %pv_127 = hivm.hir.convert_layout %alloc output_shape [128, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<128x128xbf16, #hivm.address_space<cbuf>> loc(#loc151)
            %pv_128 = memref.memory_space_cast %pv_127 : memref<128x128xbf16, #hivm.address_space<cbuf>> to memref<128x128xbf16> loc(#loc151)
            %pv_129 = bufferization.to_tensor %pv_128 restrict writable : memref<128x128xbf16> loc(#loc151)
            scf.yield %pv_129 : tensor<128x128xbf16> loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          %pv_124 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%pv_123, %v_120 : tensor<128x128xbf16>, tensor<128x128xbf16>) outs(%pv_122 : tensor<128x128xf32>) -> tensor<128x128xf32> loc(#loc144)
          scf.if %acc_105 {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2 loc(#loc144)
          } else {
            hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5 loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          scf.if %acc_105 {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%pv_124 : tensor<128x128xf32>) outs(%pv_46 : memref<128x128xf32, #hivm.address_space<ub>>) loc(#loc144)
          } else {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%pv_124 : tensor<128x128xf32>) outs(%alloc_47 : memref<128x128xf32, #hivm.address_space<ub>>) loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          scf.if %acc_105 {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2 loc(#loc144)
          } else {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 5 loc(#loc144)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc144)
          scf.if %acc_105 {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0 loc(#loc151)
          } else {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 3 loc(#loc151)
          } {ssbuffer.cross_buffer = 1 : i32} loc(#loc151)
          %acc_125 = arith.addi %acc_53, %acc_75 : i32 loc(#loc217)
          memref.store %acc_125, %5[] : memref<i32, #hivm.address_space<ssbuf>> loc(#loc217)
          %cpa_b1 = arith.addi %cpk#1, %c1_i32 : i32
          %cpa_more = arith.cmpi slt, %cpa_b1, %cpk#2 : i32
          %cpa_r:3 = scf.if %cpa_more -> (i32, i32, i32) {
            scf.yield %cpk#0, %cpa_b1, %cpk#2 : i32, i32, i32
          } else {
            %cpa_t0 = arith.addi %cpk#0, %arg40 : i32
            %cpag_valid = arith.cmpi slt, %cpa_t0, %NUM_TASKS : i32
            %cpag_gn = scf.if %cpag_valid -> (i32) {
              %cpagx_qs = arith.remsi %cpa_t0, %NUM_Q_BLOCKS : i32
              %cpagx_qsi = arith.index_cast %cpagx_qs : i32 to index
              %cpagx_rc = memref.reinterpret_cast %KV_NUM_BLKS to offset: [%cpagx_qsi], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
              %cpagx_ld = memref.load %cpagx_rc[%c0] : memref<1xi32, strided<[1], offset: ?>>
              %cpagx_n = arith.minsi %cpagx_ld, %block_n_end_14 : i32
              scf.yield %cpagx_n : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            scf.yield %cpa_t0, %c0_i32, %cpag_gn : i32, i32, i32
          }
          scf.yield %cpa_r#0, %cpa_r#1, %cpa_r#2 : i32, i32, i32
        } else {
          scf.yield %cpk#0, %cpk#1, %cpk#2 : i32, i32, i32
        } {hivm.matmul_limited_in_cube, ssbuffer.if = 6 : i32}
        scf.yield %acc_49, %acc_72#0, %acc_72#1, %acc_72#2, %acc_100#0, %acc_100#1, %acc_100#2 : i32, i32, i32, i32, i32, i32, i32
      }
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2 loc(#loc144)
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5 loc(#loc144)
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 1 loc(#loc134)
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4 loc(#loc134)
      scope.return loc(#loc1)
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>} loc(#loc1)
    return loc(#loc)
  } loc(#loc)
} loc(#loc)