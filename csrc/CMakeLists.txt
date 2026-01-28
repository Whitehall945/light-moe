# Collect CUDA sources
set(KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/fused_gate_topk.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/permute.cu
)

# Python extension module
pybind11_add_module(_C
    ${CMAKE_CURRENT_SOURCE_DIR}/bindings/bindings.cpp
    ${KERNEL_SOURCES}
)

target_link_libraries(_C PRIVATE
    CUDA::cudart
)

target_include_directories(_C PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Install target
install(TARGETS _C DESTINATION light_moe)
