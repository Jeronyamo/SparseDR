
add_library(sparse_dr_lib STATIC)
target_sources(sparse_dr_lib PRIVATE
    benchmark.cpp
    common.cpp
    SparseDR_forward_device.cpp
    SparseDR_forward.cpp
    SparseDR_inverse_device.cpp
    SparseDR_inverse.cpp
    SparseDR_optim.cpp
)
target_compile_definitions(sparse_dr_lib PUBLIC SPARSE_DR_ENABLED)
target_link_libraries(sparse_dr_lib PUBLIC MultiRenderer sdf_core)

if (SPARSE_DR_QUANTIZE_GRAD)
    target_compile_definitions(sparse_dr_lib PUBLIC SPARSE_DR_QUANTIZE_GRAD=1)
endif()

if(USE_VULKAN)
    target_sources(sparse_dr_lib PRIVATE
        SparseDR_glsl.cpp
        SparseDR_glsl_ds.cpp
        SparseDR_glsl_init.cpp
        SparseDR_glsl_manual.cpp)
endif()

add_executable(sparse_dr)
target_sources(sparse_dr PRIVATE main.cpp)
target_link_libraries(sparse_dr PRIVATE sparse_dr_lib)
