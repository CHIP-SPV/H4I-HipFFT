add_executable(hipfft_readback hipfft_readback.cpp)

target_include_directories(hipfft_readback PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(hipfft_readback PRIVATE hipfft)

add_test(NAME hipfft_readback COMMAND hipfft_readback)
