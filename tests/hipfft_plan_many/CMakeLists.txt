add_executable(hipfft_plan_many hipfft_plan_many.cpp)

target_include_directories(hipfft_plan_many PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(hipfft_plan_many PRIVATE hipfft)

add_test(NAME hipfft_plan_many COMMAND hipfft_plan_many)
