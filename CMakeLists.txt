cmake_minimum_required(VERSION 3.20)
project(PID_FDTD LANGUAGES CXX)

add_executable(fdtd src/fdtd.cpp)
set_target_properties(fdtd PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

file(GENERATE OUTPUT "$<TARGET_FILE_DIR:fdtd>/fdtd-build.txt"
     CONTENT "Компилятор: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\nСборка: $<CONFIG>\n")

enable_testing()
add_test(NAME fdtd_stencil COMMAND fdtd --self-test)
