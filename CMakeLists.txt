cmake_minimum_required(VERSION 3.20)
project(zephei C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ZEPHEI_WARNING_FLAGS -Wall -Wextra -Wpedantic)
set(ZEPHEI_CPU_FLAGS -march=native -mavx2 -mfma)
add_compile_options(${ZEPHEI_WARNING_FLAGS} ${ZEPHEI_CPU_FLAGS})

find_package(Threads REQUIRED)

file(GLOB ZEPHEI_SOURCES CONFIGURE_DEPENDS src/*.c)
add_executable(zephei ${ZEPHEI_SOURCES})
target_include_directories(zephei PRIVATE src)
target_link_libraries(zephei PRIVATE Threads::Threads)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(zephei PRIVATE -fno-math-errno -fno-trapping-math)
endif()
