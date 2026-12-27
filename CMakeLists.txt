cmake_minimum_required(VERSION 3.24)

project(S2D LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Native Ninja cannot resolve Cygwin's /usr/... system-header paths in -MD
# depfiles. -MMD keeps project and dependency headers while omitting those paths.
set(CMAKE_DEPFILE_FLAGS_CXX "-MMD -MT <DEP_TARGET> -MF <DEP_FILE>")

get_filename_component(_s2d_default_rk4 "${CMAKE_CURRENT_SOURCE_DIR}/../RK4" ABSOLUTE)
set(S2D_RK4_DIR "${_s2d_default_rk4}" CACHE PATH "Path to the RK4 dependency sources")

# Replace the old default in existing build directories.
if(S2D_RK4_DIR STREQUAL "C:/Users/user/Desktop/RK4"
   AND EXISTS "${_s2d_default_rk4}/DFM.cpp")
    set(S2D_RK4_DIR "${_s2d_default_rk4}" CACHE PATH
        "Path to the RK4 dependency sources" FORCE)
endif()
set(S2D_EIGEN_DIR "C:/eigen-5.0.0" CACHE PATH "Path to Eigen headers")
set(S2D_SPECTRA_DIR "C:/spectra-1.2.0/include" CACHE PATH "Path to Spectra headers")
set(S2D_BOOST_DIR "C:/local/boost_1_89_0" CACHE PATH "Path to Boost headers")

add_executable(S2D_gpp
    Main.cpp
    Richardson.cpp
    S2D.cpp
    WKB2D.cpp
    SparseMatrix.cpp
    SpectraMatrix.cpp
    "${S2D_RK4_DIR}/BE.cpp"
    "${S2D_RK4_DIR}/beta.cpp"
    "${S2D_RK4_DIR}/DFM.cpp"
    "${S2D_RK4_DIR}/MassParameter.cpp"
    "${S2D_RK4_DIR}/pile.cpp"
)

target_include_directories(S2D_gpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${S2D_RK4_DIR}"
    "${S2D_EIGEN_DIR}"
    "${S2D_SPECTRA_DIR}"
    "${S2D_BOOST_DIR}"
)

target_compile_options(S2D_gpp PRIVATE -O2 -fopenmp)
target_link_options(S2D_gpp PRIVATE -fopenmp)

# Main reads data and writes results using paths relative to the project root.
set_target_properties(S2D_gpp PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
