# SPDX-License-Identifier: GPL-2.0-or-later
# Modular NVN host backends (SnapRYU physical Switch 1 / Switch 2 separation):
#   - snapryu_nvn_sw1.dll (built from modules/nvn_sw1/dm — Switch 1 NVN1 isolated backend)
#   - snapryu_nvn_sw2.dll (built from modules/nvn_sw2/dm — Switch 2 NVN2 isolated backend)
#   - nvn_host (STATIC loader/dispatch shim linked into SnapRYU.exe)

set(NVN_SW1_DM "${PROJECT_SOURCE_DIR}/../modules/nvn_sw1/dm" CACHE PATH "Switch 1 NVN1 host module dm folder")
set(NVN_SW2_DM "${PROJECT_SOURCE_DIR}/../modules/nvn_sw2/dm" CACHE PATH "Switch 2 NVN2 host module dm folder")
set(NVN_HOST_GAME "01004A4010FEA000" CACHE STRING "Game profile header seed (dm/games/<id>/game.tsv; Bayonetta 3)")

get_filename_component(NVN_SW1_DM "${NVN_SW1_DM}" ABSOLUTE)
get_filename_component(NVN_SW2_DM "${NVN_SW2_DM}" ABSOLUTE)

if (NOT EXISTS "${NVN_SW1_DM}/gfx/nvn/hle_nvn.c")
    message(FATAL_ERROR "Switch 1 NVN module missing: ${NVN_SW1_DM}/gfx/nvn/hle_nvn.c")
endif()
if (NOT EXISTS "${NVN_SW2_DM}/gfx/nvn/hle_nvn.c")
    message(FATAL_ERROR "Switch 2 NVN module missing: ${NVN_SW2_DM}/gfx/nvn/hle_nvn.c")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
enable_language(C ASM)

if (NOT CMAKE_DLLTOOL)
    get_filename_component(_nvn_cc_bin "${CMAKE_C_COMPILER}" DIRECTORY)
    find_program(CMAKE_DLLTOOL NAMES llvm-dlltool dlltool HINTS "${_nvn_cc_bin}" REQUIRED)
endif()

# Clear SnapRYU directory-wide C++/warning definitions so both C host DLLs compile with exact build.py CFLAGS.
set_directory_properties(PROPERTIES COMPILE_DEFINITIONS "" COMPILE_OPTIONS "")

set(EXE_CALLBACKS_DEF "${CMAKE_CURRENT_SOURCE_DIR}/snapryu_exe_callbacks.def")
set(EXE_CALLBACKS_IMPLIB "${CMAKE_CURRENT_BINARY_DIR}/libsnapryu_exe_callbacks.dll.a")
add_custom_command(
    OUTPUT "${EXE_CALLBACKS_IMPLIB}"
    COMMAND "${CMAKE_DLLTOOL}" -m arm64 -d "${EXE_CALLBACKS_DEF}" -l "${EXE_CALLBACKS_IMPLIB}"
    DEPENDS "${EXE_CALLBACKS_DEF}"
    VERBATIM)
add_custom_target(snapryu_exe_callbacks_implib DEPENDS "${EXE_CALLBACKS_IMPLIB}")

set(NVN_HOST_C_REL
    gfx/nvn/hle_nvn.c gfx/nvn/nvn_dirty.c gfx/nvn/nvn_tex.c gfx/nvn/nvn_capture.c
    gfx/tex/nvn_deswizzle.c gfx/tex/nvn_fmt_mtl.c
    windows/gfx_vk_core.c windows/gfx_vk_exec.c windows/gfx_vk_present.c windows/gfx_vk_shader.c windows/gfx_vk_tex.c windows/gfx_vk_win_glue.c
    windows/nvn_memory_observe.c windows/nvn_memory_content.c windows/nvn_memory_transfer.c
    windows/compat/darwin_compat.c windows/compat/sha256.c windows/compat/sections.c windows/compat/dirent_win.c
    snapryu/nvnh_rt.c snapryu/nvnh_policy.c snapryu/nvnh_posix.c)

function(add_snapryu_nvn_backend_dll target_name dm_dir def_file)
    set(extra_sources ${ARGN})
    set(gen_dir "${CMAKE_CURRENT_BINARY_DIR}/gen_${target_name}")
    file(MAKE_DIRECTORY "${gen_dir}/${NVN_HOST_GAME}")

    add_custom_command(
        OUTPUT "${gen_dir}/${NVN_HOST_GAME}/game_profile.h"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${gen_dir}/${NVN_HOST_GAME}"
        COMMAND "${Python3_EXECUTABLE}" -B "${dm_dir}/games/game.py" header "${NVN_HOST_GAME}" "${gen_dir}/${NVN_HOST_GAME}/game_profile.h"
        DEPENDS "${dm_dir}/games/game.py" "${dm_dir}/games/${NVN_HOST_GAME}/game.tsv"
        VERBATIM)

    set(asm_outs)
    foreach(s gfx/nvn/nvn_entry.S gfx/nvn/nvn_thunks.S)
        get_filename_component(stem "${s}" NAME_WE)
        set(out "${gen_dir}/${stem}.coff.S")
        add_custom_command(
            OUTPUT "${out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${gen_dir}"
            COMMAND "${Python3_EXECUTABLE}" -B "${dm_dir}/windows/tools/darwin2coff.py" "${dm_dir}/${s}" "${out}"
            DEPENDS "${dm_dir}/${s}" "${dm_dir}/windows/tools/darwin2coff.py"
            VERBATIM)
        list(APPEND asm_outs "${out}")
    endforeach()

    set(c_sources ${NVN_HOST_C_REL})
    list(TRANSFORM c_sources PREPEND "${dm_dir}/")

    add_library(${target_name} SHARED
        ${c_sources}
        ${asm_outs}
        "${dm_dir}/snapryu/nvnh_memory_guard.cpp"
        ${extra_sources}
        "${gen_dir}/${NVN_HOST_GAME}/game_profile.h")

    add_dependencies(${target_name} snapryu_exe_callbacks_implib)

    set_target_properties(${target_name} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${target_name}"
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin"
        C_STANDARD 11
        C_EXTENSIONS ON)

    target_include_directories(${target_name} PRIVATE
        "$<$<COMPILE_LANGUAGE:C>:${dm_dir}/windows/compat/include>"
        "${dm_dir}/snapryu"
        "${dm_dir}/host"
        "${dm_dir}/gfx/nvn"
        "${dm_dir}/gfx/tex"
        "${dm_dir}/gfx/nvn/include"
        "${dm_dir}/third_party/vulkan-headers/include"
        "${gen_dir}/${NVN_HOST_GAME}"
        "${dm_dir}/windows"
        "${dm_dir}/windows/vkgen"
        "${PROJECT_SOURCE_DIR}/src")

    target_compile_definitions(${target_name} PRIVATE _GNU_SOURCE _UCRT _FILE_OFFSET_BITS=64 DM_WINDOWS=1)

    set_source_files_properties(${c_sources} PROPERTIES COMPILE_OPTIONS
        "-include;${dm_dir}/snapryu/nvnh_rename.h;-include;${dm_dir}/windows/compat/include/darwin_compat.h;-O2;-fblocks;-fno-omit-frame-pointer;-fno-strict-aliasing;-Wall;-Wno-unused-function;-Wno-unused-variable;-Wno-unused-but-set-variable;-Wno-format;-Wno-deprecated-declarations;-Wno-gnu-folding-constant;-Werror=implicit-function-declaration;-Werror=return-type;-Werror=incompatible-pointer-types;-Werror=int-conversion")

    set_property(SOURCE "${dm_dir}/windows/gfx_vk_present.c" APPEND PROPERTY COMPILE_OPTIONS
        -include "${dm_dir}/snapryu/nvnh_memory_guard.h")

    target_link_options(${target_name} PRIVATE
        "${def_file}"
        "-Wl,-u,__imp_snapryu_host_map_gen")
    set_property(TARGET ${target_name} APPEND PROPERTY LINK_DEPENDS
        "${def_file}"
        "${EXE_CALLBACKS_IMPLIB}")
    target_link_libraries(${target_name} PRIVATE
        "${EXE_CALLBACKS_IMPLIB}"
        Threads::Threads bcrypt winmm psapi advapi32 user32 gdi32 ole32 ntdll kernel32)
endfunction()

add_snapryu_nvn_backend_dll(
    snapryu_nvn_sw1
    "${NVN_SW1_DM}"
    "${CMAKE_CURRENT_SOURCE_DIR}/nvn_sw1_exports.def")

add_snapryu_nvn_backend_dll(
    snapryu_nvn_sw2
    "${NVN_SW2_DM}"
    "${CMAKE_CURRENT_SOURCE_DIR}/nvn_sw2_exports.def")

add_library(nvn_host STATIC
    nvn_backend_loader.cpp
    nvn_backend_loader.h)
target_include_directories(nvn_host PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(nvn_host PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(nvn_host PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(nvn_host PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-rtti;-Wall;-Wextra;-Werror=return-type>")
target_link_libraries(nvn_host PUBLIC Threads::Threads kernel32 PRIVATE common)
