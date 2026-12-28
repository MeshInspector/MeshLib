// A part of the MeshLib.Wasm NuGet package, compiled by the toolchain of the .NET project (see MeshLib.Wasm.targets).
// It is named MeshLibC2Cuda.c there, because .NET takes the names of P/Invoke libraries from the names of linked files.

// The clang of some wasm-tools workloads (.NET 9) compiles setjmp() into calls of these two functions,
// but the compiler-rt of its Emscripten 3.1.56 is older and does not have them (it has saveSetjmp/testSetjmp only).
// Weak, so the ones of a newer Emscripten are used if present. Same as in Emscripten's emscripten_setjmp.c.
#include <stdint.h>

struct meshlib_jmp_buf
{
    void *func_invocation_id;
    uint32_t label;
};

__attribute__((weak)) void __wasm_setjmp(void *env, uint32_t label, void *func_invocation_id)
{
    struct meshlib_jmp_buf *jb = env;
    jb->func_invocation_id = func_invocation_id;
    jb->label = label;
}

__attribute__((weak)) uint32_t __wasm_setjmp_test(void *env, void *func_invocation_id)
{
    struct meshlib_jmp_buf *jb = env;
    return jb->func_invocation_id == func_invocation_id ? jb->label : 0;
}
