# Vectors of Structures to Numpy {#ExampleNumpyStructVector}

Many functions return a vector of structures, for example `std_vector_PointsProjectionResult`. Reading its fields in a Python loop is slow
for large vectors. `mrmeshnumpy` has functions for common types (see \ref ExampleNumpy): for example, `mrmeshnumpy.toNumpyArray` converts
vectors of `Vector3f`, such as `VertCoords` or a contour of `Contours3f`, and `mrmeshnumpy.getNumpyProjections` converts
`std_vector_MeshProjectionResult`. For other types, read the fields directly from the memory of the vector.
The same code works for any structure, it only needs the offset and the type of the field:

- `data_pointer()` is the address of the first element, and `element_type_byte_size` is the size of one element in bytes.
  `VertCoords`, `VertScalars` and similar types have them in their `vec` field.
- `_offsetof_<field>` of a structure is the offset of the field in bytes. For a field of a nested structure, add the offsets.

<div class="tabbed">
 
- <b class="tab-title">Python</b>
\include NumpyStructVector.dox.py

</div>

Common field types:

| MeshLib type | numpy type | Size in bytes |
|---|---|---|
| `float` | `float32` | 4 |
| `int` | `int32` | 4 |
| `FaceId`, `VertId`, `EdgeId`, `UndirectedEdgeId` | `int32`, -1 if invalid | 4 |
| `Vector2f` | 2 x `float32` | 8 |
| `Vector3f` | 3 x `float32` | 12 |

\note
- Always take the offsets and the element size from the bindings, as above: they can change between MeshLib versions.
- The arrays share the memory of the vector and keep it alive. Do not resize the vector while you use them, or take a `copy()` of the array first.
- This works for fields that store their values in the structure itself, not for containers such as vectors and bit sets.
