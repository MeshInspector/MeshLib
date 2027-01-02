#pragma once
#include "MRMeshFwd.h"
#include "MRMesh.h"
#include "MRExpected.h"
#include <string>

namespace MR
{
/// Mode of processing components
enum class NestedComponenetsMode
{
    Remove, ///< Default: separate nested meshes and remove them, just like union operation should do, use this if input meshes are single component
    Merge, ///< merge nested meshes, useful if input meshes are components of single object
    Union ///< does not separate components and call union for all input meshes, works slower than Remove and Merge method but returns valid result if input meshes has multiple components
};

/// face of one of the input meshes of uniteManyMeshes function
struct ObjFaceId
{
    ObjId objId; ///< index of the mesh in the input vector
    FaceId fId;

    friend bool operator==( const ObjFaceId&, const ObjFaceId& ) = default;
};

/// Parameters structure for uniteManyMeshes function
struct UniteManyMeshesParams
{
    /// Apply random shift to each mesh, to prevent degenerations on coincident surfaces
    bool useRandomShifts{ false };
    
    /// Try fix degenerations after each boolean step, to prevent boolean failure due to high amount of degenerated faces
    /// useful on meshes with many coincident surfaces 
    /// (useRandomShifts used for same issue)
    bool fixDegenerations{ false };

    /// Eliminate the degeneracies with the size of only a few last digits of float coordinates after each boolean step,
    /// see BooleanParameters::fixTinyDegeneracies; it does not depend on maxAllowedError and moves no remaining vertices
    bool fixTinyDegeneracies{ true };
    
    /// Max allowed random shifts in each direction, and max allowed deviation after degeneration fixing
    /// not used if both flags (useRandomShifts,fixDegenerations) are false
    float maxAllowedError{ 1e-5f };
    
    /// Seed that is used for random shifts
    unsigned int randomShiftsSeed{ 0 };
    
    /// If set, the bitset will store new faces created by boolean operations
    FaceBitSet* newFaces{ nullptr };

    /// If set, receives for each face of the result mesh the input mesh and its face, from which the result face originates;
    /// the faces without origin (e.g. filled holes in forceCut mode) get invalid ids;
    /// in uniteComponents, objId is the index of the component and fId is the face of the input mesh
    Vector<ObjFaceId, FaceId>* new2oldFaces{ nullptr };

    /// By default function separate nested meshes and remove them, just like union operation should do
    /// read comment of NestedComponenetsMode enum for more information
    NestedComponenetsMode nestedComponentsMode{ NestedComponenetsMode::Remove };

    /// If set - merges meshes instead of booleaning it if boolean operation fails
    bool mergeOnFail{ false };

    /// If this option is enabled boolean will cut meshes even if there are self-intersections in intersecting area
    /// also applying \ref MR::MeshBuilder::uniteCloseVertices and \ref MR::fillHoles afterwards
    /// \warning if enabled - closed meshes expected on input
    /// \warning not recommended in most cases
    bool forceCut = false;

    ProgressCallback progressCb;
};

/// Computes the surface of objects' union each of which is defined by its own surface mesh
/// - merge non intersecting meshes first
/// - unite merged groups
MRMESH_API Expected<Mesh> uniteManyMeshes( const std::vector<const Mesh*>& meshes, 
    const UniteManyMeshesParams& params = {} );

/// Unite mesh normalization parameters
/// also mandatory fill holes in case of `forceCut || flipInverted`
struct UniteMeshNormalizationParams
{
    /// If !=0 each mesh is expanded on 1+expRatio around its own centroid
    float expansionRatio = 0.0f;

    /// If enabled flips orientation of mesh with negative volume
    bool flipInverted = true;

    /// Try experimental self-boolean for mesh
    /// not recommended yet
    /// TODO: update when self-boolean is finalized
    bool trySelfBoolean = false;
};

/// Computes the surface of objects' union each of which is defined by its own surface mesh
/// - normalizes each mesh
/// - merge non intersecting meshes first
/// - unite merged groups
MRMESH_API Expected<Mesh> uniteManyMeshesMutable( const std::vector<Mesh*>& meshes,
    const UniteManyMeshesParams& params = {}, const UniteMeshNormalizationParams& normalizeParams = {} );

/// Unites components of single mesh together
/// Computes the surface of object's components' union
/// - normalizes each mesh
/// - merge non intersecting meshes first
/// - unite merged groups
MRMESH_API Expected<Mesh> uniteComponents( const Mesh& mesh, 
    const UniteManyMeshesParams& params = {}, const UniteMeshNormalizationParams& normalizeParams = {} );

/// Parameters of uniteByWinding
struct UniteByWindingParams
{
    /// if set, receives for every valid face of the result the face of the input mesh that it is or is a part of
    FaceMap* new2oldFaces = nullptr;

    /// to report progress and cancel the operation if it returns false
    ProgressCallback progressCb;
};

/// cuts the components of the mesh with one another by selfBoolean and keeps the boundary of the points with positive winding number:
/// a component with negative volume is a cavity in the components around it, which other components can fill;
/// parts without volume (e.g. where opposite surfaces coincide) are removed, as in a regularized union;
/// where surfaces touch or coincide, the number of shells in the result (not its volume) can depend on the order of the components;
/// every component must be closed and without self-intersections
MRMESH_API Expected<Mesh> uniteByWinding( const Mesh& mesh, const UniteByWindingParams& params = {} );

}