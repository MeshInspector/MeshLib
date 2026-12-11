#pragma once
#include "MRMeshFwd.h"
#include "MRCNCMachineSettings.h"
#include <array>
#include <string>

namespace MR
{

/// This singleton struct contains default settings for scene objects
/// \ingroup BasicStructuresGroup
class SceneSettings
{
public:
    // Reset all scene settings to default values
    MRMESH_API static void reset();

    enum class BoolType
    {
        /// on deserialization replace object properties with default values from SceneSettings and SceneColors
        UseDefaultScenePropertiesOnDeserialization,
        /// total count
        Count
    };

    enum class FloatType
    {
        FeaturePointsAlpha,
        FeatureLinesAlpha,
        FeatureMeshAlpha,
        FeatureSubPointsAlpha,
        FeatureSubLinesAlpha,
        FeatureSubMeshAlpha,
        // Line width of line features (line, circle, ...).
        FeatureLineWidth,
        // Line width of line subfeatures (axes, base circles, ...).
        FeatureSubLineWidth,
        // Size of the point feature.
        FeaturePointSize,
        // Size of point subfeatures (various centers).
        FeatureSubPointSize,
        // Ambient multiplication coefficient for ambientStrength for selected objects
        AmbientCoefSelectedObj,
        // Size of points in new point cloud objects, in pixels for UI scale 1 (multiplied by getUIScale())
        PointCloudPointSize,

        Count,
    };

    enum class StringType
    {
        /// file extension (starting with '.') used to serialize ObjectMeshHolder by default, if not overridden in specific object
        MeshSerializeFormat,
        /// file extension (starting with '.') used to serialize ObjectPointsHolder by default, if not overridden in specific object;
        /// falls back to PLY if given format is not supported
        PointsSerializeFormat,
        /// file extension (starting with '.') used to serialize ObjectVoxels by default, if not overridden in specific object
        VoxelsSerializeFormat,
        /// total count
        Count
    };

    MRMESH_API static bool get( BoolType type );
    MRMESH_API static float get( FloatType type );
    MRMESH_API static const std::string & get( StringType type );
    MRMESH_API static void set( BoolType type, bool value );
    MRMESH_API static void set( FloatType type, float value );
    MRMESH_API static void set( StringType type, std::string value );

    /// Mesh faces shading mode
    enum class ShadingMode
    {
        AutoDetect,
        Smooth,
        Flat
    };

    /// Default shading mode for new mesh objects, or imported form files
    /// Tools may consider this setting when creating new meshes
    /// `AutoDetect`: choose depending of file format and mesh shape, fallback to smooth
    MRMESH_API static ShadingMode getDefaultShadingMode();
    MRMESH_API static void setDefaultShadingMode( ShadingMode mode );

    /// scale of the user interface; pixel sizes of new objects (like PointCloudPointSize) are multiplied by it;
    /// it is set by the viewer and is not changed by reset()
    MRMESH_API static float getUIScale();
    MRMESH_API static void setUIScale( float scale );

    MRMESH_API static const CNCMachineSettings& getCNCMachineSettings();
    MRMESH_API static void setCNCMachineSettings( const CNCMachineSettings& settings );

private:
    MRMESH_API SceneSettings();
    ~SceneSettings() = default;
    SceneSettings& operator=( const SceneSettings& other ) = default;

    static SceneSettings& instance_();

    std::array<bool, size_t( BoolType::Count ) > boolSettings_;
    std::array<float, size_t( FloatType::Count ) > floatSettings_;
    std::array<std::string, size_t( StringType::Count ) > stringSettings_;

    ShadingMode defaultShadingMode_ = ShadingMode::AutoDetect;
    CNCMachineSettings cncMachineSettings_;
};

}
