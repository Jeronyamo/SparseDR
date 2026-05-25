#pragma once

#include "SparseDR.h"
#include "utils/mesh/mesh.h"

// enum DRBenchmarkInputType
static constexpr uint32_t DR_BENCHMARK_INPUT_MESH_PATH      = 0; // A path to mesh
static constexpr uint32_t DR_BENCHMARK_INPUT_SDF_PATH       = 1; // A path to SDF '.bin' file
static constexpr uint32_t DR_BENCHMARK_INPUT_SDF_PREDEFINED = 2; // One of existing SDF scenes (like two_spheres, which has a function in SparseDR -> common.h)
static constexpr uint32_t DR_BENCHMARK_INPUT_IMAGES_DIR     = 3; // TODO: directory with images and camera matrices data in some format


struct SparseDRBenchmarkConfig
{
  struct SparseDRSceneConfig
  {
    std::string scene_fpath;
    std::string scene_name;
    std::string model;
    std::string experiment;
    bool clear_out_dir;
    bool reconstruct;
    bool compare_to_reference;
    uint32_t input_type; // enum DRBenchmarkInputType
    uint32_t start_grid_size;
    uint32_t width;
    uint32_t height;
    uint32_t render_mode; // enum MultiRenderMode
    uint32_t border_sampling_mode; // enum DRBorderSampling
    uint32_t intersection_mode; // enum SDFNodeIntersect
    uint32_t checkpoint_offset = 0;
    uint32_t num_sensor_theta = 8;
    uint32_t num_sensor_phi = 4;
    float sensor_radius = 1.3;
    float sensor_height = 0.5;
    float sphere_radius = 0.3;
    std::vector<SparseDRPreset> scene_presets;
    std::vector<Light> scene_lights;
    float4x4 transform_matrix;
  };

  std::vector<SparseDRSceneConfig> scene_configs;
  std::vector<std::string> optim_scenes;
  std::string metrics_dir;
  uint32_t device_type; // enum RenderDevice

  SparseDRBenchmarkConfig(const std::string &blk_config_fpath = "") { if (!blk_config_fpath.empty()) read_config(blk_config_fpath); }

  void  read_config(const std::string &blk_config_fpath);
  void write_config(const std::string &blk_config_fpath);
}; // SparseDRBenchmarkConfig END


struct SparseDRBenchmark
{
  SparseDRBenchmarkConfig config;

  SparseDRBenchmark(const std::string &blk_config_fpath = "")
  {
    registerBenchmarkEnums();
    if (!blk_config_fpath.empty())
      config.read_config(blk_config_fpath);
  }

  void setConfig(const std::string &blk_config_fpath);
  void run();
  void optimizeSingleScene(uint32_t scene_id);
  void optimizeSingleScene(const std::string &scene_name);
  void registerBenchmarkEnums();
  uint32_t getSceneIdByName(const std::string &scene_name);

  std::vector<LiteMath::float4x4> getAllView(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config);
  std::vector<LiteMath::float4x4> getAllProj(uint32_t num_views);
  void renderReferenceImages(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                             const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                             std::vector<Image2D<float4>> &images_ref);
  void renderReferenceImagesMesh(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                 const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                 std::vector<Image2D<float4>> &images_ref);
  void renderReferenceImagesSDF(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                std::vector<Image2D<float4>> &images_ref);
  void loadReferenceImages(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                           const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                           std::vector<Image2D<float4>> &images_ref);
  std::vector<float> compareCheckpointToReference(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                                  const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                                  const std::vector<Image2D<float4>> &images_ref);
  void getReferenceMesh(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config, cmesh4::SimpleMesh &ref_mesh);
  std::vector<float> getScenePSNR(uint32_t scene_id);
  std::vector<float> getScenePSNR(const std::string &scene_name);
}; // SparseDRBenchmark END
