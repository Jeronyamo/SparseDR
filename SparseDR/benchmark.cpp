#include "benchmark.h"

#include "blk/blk.h"
#include "utils/misc/image_metrics.h"
#include "sdf/simple/sdf_simple.h"

#include <filesystem>

// Config

void SparseDRBenchmarkConfig:: read_config(const std::string &blk_config_fpath)
{
  Block benchmark_block{};

  if (!load_block_from_file(blk_config_fpath, benchmark_block))
    throw std::invalid_argument("[Error] SparseDRBenchmarkConfig :: read_config -- Could not read DR benchmark config file: '" + blk_config_fpath + "'");

  // Read benchmark parameters
  metrics_dir = benchmark_block.get_string("metrics_dir", "./saves/DRTests/");
  if (!metrics_dir.empty() && (*metrics_dir.rbegin()) != '/')
    metrics_dir += '/';

  benchmark_block.get_arr("test_scenes", optim_scenes);
  device_type = benchmark_block.get_enum("device_type", 10);
  if (device_type > DEVICE_GPU)
  {
    const char *info_exact_problem = device_type == 10 ? "no" : "unsupported";
    const char *info_default_device = "falling back to CPU";
    device_type = DEVICE_CPU;
#ifdef USE_GPU
    device_type = DEVICE_GPU;
    info_default_device = "using GPU";
#endif

    printf("[Warning] SparseDRBenchmarkConfig :: read_config -- %s device specified, %s\n", info_exact_problem, info_default_device);
  }

  // Array of scene configs for benchmark
  for (uint32_t i = 0u; i < benchmark_block.size(); ++i)
  {
    if (benchmark_block.get_type(i) == Block::BLOCK)
    {
      Block *scene_block = benchmark_block.get_block(i);
      SparseDRSceneConfig scene_config;

      // Read config parameters
      scene_config.scene_name = benchmark_block.get_name(i);
      scene_config.scene_fpath = scene_block->get_string("scene_fpath");
      scene_config.model       = scene_block->get_string("model");
      scene_config.experiment  = scene_block->get_string("experiment");
      scene_config.width       = scene_block->get_int   ("width", 512);
      scene_config.height      = scene_block->get_int   ("height", 512);
      scene_config.render_mode = scene_block->get_enum  ("render_mode", 65);
      scene_config.border_sampling_mode = scene_block->get_enum("border_sampling_mode", 65);
      scene_config.intersection_mode    = scene_block->get_enum("intersection_mode", 65);
      scene_config.input_type           = scene_block->get_enum("input_type", 65);
      scene_config.start_grid_size      = scene_block->get_int ("start_grid_size", 32);
      scene_config.checkpoint_offset    = scene_block->get_int ("checkpoint_offset", 0);
      scene_config.reconstruct          = scene_block->get_bool("reconstruct");
      scene_config.clear_out_dir        = scene_block->get_bool("clear_out_dir");
      scene_config.compare_to_reference = scene_block->get_bool("compare_to_reference");

      scene_config.num_sensor_theta = scene_block->get_int("num_sensor_theta", 8);
      scene_config.num_sensor_phi   = scene_block->get_int("num_sensor_phi",   4);
      scene_config.sensor_radius = scene_block->get_double("sensor_radius", 1.3);
      scene_config.sensor_height = scene_block->get_double("sensor_height", 0.5);
      scene_config.sphere_radius = scene_block->get_double("sphere_radius", 0.3);

      // Check enums
      if (scene_config.render_mode == 65)
      {
        printf("[Warning] SparseDRBenchmarkConfig :: read_config -- render mode not set, using LAMBERT_NO_TEX\n");
        scene_config.render_mode = MULTI_RENDER_MODE_LAMBERT_NO_TEX;
      }

      if (scene_config.border_sampling_mode == 65)
      {
        printf("[Warning] SparseDRBenchmarkConfig :: read_config -- border sampling mode not set, using RANDOM\n");
        scene_config.border_sampling_mode = DR_BORDER_SAMPLING_RANDOM;
      }

      if (scene_config.intersection_mode == 65)
      {
        printf("[Warning] SparseDRBenchmarkConfig :: read_config -- intersection mode not set, using Newton\n");
        scene_config.intersection_mode = SDF_OCTREE_NODE_INTERSECT_NEWTON;
      }

      if (scene_config.input_type == 65)
      {
        // TODO: predict input type
        printf("[Warning] SparseDRBenchmarkConfig :: read_config -- input type not set, assuming MESH_PATH\n");
        scene_config.input_type = DR_BENCHMARK_INPUT_MESH_PATH;
      }

      // Process special blocks
      const std::vector<std::string> spec_block_names = { "Lights", "Transform" };
      { // Lights
        Block* lights_block = scene_block->get_block("Lights");
        if (lights_block != nullptr)
        {
          for (uint32_t j = 0u; j < lights_block->size(); ++j)
          {
            Block* single_light_block = lights_block->get_block(j);
            Light new_light{};

            new_light.type  = single_light_block->get_enum("type", UINT32_MAX);
            new_light.space = single_light_block->get_vec3("pos_or_dir", float3{});
            new_light.color = single_light_block->get_vec3("color", float3{});
            scene_config.scene_lights.push_back(new_light);
          }
        }
      }
      { // Transform
        scene_config.transform_matrix.identity();

        Block* transform_block = scene_block->get_block("Transform");
        if (transform_block != nullptr)
        {
          float3 scale     = transform_block->get_vec3("scale",     float3{1.f});
          float3 rotate    = transform_block->get_vec3("rotate",    float3{}) * LiteMath::DEG_TO_RAD; // config expects degrees
          float3 translate = transform_block->get_vec3("translate", float3{});

          scene_config.transform_matrix = LiteMath::rotate4x4X(rotate.x) * LiteMath::rotate4x4Y(rotate.y) * LiteMath::rotate4x4Z(rotate.z) * LiteMath::scale4x4(scale) * LiteMath::translate4x4(translate);
        }
      }


      // Read preset configs
      SparseDRPreset template_preset = getDefaultPresetDR();
      template_preset.dr_sdf_node_intersect = scene_config.intersection_mode;
      template_preset.dr_border_sampling = scene_config.border_sampling_mode;
      // template_preset.dr_reconstruction_flags = DR_RECONSTRUCTION_FLAG_COLOR;

      // Array of presets for a single scene
      for (uint32_t j = 0u; j < scene_block->size(); ++j)
      {
        if (scene_block->get_type(j) == Block::BLOCK)
        {
          if (std::find(spec_block_names.begin(), spec_block_names.end(), scene_block->get_name(j)) != spec_block_names.end())
            continue;

          Block *presets_block = scene_block->get_block(j);

          // Read preset parameters
          template_preset.opt_iterations = presets_block->get_int("iters", template_preset.opt_iterations);
          template_preset.opt_lr         = presets_block->get_double("lr", template_preset.opt_lr);
          template_preset.spp            = presets_block->get_int("spp", template_preset.spp);
          template_preset.border_spp     = presets_block->get_int("border_spp", template_preset.border_spp);
          template_preset.reg_lambda     = presets_block->get_double("reg_lambda", template_preset.reg_lambda);
          template_preset.redistancing_type    = presets_block->get_enum("redistancing_type", template_preset.redistancing_type);
          template_preset.border_relax_eps     = presets_block->get_double("border_relax_eps", template_preset.border_relax_eps);
          template_preset.dr_ray_gen_mode      = scene_block->get_enum("ray_gen_mode", template_preset.dr_ray_gen_mode);
          template_preset.image_batch_size     = presets_block->get_int("batch_size", template_preset.image_batch_size);
          template_preset.debug_print_interval = presets_block->get_int("debug_interval", template_preset.debug_print_interval);
          template_preset.debug_mega_image_pixel_size = presets_block->get_int("debug_mega_pixel_size", template_preset.debug_mega_image_pixel_size);
          template_preset.debug_mega_image_view_id    = presets_block->get_int("debug_mega_view_id",    template_preset.debug_mega_image_view_id);
          template_preset.debug_print = bool(template_preset.debug_print_interval);
          template_preset.debug_progress_interval = template_preset.debug_print_interval;

          scene_config.scene_presets.push_back(template_preset);
        }
      }

      scene_configs.push_back(scene_config);
    }
  }
}

void SparseDRBenchmarkConfig::write_config(const std::string &blk_config_fpath)
{
  Block benchmark_block{};

  // Save benchmark parameters
  benchmark_block.set_string("metrics_dir", metrics_dir);
  printf("Read metrics_dir: '%s'\n", metrics_dir.c_str());
  benchmark_block.set_arr("test_scenes", optim_scenes);
  benchmark_block.set_enum("device_type", "RenderDevice", device_type);

  for (const auto &scene_config : scene_configs)
  {
    Block scene_block;

    // Save scene parameters
    scene_block.set_string("scene_fpath", scene_config.scene_fpath);
    scene_block.set_string("model", scene_config.model);
    scene_block.set_string("experiment", scene_config.experiment);
    scene_block.set_int("width", scene_config.width);
    scene_block.set_int("height", scene_config.height);
    scene_block.set_bool("reconstruct", scene_config.reconstruct);
    scene_block.set_bool("clear_out_dir", scene_config.clear_out_dir);
    scene_block.set_bool("compare_to_reference", scene_config.compare_to_reference);
    scene_block.set_enum("render_mode", "MultiRenderMode", scene_config.render_mode);
    scene_block.set_enum("border_sampling_mode", "DRBorderSampling", scene_config.border_sampling_mode);
    scene_block.set_enum("intersection_mode", "SDFNodeIntersect", scene_config.intersection_mode);
    scene_block.set_enum("input_type", "DRBenchmarkInputType", scene_config.input_type);
    scene_block.set_int("start_grid_size", scene_config.start_grid_size);
    scene_block.set_int("checkpoint_offset", scene_config.checkpoint_offset);

    scene_block.set_int("num_sensor_theta", scene_config.num_sensor_theta);
    scene_block.set_int("num_sensor_phi",   scene_config.num_sensor_phi);
    scene_block.set_double("sensor_radius", scene_config.sensor_radius);
    scene_block.set_double("sensor_height", scene_config.sensor_height);
    scene_block.set_double("sphere_radius", scene_config.sphere_radius);

    // TODO: save lights and transforms

    for (uint32_t preset_i = 0u; preset_i < scene_config.scene_presets.size(); ++preset_i)
    {
      Block preset_block;

      // Save preset parameters
      bool cumul_new_iters      = preset_i == 0 || scene_config.scene_presets[preset_i].opt_iterations != scene_config.scene_presets[preset_i - 1].opt_iterations;
      bool cumul_new_lr         = preset_i == 0 || scene_config.scene_presets[preset_i].opt_lr != scene_config.scene_presets[preset_i - 1].opt_lr;
      bool cumul_new_spp        = preset_i == 0 || scene_config.scene_presets[preset_i].spp != scene_config.scene_presets[preset_i - 1].spp;
      bool cumul_new_border_spp = preset_i == 0 || scene_config.scene_presets[preset_i].border_spp != scene_config.scene_presets[preset_i - 1].border_spp;
      bool cumul_new_debug_int  = preset_i == 0 || scene_config.scene_presets[preset_i].debug_print_interval != scene_config.scene_presets[preset_i - 1].debug_print_interval;
      bool cumul_new_relax_eps  = preset_i == 0 || scene_config.scene_presets[preset_i].border_relax_eps != scene_config.scene_presets[preset_i - 1].border_relax_eps;
      bool cumul_new_reg_lambda = preset_i == 0 || scene_config.scene_presets[preset_i].reg_lambda != scene_config.scene_presets[preset_i - 1].reg_lambda;
      bool cumul_new_redist_type = preset_i == 0 || scene_config.scene_presets[preset_i].redistancing_type != scene_config.scene_presets[preset_i - 1].redistancing_type;
      bool cumul_new_ray_gen_mode = preset_i == 0 || scene_config.scene_presets[preset_i].dr_ray_gen_mode != scene_config.scene_presets[preset_i - 1].dr_ray_gen_mode;
      bool cumul_new_debug_mega_pixel = preset_i == 0 || scene_config.scene_presets[preset_i].debug_mega_image_pixel_size != scene_config.scene_presets[preset_i - 1].debug_mega_image_pixel_size;
      bool cumul_new_debug_mega_view  = preset_i == 0 || scene_config.scene_presets[preset_i].debug_mega_image_view_id != scene_config.scene_presets[preset_i - 1].debug_mega_image_view_id;

      if (cumul_new_iters)
        preset_block.set_int("iters", scene_config.scene_presets[preset_i].opt_iterations);
      if (cumul_new_lr)
        preset_block.set_double("lr", scene_config.scene_presets[preset_i].opt_lr);
      if (cumul_new_spp)
        preset_block.set_int("spp", scene_config.scene_presets[preset_i].spp);
      if (cumul_new_border_spp)
        preset_block.set_int("border_spp", scene_config.scene_presets[preset_i].border_spp);
      if (cumul_new_reg_lambda)
        preset_block.set_double("reg_lambda", scene_config.scene_presets[preset_i].reg_lambda);
      if (cumul_new_redist_type)
        preset_block.set_enum("redistancing_type", "DRRedistancingType", scene_config.scene_presets[preset_i].redistancing_type);
      if (cumul_new_relax_eps)
        preset_block.set_double("border_relax_eps", scene_config.scene_presets[preset_i].border_relax_eps);
      if (cumul_new_ray_gen_mode)
        preset_block.set_enum("ray_gen_mode", "RayGenMode", scene_config.scene_presets[preset_i].dr_ray_gen_mode);
      if (cumul_new_debug_int)
        preset_block.set_int("debug_interval", scene_config.scene_presets[preset_i].debug_print_interval);
      if (cumul_new_debug_mega_pixel)
        preset_block.set_int("debug_mega_pixel_size", scene_config.scene_presets[preset_i].debug_mega_image_pixel_size);
      if (cumul_new_debug_mega_view)
        preset_block.set_int("debug_mega_view_id", scene_config.scene_presets[preset_i].debug_mega_image_view_id);

      scene_block.add_block("Preset_" + std::to_string(preset_i), &preset_block);
    }

    benchmark_block.add_block(scene_config.scene_name, &scene_block);
  }

  save_block_to_file(blk_config_fpath, benchmark_block);
}


// Benchmark

void SparseDRBenchmark::setConfig(const std::string &blk_config_fpath)
{
  config.read_config(blk_config_fpath);
  // config.write_config(blk_config_fpath + ".blk");
}

void SparseDRBenchmark::registerBenchmarkEnums()
{
  register_enum_info("RenderDevice", {
    {"DEVICE_CPU", DEVICE_CPU},
    {"DEVICE_GPU", DEVICE_GPU},
  });

  register_enum_info("MultiRenderMode", {
    {"MULTI_RENDER_MODE_LAMBERT_NO_TEX", MULTI_RENDER_MODE_LAMBERT_NO_TEX},
    {"MULTI_RENDER_MODE_LAMBERT", MULTI_RENDER_MODE_LAMBERT},
  });

  register_enum_info("SDFNodeIntersect", {
    {"SDF_OCTREE_NODE_INTERSECT_ST", SDF_OCTREE_NODE_INTERSECT_ST},
    {"SDF_OCTREE_NODE_INTERSECT_ANALYTIC", SDF_OCTREE_NODE_INTERSECT_ANALYTIC},
    {"SDF_OCTREE_NODE_INTERSECT_NEWTON", SDF_OCTREE_NODE_INTERSECT_NEWTON},
  });

  register_enum_info("RayGenMode", {
    {"RAY_GEN_MODE_REGULAR", RAY_GEN_MODE_REGULAR},
    {"RAY_GEN_MODE_RANDOM", RAY_GEN_MODE_RANDOM},
    {"RAY_GEN_MODE_HAMMERSLEY", RAY_GEN_MODE_HAMMERSLEY},
  });

  register_enum_info("DRBorderSampling", {
    {"DR_BORDER_SAMPLING_RANDOM", DR_BORDER_SAMPLING_RANDOM},
    {"DR_BORDER_SAMPLING_SVM", DR_BORDER_SAMPLING_SVM},
  });

  register_enum_info("DRBenchmarkInputType", {
    {"DR_BENCHMARK_INPUT_MESH_PATH", DR_BENCHMARK_INPUT_MESH_PATH},
    {"DR_BENCHMARK_INPUT_SDF_PATH", DR_BENCHMARK_INPUT_SDF_PATH},
    {"DR_BENCHMARK_INPUT_SDF_PREDEFINED", DR_BENCHMARK_INPUT_SDF_PREDEFINED},
    {"DR_BENCHMARK_INPUT_IMAGES_DIR", DR_BENCHMARK_INPUT_IMAGES_DIR},
  });

  register_enum_info("DRRedistancingType", {
    {"DR_REDISTANCING_TYPE_NONE", DR_REDISTANCING_TYPE_NONE},
    {"DR_REDISTANCING_TYPE_DENSE", DR_REDISTANCING_TYPE_DENSE},
    {"DR_REDISTANCING_TYPE_SPARSE", DR_REDISTANCING_TYPE_SPARSE},
    {"DR_REDISTANCING_TYPE_SPARSE_ACCEL", DR_REDISTANCING_TYPE_SPARSE_ACCEL},
  });

  register_enum_info("LightType", {
    {"LIGHT_TYPE_DIRECT", LIGHT_TYPE_DIRECT},
    {"LIGHT_TYPE_POINT", LIGHT_TYPE_POINT},
    {"LIGHT_TYPE_AMBIENT", LIGHT_TYPE_AMBIENT},
  });
}

uint32_t SparseDRBenchmark::getSceneIdByName(const std::string &scene_name)
{
  for (uint32_t i = 0u; i < config.scene_configs.size(); ++i)
  {
    if (config.scene_configs[i].scene_name == scene_name)
      return i;
  }

  const std::string res = "[Warning] SparseDRBenchmark :: getSceneIdByName -- No scene called '" + scene_name + "'\n";
  throw std::invalid_argument(res);
  return -1;
}

void SparseDRBenchmark::run()
{
  std::vector<uint32_t> preset_ids;

  if (config.optim_scenes.empty())
  {
    preset_ids.resize(config.scene_configs.size());
    for (uint32_t i = 0u; i < preset_ids.size(); ++i)
      preset_ids[i] = i;
  }
  else
  {
    for (const auto &scene_name : config.optim_scenes)
    {
      bool name_found = false;
      for (uint32_t i = 0u; i < config.scene_configs.size(); ++i)
      {
        if (scene_name == config.scene_configs[i].scene_name)
        {
          name_found = true;
          preset_ids.push_back(i);
          break;
        }
      }

      if (!name_found)
      {
        throw std::invalid_argument("Error: no config found for scene '" + scene_name + "'");
      }
    }
  }

  for (uint32_t i = 0u; i < preset_ids.size(); ++i)
  {
    optimizeSingleScene(preset_ids[i]);
  }
}

void SparseDRBenchmark::optimizeSingleScene(uint32_t scene_id)
{
  SparseDRBenchmarkConfig::SparseDRSceneConfig scene_config = config.scene_configs[scene_id];
  printf("Optimizing scene: %s\n", scene_config.scene_name.c_str());

  std::vector<float4x4> views = getAllView(scene_config);
  std::vector<float4x4> projs = getAllProj(views.size());

  printf("Using metrics_dir: '%s'\n", config.metrics_dir.c_str());
  std::filesystem::create_directories(config.metrics_dir);
  if (scene_config.clear_out_dir)
    std::filesystem::remove_all    (config.metrics_dir + scene_config.scene_name);
  std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name);
  std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name + "/ref");
  std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name + "/res");
  std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name + "/ckpt");
  std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name + "/ktime");
  for (uint32_t i = 0u; i < views.size(); ++i)
    std::filesystem::create_directory(config.metrics_dir + scene_config.scene_name + "/" + std::to_string(i));

  std::shared_ptr<SparseDR> dr_render = CreateSparseDR(config.device_type);

  if (!scene_config.scene_lights.empty())
    dr_render->setLights(scene_config.scene_lights);

  std::vector<Image2D<float4>> ref_images;
  renderReferenceImages(scene_config, views, projs, ref_images);

  dr_render->getPreset().sdf_node_intersect = scene_config.intersection_mode;

  dr_render->setReference(ref_images, views, projs);
  if (scene_config.reconstruct)
    dr_render->optimize(config.metrics_dir, scene_config.start_grid_size, true, scene_config.scene_presets, scene_config.scene_name, scene_config.checkpoint_offset);
  if (scene_config.compare_to_reference)
    compareCheckpointToReference(scene_config, views, projs, ref_images);
}

void SparseDRBenchmark::optimizeSingleScene(const std::string &scene_name)
{
  optimizeSingleScene(getSceneIdByName(scene_name));
}



std::vector<float4x4> SparseDRBenchmark::getAllView(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config)
{
  return getCamH2Sensors(scene_config.num_sensor_theta, scene_config.num_sensor_phi, scene_config.width, scene_config.height, scene_config.sensor_radius, scene_config.sensor_height);
}

std::vector<float4x4> SparseDRBenchmark::getAllProj(uint32_t num_views)
{
  return {(size_t)num_views, LiteMath::perspectiveMatrix(45, 1.0f, 0.01f, 10000.0f)};
}

// Reference images

void SparseDRBenchmark::renderReferenceImages(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                          const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                          std::vector<Image2D<float4>> &images_ref)
{
  switch (scene_config.input_type)
  {
    case DR_BENCHMARK_INPUT_MESH_PATH:
    {
      renderReferenceImagesMesh(scene_config, views, projs, images_ref);
      break;
    }
    case DR_BENCHMARK_INPUT_SDF_PATH:
    case DR_BENCHMARK_INPUT_SDF_PREDEFINED:
    {
      renderReferenceImagesSDF(scene_config, views, projs, images_ref);
      break;
    }
    case DR_BENCHMARK_INPUT_IMAGES_DIR:
    {
      loadReferenceImages(scene_config, views, projs, images_ref);
      break;
    }
    default:
      throw(std::invalid_argument("Error: unknown benchmark input type"));
  }
}

void SparseDRBenchmark::renderReferenceImagesSDF(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                             const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                             std::vector<Image2D<float4>> &images_ref)
{
  //// Load Model

  SdfSBS grid;

  if (scene_config.input_type == DR_BENCHMARK_INPUT_SDF_PATH)
  {
    load_sdf_SBS(grid, scene_config.scene_fpath);
  }
  else if (scene_config.input_type == DR_BENCHMARK_INPUT_SDF_PREDEFINED)
  {
    uint32_t scene_type;
    if (scene_config.scene_fpath == "sphere")
      scene_type = DR_SCENE_SPHERE;
    else if (scene_config.scene_fpath == "two_spheres")
      scene_type = DR_SCENE_TWO_SPHERES;
    else if (scene_config.scene_fpath == "torus")
      scene_type = DR_SCENE_TORUS;
    else if (scene_config.scene_fpath == "box")
      scene_type = DR_SCENE_BOX;
    else throw std::invalid_argument("Error: SparseDR benchmark - invalid name for SDF scene");
    grid = getSceneDenseSBS(scene_type, 16, 2);
  }
  else
    throw std::runtime_error("Error: SparseDR benchmark - input type is not SDF");


  //// Preset

  MultiRenderPreset preset = getDefaultPreset();
  preset.render_mode = scene_config.render_mode;
  preset.spp = 256;

  images_ref.resize(views.size(), Image2D<float4>(scene_config.width, scene_config.height));
  printf("Loading shaders...\n");
  for (int i = 0; i < views.size(); i++)
  {
    printf("[%d/%ld] Rendering references from SDF\r",   i, views.size());
    fflush(stdout);

    auto pRender = CreateMultiRenderer(config.device_type);

    if (!scene_config.scene_lights.empty())
      pRender->SetLights(scene_config.scene_lights);

    pRender->SetPreset(preset);
    pRender->SetViewport(0, 0, scene_config.width, scene_config.height);

    pRender->SetScene(grid);
    pRender->RenderFloat(images_ref[i].data(), images_ref[i].width(), images_ref[i].height(), views[i], projs[i], preset);
    printf("[%d/%ld] Rendering references from SDF\r", i+1, views.size());
    fflush(stdout);
    {
      std::string ref_img_path = (config.metrics_dir + scene_config.scene_name + "/ref/ref_") + std::to_string(i) + ".bmp";
      LiteImage::SaveImage<float4>(ref_img_path.c_str(), images_ref[i]);
    }
  }
  printf("\n");
}

void SparseDRBenchmark::renderReferenceImagesMesh(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                              const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                              std::vector<Image2D<float4>> &images_ref)
{
  //// Load Model

  if (scene_config.input_type != DR_BENCHMARK_INPUT_MESH_PATH)
    throw std::runtime_error("Error: benchmark input type is not Mesh");

  cmesh4::SimpleMesh ref_mesh;
  getReferenceMesh(scene_config, ref_mesh);


  //// Preset

  MultiRenderPreset preset = getDefaultPreset();
  preset.render_mode = scene_config.render_mode;
  // preset.ray_gen_mode = scene_config.scene_presets.empty() ? preset.ray_gen_mode : scene_config.scene_presets[0].dr_ray_gen_mode;
  preset.spp = 256;

  images_ref.resize(views.size(), Image2D<float4>(scene_config.width, scene_config.height));
  printf("Loading shaders...\n");
  for (int i = 0; i < views.size(); i++)
  {
    printf("[%d/%ld] Rendering references from mesh\r",   i, views.size());
    fflush(stdout);

    auto pRender = CreateMultiRenderer(config.device_type);

    if (!scene_config.scene_lights.empty())
      pRender->SetLights(scene_config.scene_lights);

    pRender->SetPreset(preset);
    pRender->SetViewport(0, 0, scene_config.width, scene_config.height);

    pRender->SetScene(ref_mesh);
    pRender->RenderFloat(images_ref[i].data(), images_ref[i].width(), images_ref[i].height(), views[i], projs[i], preset);
    printf("[%d/%ld] Rendering references from mesh\r", i+1, views.size());
    fflush(stdout);
    // if (i == 0)
    {
      std::string ref_img_path = (config.metrics_dir + scene_config.scene_name + "/ref/ref_") + std::to_string(i) + ".png";
      LiteImage::SaveImage<float4>(ref_img_path.c_str(), images_ref[i]);
    }
  }
  printf("\n");
}

void SparseDRBenchmark::getReferenceMesh(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                     cmesh4::SimpleMesh &ref_mesh)
{
  ref_mesh = cmesh4::LoadMesh(scene_config.scene_fpath.c_str(), true, true);

  //// Transform mesh

  // Get centeing offset
  CRT_AABB mesh_box{float4{99999.f},float4{-99999.f}};
  for (const float4 &pt : ref_mesh.vPos4f)
  {
    mesh_box.boxMin = LiteMath::min(mesh_box.boxMin, pt);
    mesh_box.boxMax = LiteMath::max(mesh_box.boxMax, pt);
  }
  float3 centering_offset = to_float3(((mesh_box.boxMin + 1.f) + (1.f - mesh_box.boxMax)) * 0.5 - (mesh_box.boxMin + 1.f));

  // Get final transform
  const float scale = 0.8f;
  LiteMath::float4x4 translate{scale, 0.f, 0.f, centering_offset.x * scale,
                               0.f, scale, 0.f, centering_offset.y * scale,
                               0.f, 0.f, scale, centering_offset.z * scale,
                               0.f, 0.f, 0.f, 1.f};
  cmesh4::transform_mesh(ref_mesh, scene_config.transform_matrix * translate);

  //// Save transformed mesh
  // std::string tmp_path = scene_config.scene_fpath + "2.obj";
  // cmesh4::SaveMeshToObj(tmp_path.c_str(), ref_mesh);

  //// Debug check resulting AABB
  // mesh_box = {float4{99999.f},float4{-99999.f}};
  // for (const float4 &pt : ref_mesh.vPos4f)
  // {
  //   mesh_box.boxMin = LiteMath::min(mesh_box.boxMin, pt);
  //   mesh_box.boxMax = LiteMath::max(mesh_box.boxMax, pt);
  // }
  // printf("RES AABB: [%f, %f, %f] - [%f, %f, %f]\n", mesh_box.boxMin.x, mesh_box.boxMin.y, mesh_box.boxMin.z, mesh_box.boxMax.x, mesh_box.boxMax.y, mesh_box.boxMax.z);
}

void SparseDRBenchmark::loadReferenceImages(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                        const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                        std::vector<Image2D<float4>> &images_ref)
{
  std::string ref_path_template = "saves/DRRefs/" + scene_config.scene_name + "/ref/";

  for (uint32_t i = 0u; i < 16; ++i)
  {
    std::string ref_path = ref_path_template + "ref_" + std::to_string(i) + ".bmp";
    images_ref.push_back(LiteImage::LoadImage<float4>(ref_path.c_str()));
  }
}

std::vector<float> SparseDRBenchmark::compareCheckpointToReference(const SparseDRBenchmarkConfig::SparseDRSceneConfig &scene_config,
                                                               const std::vector<float4x4> &views, const std::vector<float4x4> &projs,
                                                               const std::vector<Image2D<float4>> &images_ref)
{
  MultiRenderPreset preset = getDefaultPreset();
  preset.spp = 256;

  std::vector<LiteImage::Image2D<float4>> images_res(size_t(views.size()), LiteImage::Image2D<float4>{scene_config.width, scene_config.height});

  {
    CreateSparseDR(config.device_type);
  }


  std::string ckpt_fname_template = config.metrics_dir + (scene_config.scene_name.empty() ? std::string() : scene_config.scene_name + "/") + "ckpt/";
  if (!scene_config.scene_name.empty())
    ckpt_fname_template += scene_config.scene_name + "_";
  std::filesystem::path ckpt_fname = ckpt_fname_template + std::to_string(scene_config.scene_presets.size()) + ".bin";
  printf("Comparing checkpoint: %s\n", ckpt_fname.c_str());


  SdfSBS reconstructed_sdf;
  load_sdf_SBS(reconstructed_sdf, ckpt_fname);
  {
    for (int i = 0; i < views.size(); i++)
    {
      printf("[%d/%ld] Rendering reconstruction\r", i, views.size());
      fflush(stdout);
      // auto pRender = CreateMultiRenderer(config.device_type);

      // if (!scene_config.scene_lights.empty())
      //   pRender->SetLights(scene_config.scene_lights);

      // pRender->SetScene(reconstructed_sdf);
      // pRender->RenderFloat(images_res[i].data(), images_res[i].width(), images_res[i].height(), views[i], projs[i], preset);
      // std::string res_img_path = (config.metrics_dir + scene_config.scene_name + "/res/res_") + std::to_string(i) + ".png";
      // LiteImage::SaveImage(res_img_path.c_str(), images_res[i]);
    }
  }
  printf("[%ld/%ld] Rendering reconstruction\n", views.size(), views.size());
  fflush(stdout);

  std::vector<float> metrics_psnr(size_t(views.size()), 0.f);
  float avg_psnr = 0.f;

  for (int i = 0; i < views.size(); ++i)
  {
    metrics_psnr[i] = image_metrics::PSNR(images_ref[i], images_res[i]);
    printf("Camera %d: PSNR = %f\n", i, metrics_psnr[i]);
    avg_psnr += metrics_psnr[i];
  }
  avg_psnr /= metrics_psnr.size();

  printf("Average PSNR (%s): %f\n", scene_config.scene_name.c_str(), avg_psnr);
  return metrics_psnr;
}

std::vector<float> SparseDRBenchmark::getScenePSNR(uint32_t scene_id)
{
  SparseDRBenchmarkConfig::SparseDRSceneConfig scene_config = config.scene_configs[scene_id];
  printf("Checking reconstruction for scene: %s\n", scene_config.scene_name.c_str());

  std::vector<float4x4> views = getAllView(scene_config);
  std::vector<float4x4> projs = getAllProj(views.size());

  std::vector<Image2D<float4>> ref_images;
  renderReferenceImages(scene_config, views, projs, ref_images);
  return compareCheckpointToReference(scene_config, views, projs, ref_images);
}

std::vector<float> SparseDRBenchmark::getScenePSNR(const std::string &scene_name)
{
  return getScenePSNR(getSceneIdByName(scene_name));
}
