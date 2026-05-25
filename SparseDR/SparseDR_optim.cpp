#include "SparseDR.h"

#include <omp.h>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <set>


// Utils
constexpr float BIG_REDIST_CONST = 99999.f;

const char* compareLossStrings(float curr_loss, float prev_loss, int digits)
{
  // Note: round is used because 'printf' also uses round
  uint32_t curr_loss_u = std::round(curr_loss * std::pow(10, digits));
  uint32_t prev_loss_u = std::round(prev_loss * std::pow(10, digits));
  if (curr_loss_u < prev_loss_u) return SPARSEDR_COL_G;
  if (curr_loss_u > prev_loss_u) return SPARSEDR_COL_R;
  return SPARSEDR_COL_B;
}

void debugFindAbnormalDistances(std::string called_when, uint32_t v_size, const std::vector<SdfSBSNode> &sbs_nodes, const std::vector<uint32_t> &sbs_values, const std::vector<float> &sbs_valuesf)
{
  bool description_printed = false;

  for (uint32_t n = 0u; n < sbs_nodes.size(); ++n)
  {
    uint4 brick_id3d_lod{};
    brick_id3d_lod.x = sbs_nodes[n].pos_xy >> 16;
    brick_id3d_lod.y = sbs_nodes[n].pos_xy & 0xffff;
    brick_id3d_lod.z = sbs_nodes[n].pos_z_lod_size >> 16;
    brick_id3d_lod.w = sbs_nodes[n].pos_z_lod_size & 0xffff;

    for (int i = 0; i < v_size; ++i)
      for (int j = 0; j < v_size; ++j)
        for (int k = 0; k < v_size; ++k)
        {
          uint32_t ind1d = sbs_values[sbs_nodes[n].data_offset + i*v_size*v_size + j*v_size + k];
          float   valuef = sbs_valuesf[ind1d];
          if (std::abs(valuef) > 42.f)
          {
            if (!description_printed) {
              description_printed = true;
              printf("\n%s\n", called_when.c_str());
            }
            printf(SPARSEDR_COL_R "Abnormal value" SPARSEDR_COL_0 "!  Node %d ([%d, %d, %d] with LOD %d)  --  Value [%d, %d, %d] = %f\n",
                                              n, brick_id3d_lod.x, brick_id3d_lod.y, brick_id3d_lod.z, brick_id3d_lod.w, i,j,k, valuef);
            fflush(stdout);
          }
        }
  }
}


// Input: i,j,k, v_size-1. Output: mask for '._pad' field in SdfSBSNode
uint32_t getNeighborInfoMask(int4 ijk_size)
{
  ijk_size.x = int(ijk_size.x != 0) + int(ijk_size.x == ijk_size.w);
  ijk_size.y = int(ijk_size.y != 0) + int(ijk_size.y == ijk_size.w);
  ijk_size.z = int(ijk_size.z != 0) + int(ijk_size.z == ijk_size.w);
  static constexpr uint32_t masks[27] = { 0, 0, 16384, 0, 0, 16384, 98304, 65536, 212992, 0, 0, 16384, 0, 0, 16384, 98304, 65536, 212992, 7077888, 4718592, 14172160, 6291456, 4194304, 12599296, 56721408, 37814272, 113459200 };

  return masks[ijk_size.x*9 + ijk_size.y*3 + ijk_size.z];
}


void SparseDR::setReference(const std::vector<LiteImage::Image2D<float4>> &images,
                            const std::vector<LiteMath::float4x4> &worldView,
                            const std::vector<LiteMath::float4x4> &proj)
{
  m_imagesRef = images;
  m_worldViewRef = worldView;
  m_projRef = proj;

  for (uint32_t image_n = 0; image_n < m_imagesRef.size(); image_n++)
  {
    if (m_imagesRef[image_n]. width() != m_imagesRef[0]. width() ||
        m_imagesRef[image_n].height() != m_imagesRef[0].height())
      throw std::runtime_error(SPARSEDR_ERR("setReference", "All reference images must have the same size"));

    for (int j = 0; j < m_imagesRef[image_n].height(); ++j)
      for (int i = 0; i < m_imagesRef[image_n].width(); ++i)
      {
        float3 color = to_float3(m_imagesRef[image_n][int2{i,j}]);
        float alpha_ch = length(color - to_float3(m_bg_color)) < 0.001f ? 0.f : 1.f;

        bool is_border = false;
        for (int p_j = max(j-1,0); p_j < min(j+2,(int)m_imagesRef[image_n].height()); ++p_j)
          for (int p_i = max(i-1,0); p_i < min(i+2,(int)m_imagesRef[image_n]. width()); ++p_i)
            is_border |= length(to_float3(m_imagesRef[image_n][int2{p_i,p_j}]) - to_float3(m_bg_color)) < 0.001f;
        if (alpha_ch > 0 && is_border) alpha_ch = 0.5f;

        m_imagesRef[image_n][int2{i,j}].w = alpha_ch;
      }
  }

  m_width  = m_preset_dr.render_width  == 0 ? m_imagesRef[0]. width() : m_preset_dr.render_width ;
  m_height = m_preset_dr.render_height == 0 ? m_imagesRef[0].height() : m_preset_dr.render_height;
}

void SparseDR::optimizerAdam(uint32_t iter, const float* dX, float *X, float *tmp, uint32_t size)
{
  float lr = m_preset_dr.opt_lr;
  float beta_1 = m_preset_dr.opt_beta_1;
  float beta_2 = m_preset_dr.opt_beta_2;
  float eps = m_preset_dr.opt_eps;

  float *V = tmp;
  float *S = tmp + size;

  #pragma omp parallel for
  // bool printed = false;
  for (uint32_t i = 0; i < size; i++)
  {
    float g = dX[i];
    V[i] = beta_1 * V[i] + (1 - beta_1) * g;
    float Vh = V[i] / (1 - pow(beta_1, iter + 1));

    S[i] = beta_2 * S[i] + (1 - beta_2) * g * g;
    float Sh = S[i] / (1 - pow(beta_2, iter + 1));

    float prev_Xi = X[i];
    X[i] = clamp(X[i] - lr * Vh / (sqrtf(Sh) + eps), -1000.f, 1000.f);
    // if ((X[i] < -900.f || X[i] > 900.f) && !printed)
    // {
    //   fprintf(stderr, SPARSEDR_ERR("optimizerAdam", "ADAM %d/%d:  V/Vh: %e, %e,  S/Sh: %e/%e,  prev Xi: %e,  Xi: %e,  dXi: %e\n"), i, size, V[i], Vh, S[i], Sh, prev_Xi, X[i], dX[i]);
    //   fflush(stderr);
    //   printed = true;
    // }
  }
}

void SparseDR::debugRenderBrickBorder(SdfSBSView scene, const std::string &img_fpath)
{
  LiteImage::Image2D<float4> brick_border_image{2048, 2048, float4(0,0,0,1)};
  auto pRenderer = CreateSparseDR(DEVICE_CPU);
  uint32_t original_mode = m_preset_dr.debug_render_mode;
  m_preset_dr.debug_render_mode = DR_DEBUG_RENDER_MODE_BRICK_BORDER;
  pRenderer->setLights(m_lights);
  pRenderer->setPresetDR(m_preset_dr);
  pRenderer->setScene(scene);
  pRenderer->render(brick_border_image.data(), brick_border_image.width(), brick_border_image.height(), m_worldViewRef[0], m_projRef[0], m_preset);
  m_preset_dr.debug_render_mode = original_mode;
  LiteImage::SaveImage(img_fpath.c_str(), brick_border_image);
}

void upsampleGrid(SdfSBS &grid, uint32_t &grid_size, int brick_size)
{
  std::function<float(float3)> grid_sampler = [&](float3 p){
    uint32_t p_count = grid_size*brick_size + 1u;
    float3 idx_f = clamp(0.5f*(p + 1.0f), 0.0f, 1.0f + 1e-6f) * grid_size*brick_size;
    uint3 idx = uint3(idx_f + 1e-6f);
    float3 dp = idx_f - float3(idx);
    float dist = 1000;
    if (idx.x < p_count-1 && idx.y < p_count-1 && idx.z < p_count-1)
    {
      dist = (1 - dp.x) * (1 - dp.y) * (1 - dp.z) * grid.values_f[ idx.x    * p_count*p_count +  idx.y    * p_count + idx.z  ] +
             (1 - dp.x) * (1 - dp.y) *      dp.z  * grid.values_f[ idx.x    * p_count*p_count +  idx.y    * p_count + idx.z+1] +
             (1 - dp.x) *      dp.y  * (1 - dp.z) * grid.values_f[ idx.x    * p_count*p_count + (idx.y+1) * p_count + idx.z  ] +
             (1 - dp.x) *      dp.y  *      dp.z  * grid.values_f[ idx.x    * p_count*p_count + (idx.y+1) * p_count + idx.z+1] +
                  dp.x  * (1 - dp.y) * (1 - dp.z) * grid.values_f[(idx.x+1) * p_count*p_count +  idx.y    * p_count + idx.z  ] +
                  dp.x  * (1 - dp.y) *      dp.z  * grid.values_f[(idx.x+1) * p_count*p_count +  idx.y    * p_count + idx.z+1] +
                  dp.x  *      dp.y  * (1 - dp.z) * grid.values_f[(idx.x+1) * p_count*p_count + (idx.y+1) * p_count + idx.z  ] +
                  dp.x  *      dp.y  *      dp.z  * grid.values_f[(idx.x+1) * p_count*p_count + (idx.y+1) * p_count + idx.z+1];
    }
    else
    {
      dist = grid.values_f[idx.x*p_count*p_count + idx.y*p_count + idx.z];
    }
    return dist;
  };

  uint32_t new_grid_size = 2*grid_size;

  printf(SPARSEDR_INFO("upsampleGrid", "Upsampling: %d -> %d"), grid_size * brick_size, new_grid_size * brick_size);

  grid = createSBSFromAnalyticSDF(new_grid_size, brick_size, grid_sampler, [&](float3 p){return float3(1.f);});
  grid_size = new_grid_size;
}

// By default, epoch_offset is 0 (start from beginning) and preset_offset is -1 (overwritten by epoch_offset)
void SparseDR::optimize(const std::string &metrics_dir, uint32_t start_brick_count, bool no_last_step_resize, std::vector<SparseDRPreset> presets, const std::string &scene_name, uint32_t epoch_offset, uint32_t preset_offset)
{
  uint32_t brick_size = 4;
  uint32_t brick_count = std::max((start_brick_count) / brick_size, 1u);
  uint32_t optim_epochs = presets.size();
  uint32_t iter_offset = 0u;

  // Manage preset_offset
  if (preset_offset == UINT32_MAX)
    preset_offset = epoch_offset;
  if (preset_offset >= optim_epochs)
  {
    printf(SPARSEDR_WARN("optimize", "Preset offset >= number of presets (%d >= %d), exiting"), preset_offset, optim_epochs);
    fflush(stdout);
    return;
  }
  for (uint32_t i = 0; i < preset_offset; ++i)
    iter_offset += presets[i].opt_iterations;

  std::string ckpt_fname_template = metrics_dir + (scene_name.empty() ? std::string() : scene_name + "/") + "ckpt/";
  if (!scene_name.empty())
    ckpt_fname_template += scene_name + "_";

  // Manage checkpoint
  SdfSBS sbs;
  std::filesystem::path ckpt_fname = ckpt_fname_template + std::to_string(epoch_offset) + ".bin";
  if (epoch_offset == 0 || !std::filesystem::exists(ckpt_fname))
  {
    if (epoch_offset > 0)
    {
      printf(SPARSEDR_WARN("optimize", "Could not find checkpoint '%s', exiting"), ckpt_fname.c_str());
      return;
    }

    sbs = getSceneDenseSBS(DR_SCENE_SPHERE, brick_count, brick_size, {1.f,1.f,1.f});
  }
  else
  {
    if (epoch_offset > 0)
      brick_count = std::max((start_brick_count << epoch_offset) / brick_size, 1u);
    load_sdf_SBS(sbs, ckpt_fname);
    uint32_t actual_brick_count = sbs.nodes.empty() ? 0 : sbs.nodes[0].pos_z_lod_size & 0xffffu;

    // When add one new preset to the test: there was (probably) no upsampling in the end, so we have to do it now
    if (actual_brick_count != brick_count)
      printf(SPARSEDR_INFO("optimize", "SBS resolution: %d, expected %d"), actual_brick_count * brick_size + 1, brick_count * brick_size);

    printf(SPARSEDR_INFO("optimize", "SBS nodes before sparsification: %ld/%d"), sbs.nodes.size(), actual_brick_count*actual_brick_count*actual_brick_count);
    sparsifySBS(sbs, 1, actual_brick_count);
    printf(SPARSEDR_INFO("optimize", "SBS nodes after  sparsification: %ld/%d"), sbs.nodes.size(), actual_brick_count*actual_brick_count*actual_brick_count);
    if (2*actual_brick_count == brick_count)
    {
      printf(SPARSEDR_INFO("optimize", "Upsampling checkpoint before reconstruction"));
      upsampleSBS(sbs, actual_brick_count);
    }
  }

  // debugRenderBrickBorder(sbs, ckpt_fname_template + "_init.png");

  // Begin optimization

  printf(SPARSEDR_INFO("optimize", "Starting resolution: %d"), brick_count * brick_size);
  fflush(stdout);


  for (uint32_t i = preset_offset; i < optim_epochs; i++)
  {
    if (i > preset_offset)
    {
      ckpt_fname = ckpt_fname_template + std::to_string(i) + ".bin";
      save_sdf_SBS(sbs, ckpt_fname);
      printf(SPARSEDR_INFO("optimize", "Saved checkpoint: '%s'"), ckpt_fname.c_str());
      fflush(stdout);
    }

    printf(SPARSEDR_INFO("optimize", "Epoch %d\n"), i);
    fflush(stdout);

    optimizationEpoch(presets[i], sbs, iter_offset, scene_name, metrics_dir);

    if (!(i == optim_epochs-1 && no_last_step_resize))
    {
      printf(SPARSEDR_INFO("optimize", "Current SBS resolution: %d"), (sbs.nodes[0].pos_z_lod_size & 0xffffu)*brick_size);
      printf(SPARSEDR_INFO("optimize", "SBS nodes before sparsification: %ld/%d"), sbs.nodes.size(), brick_count*brick_count*brick_count);
      fflush(stdout);

      // debugRenderBrickBorder(sbs, ckpt_fname_template + std::to_string(i) + "_before_spars.png");
      sparsifySBS(sbs, 1, brick_count);

      printf(SPARSEDR_INFO("optimize", "SBS nodes before upsampling: %ld"), sbs.nodes.size());
      fflush(stdout);

      // debugRenderBrickBorder(sbs, ckpt_fname_template + std::to_string(i) + "_after_spars_before_upsamp.png");
      upsampleSBS(sbs, brick_count);
      // debugRenderBrickBorder(sbs, ckpt_fname_template + std::to_string(i) + "_after_upsamp.png");

      printf(SPARSEDR_INFO("optimize", "SBS nodes after  upsampling: %ld"), sbs.nodes.size());
      fflush(stdout);

      brick_count <<= 1;
    }

    iter_offset += presets[i].opt_iterations;
  }

  ckpt_fname = ckpt_fname_template + std::to_string(optim_epochs) + ".bin";
  save_sdf_SBS(sbs, ckpt_fname);
  printf(SPARSEDR_INFO("optimize", "Saved checkpoint: '%s'"), ckpt_fname.c_str());
  fflush(stdout);
}

void SparseDR::optimizationEpoch(SparseDRPreset preset, SdfSBS &sbs, uint32_t iter_offset, const std::string &scene_name, const std::string &metrics_dir)
{
  srand(m_seed);

  // CSV Output
  std::string csv_fname = metrics_dir + (scene_name.empty() ? std::string() : scene_name + "/") + "ktime/" + "sparsedr_kernel_time_" + scene_name + "_" + std::to_string(iter_offset) + ".csv";
  std::ofstream time_csv(csv_fname.c_str());
  time_csv << getAllExecTimesHeader();

  // Reference/debug images
  setPresetDR(preset);
  m_preset.render_mode = m_preset_dr.dr_render_mode;
  m_preset_dr.render_width  = m_width ;
  m_preset_dr.render_height = m_height;

  m_imageRes   = LiteImage::Image2D<float4>(m_width, m_height, float4(0, 0, 0, 1));
  if (m_preset_dr.debug_mega_image_pixel_size)
  {
    m_debug_mega_image = LiteImage::Image2D<float4>(m_width  * m_preset_dr.debug_mega_image_pixel_size,
                                                    m_height * m_preset_dr.debug_mega_image_pixel_size, float4(0.f, 0.f, 0.f, 255.f));
  }


  // Commit scene

  const uint32_t  brick_count = sbs.nodes[0].pos_z_lod_size & 0xffff;
  const uint32_t images_count = m_imagesRef.size();
  const uint32_t  param_count = sbs.values[sbs.nodes[0].data_offset + (sbs.header.brick_size+1)*(sbs.header.brick_size+1)*(sbs.header.brick_size+1)];

  std::fill(m_AdamParam.begin(), m_AdamParam.end(), 0.f);

  initBuffersDR(param_count);
  setScene(sbs);
  setViewport(0,0, m_width, m_height);
  CPUPackXY();
  CommitDeviceData();

  const uint32_t tmp_mega_pixel_size = m_preset_dr.debug_mega_image_pixel_size;

  // Vars & arrays
  float3 prev_loss{0.f};
  std::vector<float> losses(images_count, -1.0f);

  const bool opt_color = (m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_COLOR)    != 0;
  const bool opt_geom  = (m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_GEOMETRY) != 0;
  const uint32_t v_size = m_SdfSBSHeaders[0].brick_size + 1;
  const uint32_t p_count = brick_count * m_SdfSBSHeaders[0].brick_size + 1;

  uint32_t col_offset = m_SdfSBSData[m_SdfSBSNodes[0].data_offset + v_size*v_size*v_size];

  const uint32_t params_count = opt_color ? m_SdfSBSDataF.size() : col_offset;

  uint32_t batch_start_image_index = 0;
  if (images_count <= m_preset_dr.image_batch_size)
    m_preset_dr.image_batch_size = images_count;
  std::vector<int> image_indices((size_t)m_preset_dr.image_batch_size);


  mapBricks3D(0, brick_count, true);
  float avg_time[5]{};
  // Optimization loop
  for (int iter = 0; iter < m_preset_dr.opt_iterations; iter++)
  {
    std::fill(m_dLossSum.begin(), m_dLossSum.end(), 0.0f);

    // Select image indices
    for (int i = 0; i < m_preset_dr.image_batch_size; ++i)
      image_indices[i] = (batch_start_image_index + i) % images_count;
    batch_start_image_index = (batch_start_image_index + m_preset_dr.image_batch_size) % images_count;

    auto t1 = std::chrono::high_resolution_clock::now();
    for (int image_iter = 0; image_iter < m_preset_dr.image_batch_size; image_iter++)
    {
      uint32_t image_id = image_indices[image_iter];
      m_preset_dr.debug_mega_image_pixel_size = 0;
      if (image_id == m_preset_dr.debug_mega_image_view_id && (iter % m_preset_dr.debug_print_interval) == 0)
        m_preset_dr.debug_mega_image_pixel_size = tmp_mega_pixel_size;

      auto t1_2 = std::chrono::high_resolution_clock::now();
      updateBuffersDR(image_id);
      auto t1_3 = std::chrono::high_resolution_clock::now();

      float loss = 1e6f;
      if (m_preset_dr.dr_diff_mode == DR_DIFF_MODE_DEFAULT)
      {
        loss = renderDR(m_dLoss.data(), params_count);
      }
      else if (m_preset_dr.dr_diff_mode == DR_DIFF_MODE_FINITE_DIFF)
      {
        bool is_geometry = (m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_GEOMETRY);
        uint32_t active_params_start = is_geometry ? 0 : col_offset;
        uint32_t active_params_end   = is_geometry ? col_offset : params_count;

        loss = renderDRFiniteDiff(m_dLoss.data(), params_count, active_params_start, active_params_end, m_preset_dr.finite_diff_delta);
      }
      auto t1_4 = std::chrono::high_resolution_clock::now();

      time_csv << getAllExecTimes();
      time_csv.flush();

      // Propagate loss
      loss /= m_preset_dr.image_batch_size;
      #pragma omp parallel for
      for (int j = 0; j < params_count; j++)
        m_dLossSum[j] += m_dLoss[j] * loss;

      losses[image_id] = loss;


      // buffersFromGPU(DR_BUFFER_IMAGE_RES); // copies debug image with internal boundaries

      // Copy rendered image from buffer
      #pragma omp parallel for
      for (uint32_t i = 0u; i < m_image_res.size(); ++i)
        *(m_imageRes.data()+i) = m_image_res[i];

      // Save debug progress image
      // if (m_preset_dr.debug_print &&
      //     m_preset_dr.debug_progress_images != DEBUG_PROGRESS_NONE &&
      //     iter % m_preset_dr.debug_progress_interval == 0)
      std::string img_path = metrics_dir+scene_name+"/"+std::to_string(image_id)+"/iter_"+std::to_string(iter + iter_offset)+"_"+std::to_string(image_id)+"_pre.png";
      LiteImage::SaveImage<float4>(img_path.c_str(), m_imageRes);
      auto t1_5 = std::chrono::high_resolution_clock::now();
      // float sumt = 
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_3 - t1_2).count() +
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_4 - t1_3).count() +
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_5 - t1_4).count();
      // printf("Itertime -  c: %f,  r: %f,  st: %f,    sum: %f\n",
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_3 - t1_2).count(),
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_4 - t1_3).count(),
      //   (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_5 - t1_4).count(), sumt
      // );
    }


    auto t2 = std::chrono::high_resolution_clock::now();

    // Regularization
    float reg_loss = 0.f;
    if (opt_geom && m_preset_dr.reg_lambda != 0)
    {
      switch (m_preset_dr.reg_function)
      {
        case DR_REG_FUNC_LAPLACE_DENSE:
        // TODO: Fix dense reg
          // reg_loss = Regularization();
          break;
        case DR_REG_FUNC_LAPLACE_SPARSE:
          reg_loss = regularizeSBS(0);
          break;
        case DR_REG_FUNC_NONE: break;
        default: throw std::invalid_argument(SPARSEDR_ERR("optimizeScene", "Unknown Regularization type"));
      }
    }
    // debugFindAbnormalDistances("After regularization", v_size, m_SdfSBSNodes, m_SdfSBSData, m_SdfSBSDataF);


    auto t3 = std::chrono::high_resolution_clock::now();

    optimizerAdam(iter, m_dLossSum.data(), m_SdfSBSDataF.data(), m_AdamParam.data(), params_count);
    // debugFindAbnormalDistances("After optimizer", v_size, m_SdfSBSNodes, m_SdfSBSData, m_SdfSBSDataF);

    auto t4 = std::chrono::high_resolution_clock::now();

    if (opt_geom)
    {
      switch (m_preset_dr.redistancing_type)
      {
        case DR_REDISTANCING_TYPE_NONE: break;
        case DR_REDISTANCING_TYPE_DENSE:
          // TODO: Fix SDF Grid redistancing
          // redistance(m_SdfSBSDataF.data(), uint3(p_count, p_count, p_count), 2.f / (p_count-1), p_count, m_sparse_grid.data(), nullptr);
          break;
        case DR_REDISTANCING_TYPE_SPARSE:
          mapBricks3D(0, brick_count, false); // after the optimizaton step
          redistanceSBS(0, 2.f / (brick_count * sbs.header.brick_size), brick_count);
          break;
        case DR_REDISTANCING_TYPE_SPARSE_ACCEL:
          mapBricks3D(0, brick_count, true); // after the optimizaton step
          redistanceSurfaceSBS(0, 2.f / (brick_count * sbs.header.brick_size), brick_count);
          break;
        default: throw std::invalid_argument(SPARSEDR_ERR("optimizeScene", "Unknown Redistancing type"));
      }
    }
    // debugFindAbnormalDistances("After redistancing", v_size, m_SdfSBSNodes, m_SdfSBSData, m_SdfSBSDataF);

    auto t5 = std::chrono::high_resolution_clock::now();
    float time_1 = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    float time_2 = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
    float time_3 = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();
    float time_4 = std::chrono::duration_cast<std::chrono::milliseconds>(t5 - t4).count();
    float time = time_1 + time_2 + time_3 + time_4;
    avg_time[0] += time_1;
    avg_time[1] += time_2;
    avg_time[2] += time_3;
    avg_time[3] += time_4;
    avg_time[4] += time;

    if (preset.debug_print && iter % preset.debug_print_interval == 0)
    {
      int loss_count = 0;
      float loss_sum = 0;
      float loss_max = -1e6;
      float loss_min = 1e6;
      for (int l_i = 0; l_i < images_count; l_i++)
      {
        if (losses[l_i] >= 0)
        {
          loss_count++;
          loss_sum += losses[l_i];
          loss_max = std::max(loss_max, losses[l_i]);
          loss_min = std::min(loss_min, losses[l_i]);
        }
      }
      loss_sum /= loss_count;
      printf("Iter %4d: Loss+RegLoss: (%s%7.6f%s < %s%7.6f%s < %s%7.6f%s)+%7.6f;%7.1f + %5.1f + %5.1f + %6.1f = %7.1f ms/iter; ETA %.1fs\n",
              iter + iter_offset,
              compareLossStrings(loss_min, prev_loss.x, 6), loss_min, SPARSEDR_COL_0,
              compareLossStrings(loss_sum, prev_loss.y, 6), loss_sum, SPARSEDR_COL_0,
              compareLossStrings(loss_max, prev_loss.z, 6), loss_max, SPARSEDR_COL_0, reg_loss,
              time_1, time_2, time_3, time_4, time, (avg_time[4] / (iter+1) * (preset.opt_iterations - iter - 1)) / 1000.0f);
      fflush(stdout);
      prev_loss = { loss_min, loss_sum, loss_max };
    }

    if (false && preset.debug_print &&
        preset.debug_progress_images != DEBUG_PROGRESS_NONE &&
        iter % preset.debug_progress_interval == 0)
    {
      for (int image_id = 0; image_id < images_count; image_id++)
      {
        // TODO: make configurable
        bool in_current_batch = true;
        for (int i = 0; i < preset.image_batch_size; ++i)
          if (image_id == image_indices[i])
            in_current_batch = true;

        if (in_current_batch) // preset.debug_progress_images != DEBUG_PROGRESS_RAW &&
        {
          updateCamera(m_worldViewRef[image_id], m_projRef[image_id]);
          UpdateMembersPlainData();
          UpdateMembersVectorData();
          clear(m_width, m_height, "color");

          render(m_imageRes.data(), m_width, m_height, "color");
          LiteImage::SaveImage<float4>((metrics_dir+scene_name+"/"+std::to_string(image_id)+"/iter_"+std::to_string(iter + iter_offset)+"_"+std::to_string(image_id)+".png").c_str(), m_imageRes);
        }
      }
    }
  }

  printf(SPARSEDR_INFO("optimizationEpoch", "Average time (rendering + reg + optim + redist):  %7.1f  +  %5.1f  +  %5.1f  +  %6.1f  =  %7.1f  ms/iter\n"), avg_time[0] / m_preset_dr.opt_iterations,
                                                                                                                                                           avg_time[1] / m_preset_dr.opt_iterations,
                                                                                                                                                           avg_time[2] / m_preset_dr.opt_iterations,
                                                                                                                                                           avg_time[3] / m_preset_dr.opt_iterations,
                                                                                                                                                           avg_time[4] / m_preset_dr.opt_iterations);

  if (preset.debug_print) printf("\n");
  sbs.values_f = std::move(m_SdfSBSDataF);
  m_bricks_3D_map.clear();
  initBuffersDR(1);
}


float SparseDR::regularization(float *out_dLoss_dS, uint3 size_in, float *reg_array)
{
  SdfSBSHeader header = m_SdfSBSHeaders[0];
  uint32_t node_count = m_SdfSBSNodes.size();
  SdfSBSNode *  nodes = m_SdfSBSNodes.data();
  uint32_t *     data = m_SdfSBSData.data();
  float *      data_f = m_SdfSBSDataF.data();
  uint32_t v_size = header.brick_size + 1;
  float lambda = m_preset_dr.reg_lambda;
  float reg_loss = 0.f;

  const uint32_t N_in = size_in.x * size_in.y * size_in.z;
  const int3 axes_offsets{(int) (size_in.y * size_in.z), (int) size_in.z, 1};

  // Compute regularization loss

  // laplacian[i,j,k] = square(data[i,j,k] - (data[i,j,k-1] + data[i,j,k+1] +
  //                                          data[i,j-1,k] + data[i,j+1,k] +
  //                                          data[i-1,j,k] + data[i+1,j,k]) / 6);
  #pragma omp parallel for collapse(3)
  for (int i = 0; i < size_in.x; ++i)
    for (int j = 0; j < size_in.y; ++j)
      for (int k = 0; k < size_in.z; ++k)
      {
        int3 ind_in = { i, j, k };
        uint32_t ind_in_lin = ind_in.x * axes_offsets.x + ind_in.y * axes_offsets.y + ind_in.z;

        uint32_t x_neg = i >             0 ? ind_in_lin - axes_offsets.x : ind_in_lin;
        uint32_t x_pos = i < size_in.x - 1 ? ind_in_lin + axes_offsets.x : ind_in_lin;
        uint32_t y_neg = j >             0 ? ind_in_lin - axes_offsets.y : ind_in_lin;
        uint32_t y_pos = j < size_in.y - 1 ? ind_in_lin + axes_offsets.y : ind_in_lin;
        uint32_t z_neg = k >             0 ? ind_in_lin - axes_offsets.z : ind_in_lin;
        uint32_t z_pos = k < size_in.z - 1 ? ind_in_lin + axes_offsets.z : ind_in_lin;

        float val = 0.f;
        val += data_f[x_neg];
        val += data_f[x_pos];
        val += data_f[y_neg];
        val += data_f[y_pos];
        val += data_f[z_neg];
        val += data_f[z_pos];
        val /= -6;
        val += data_f[ind_in_lin];
        reg_array[ind_in_lin] = val;
        reg_loss += val;
      }


  // Compute regularization loss derivatives

  // for grid element c[i,j,k] and regularization array laplacian[i,j,k]:
  // dRegLoss_dData[i,j,k] = (2*laplacian[i,j,k]) + (2*laplacian[i,j,k-1]) / (-6) + (2*laplacian[i,j,k+1]) / (-6)
  //                                              + (2*laplacian[i,j-1,k]) / (-6) + (2*laplacian[i,j+1,k]) / (-6)
  //                                              + (2*laplacian[i-1,j,k]) / (-6) + (2*laplacian[i+1,j,k]) / (-6)

  // Same simplified:
  // dRegLoss_dData[i,j,k] = 2 * laplacian[i,j,k] - (1/3) * (laplacian[i,j,k-1]) + laplacian[i,j,k+1] +
  //                                                         laplacian[i,j-1,k]) + laplacian[i,j+1,k] +
  //                                                         laplacian[i-1,j,k]) + laplacian[i+1,j,k]);
  #pragma omp parallel for collapse(3)
  for (int i = 0; i < size_in.x; ++i)
    for (int j = 0; j < size_in.y; ++j)
      for (int k = 0; k < size_in.z; ++k)
      {
        int3 ind_in = { i, j, k };
        uint32_t ind_in_lin = ind_in.x * axes_offsets.x + ind_in.y * axes_offsets.y + ind_in.z;

        uint32_t x_neg = i >             0 ? ind_in_lin - axes_offsets.x : ind_in_lin;
        uint32_t x_pos = i < size_in.x - 1 ? ind_in_lin + axes_offsets.x : ind_in_lin;
        uint32_t y_neg = j >             0 ? ind_in_lin - axes_offsets.y : ind_in_lin;
        uint32_t y_pos = j < size_in.y - 1 ? ind_in_lin + axes_offsets.y : ind_in_lin;
        uint32_t z_neg = k >             0 ? ind_in_lin - axes_offsets.z : ind_in_lin;
        uint32_t z_pos = k < size_in.z - 1 ? ind_in_lin + axes_offsets.z : ind_in_lin;

        float val = 0.f;
        val += reg_array[x_neg];
        val += reg_array[x_pos];
        val += reg_array[y_neg];
        val += reg_array[y_pos];
        val += reg_array[z_neg];
        val += reg_array[z_pos];
        val /= -3;
        val += 2 * reg_array[ind_in_lin];
        out_dLoss_dS[ind_in_lin] += lambda * reg_loss * val; // lambda * loss * dLoss_dValues
      }

  return reg_loss;
}

void SparseDR::mapBricks3D(uint32_t sbs_id, uint32_t lod, bool surface_bricks_only)
{
  SdfSBSNode *sbs_nodes = m_SdfSBSNodes.data() + m_SdfSBSRoots[sbs_id];
  const uint32_t v_size = m_SdfSBSHeaders[sbs_id].brick_size + 1;
  const uint32_t nodes_end   = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size()) - m_SdfSBSRoots[sbs_id];
  const uint32_t dist_offset = m_SdfSBSData[sbs_nodes[0].data_offset];

  m_bricks_3D_map.clear();
  for (uint32_t n = 0u; n < nodes_end; ++n)
  {
    sbs_nodes[n]._pad = 0u;
    if ((sbs_nodes[n].pos_z_lod_size & 0xffffu) == lod)
    {
      const int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                             int(sbs_nodes[n].pos_xy & 0xffffu),
                             int(sbs_nodes[n].pos_z_lod_size >> 16) };

      bool val_neg = !surface_bricks_only, val_pos = !surface_bricks_only;
      if (surface_bricks_only)
        for (int i = 0; i < v_size*v_size*v_size; ++i)
        {
          const uint32_t ind1d = m_SdfSBSData [sbs_nodes[n].data_offset + i];
          const float   valuef = m_SdfSBSDataF[ind1d];

          m_sparse_grid[ind1d - dist_offset] = valuef;
          val_neg |= valuef <= 0.f;
          val_pos |= valuef >= 0.f;
        }
      if (val_neg && val_pos)
      {
        m_bricks_3D_map[base_index] = n;
        sbs_nodes[n]._pad = SBS_NODE_PROCESS;
      }
    }
  }

  // #pragma omp parallel for
  for (uint32_t n = 0u; n < nodes_end; ++n)
  {
    if (sbs_nodes[n]._pad & SBS_NODE_PROCESS)
    {
      const int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                             int(sbs_nodes[n].pos_xy & 0xffffu),
                             int(sbs_nodes[n].pos_z_lod_size >> 16) };

      for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
          for (int k = -1; k <= 1; ++k)
          {
            const uint32_t bit_index = (i+1) * 9 + (j+1) * 3 + (k+1);
            const auto neighbour = m_bricks_3D_map.find(base_index + int3(i,j,k));
            if (neighbour != m_bricks_3D_map.end())
              sbs_nodes[n]._pad |= uint32_t((sbs_nodes[neighbour->second]._pad & SBS_NODE_PROCESS) != 0) << bit_index;
          }
    }
  }
}
// returns valuesf_id
uint32_t SparseDR::findNeighbourValue(int3 brick_id3d, int3 dist_id3d, uint32_t nodes_offset, uint32_t n_id, uint32_t v_size)
{
  uint32_t n_brick_id = m_bricks_3D_map[brick_id3d];
  int3 neighbour{dist_id3d};
  neighbour[n_id>>1] += (n_id&1) ? 1 : -1;

  // Find neighbour distance value
  if (neighbour.x < 0 || neighbour.x >= v_size ||
      neighbour.y < 0 || neighbour.y >= v_size ||
      neighbour.z < 0 || neighbour.z >= v_size)
  {
    int3 curr_brick_offset{};
    if (neighbour.x <  (int)      0) curr_brick_offset.x = -1;
    if (neighbour.x >= (int) v_size) curr_brick_offset.x =  1;
    if (neighbour.y <  (int)      0) curr_brick_offset.y = -1;
    if (neighbour.y >= (int) v_size) curr_brick_offset.y =  1;
    if (neighbour.z <  (int)      0) curr_brick_offset.z = -1;
    if (neighbour.z >= (int) v_size) curr_brick_offset.z =  1;

    neighbour -= curr_brick_offset * (v_size-1);
    n_brick_id = m_bricks_3D_map.find(brick_id3d + curr_brick_offset) != m_bricks_3D_map.end() ? m_bricks_3D_map.at(brick_id3d + curr_brick_offset) : UINT32_MAX;
    for (int n_dim = 0; n_brick_id == UINT32_MAX && n_dim < 3; ++n_dim)
    {
      if (neighbour[n_dim] == 0)
      {
        int3 offs{};
        offs[n_dim] = -1;
        n_brick_id = m_bricks_3D_map.find(brick_id3d + curr_brick_offset + offs) != m_bricks_3D_map.end() ? m_bricks_3D_map.at(brick_id3d + curr_brick_offset + offs) : UINT32_MAX;
        if (n_brick_id != UINT32_MAX)
          neighbour[n_dim] = v_size-1;
      }
      else if (neighbour[n_dim] == v_size-1)
      {
        int3 offs{};
        offs[n_dim] = 1;
        n_brick_id = m_bricks_3D_map.find(brick_id3d + curr_brick_offset + offs) != m_bricks_3D_map.end() ? m_bricks_3D_map.at(brick_id3d + curr_brick_offset + offs) : UINT32_MAX;
        if (n_brick_id != UINT32_MAX)
          neighbour[n_dim] = 0;
      }
    }
  }
  if (n_brick_id != UINT32_MAX)
    n_brick_id = m_SdfSBSData[m_SdfSBSNodes[n_brick_id + nodes_offset].data_offset + (neighbour.x*v_size*v_size + neighbour.y*v_size + neighbour.z)];
  return n_brick_id;
}

float SparseDR::regularizeSBS(uint32_t sbs_id)
{
  const SdfSBSHeader sbs_header = m_SdfSBSHeaders[sbs_id];
  const SdfSBSNode   *sbs_nodes = m_SdfSBSNodes.data() + m_SdfSBSRoots[sbs_id];
  const uint32_t v_size = sbs_header.brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size()) - nodes_offset;
  const uint32_t dist_offset  = m_SdfSBSData[sbs_nodes->data_offset];
  const uint32_t dist_end     = m_SdfSBSData[sbs_nodes->data_offset + v_size*v_size*v_size];
  const float lambda = m_preset_dr.reg_lambda;
  float reg_loss = 0.f;

  m_sparse_grid.resize(dist_end - dist_offset); // TODO: move to initBuffers
  // std::fill(m_sparse_grid.begin(), m_sparse_grid.end(), 0.f);

  #pragma omp parallel for reduction(+:reg_loss)
  for (uint32_t n = 0; n < nodes_end; ++n)
  {
    if (sbs_nodes[n]._pad & SBS_NODE_PROCESS)
    {
      int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                       int(sbs_nodes[n].pos_xy & 0xffffu),
                       int(sbs_nodes[n].pos_z_lod_size >> 16) };

      for (int i = 0; i < v_size; ++i)
        for (int j = 0; j < v_size; ++j)
          for (int k = 0; k < v_size; ++k)
          {
            const uint32_t ind1d = m_SdfSBSData [sbs_nodes[n].data_offset + (i * v_size*v_size + j * v_size + k)];
            const float   valuef = m_SdfSBSDataF[ind1d];
            uint32_t mask = 0u;

            if (i+1 == v_size || j+1 == v_size || k+1 == v_size)
              mask = sbs_nodes[n]._pad & getNeighborInfoMask(int4(i,j,k,v_size-1));

            if (mask == 0u) // the value must be handled in this brick
            {
              float sum_value = 0.f;
              for (int n_id = 0; n_id < 6; ++n_id)
              {
                uint32_t valuesf_offs = findNeighbourValue(base_index, {i,j,k}, nodes_offset, n_id, v_size);
                sum_value += valuesf_offs != UINT32_MAX ? m_SdfSBSDataF[valuesf_offs] : valuef;
              }
              sum_value /= -6.f;
              sum_value += valuef;
              m_sparse_grid[ind1d - dist_offset] = sum_value;
              reg_loss += sum_value * sum_value;
            }
          }
    }
  }


  #pragma omp parallel for
  for (uint32_t n = 0; n < nodes_end; ++n)
  {
    if (sbs_nodes[n]._pad & SBS_NODE_PROCESS)
    {
      const int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                             int(sbs_nodes[n].pos_xy & 0xffffu),
                             int(sbs_nodes[n].pos_z_lod_size >> 16) };

      for (int i = 0; i < v_size; ++i)
        for (int j = 0; j < v_size; ++j)
          for (int k = 0; k < v_size; ++k)
          {
            const uint32_t ind1d = m_SdfSBSData [sbs_nodes[n].data_offset + (i * v_size*v_size + j * v_size + k)] - dist_offset;
            const float   valuef = m_sparse_grid[ind1d];
            uint32_t mask = 0u;

            if (i+1 == v_size || j+1 == v_size || k+1 == v_size)
              mask = sbs_nodes[n]._pad & getNeighborInfoMask(int4(i,j,k,v_size-1));

            if (mask == 0u) // the value must be handled in this brick
            {
              float sum_value = 0.f;
              for (int n_id = 0; n_id < 6; ++n_id)
              {
                uint32_t valuesf_offs = findNeighbourValue(base_index, {i,j,k}, nodes_offset, n_id, v_size);
                sum_value += valuesf_offs != UINT32_MAX ? m_sparse_grid[valuesf_offs - dist_offset] : valuef;
              }
              sum_value /= -3;
              sum_value += 2*valuef;
              m_dLossSum[ind1d] += lambda * reg_loss * sum_value;
            }
          }
    }
  }
  return reg_loss;
}


float redistSolveEikonal(float3 axes_mins, float dist_spacing)
{
  float3 m = axes_mins;
  float  h = dist_spacing;

  // Sort m in ascending order
  if (m.x > m.y)
    std::swap(m.x, m.y);
  if (m.x > m.z)
    std::swap(m.x, m.z);
  if (m.y > m.z)
    std::swap(m.y, m.z);

  float dist_new = m.x + h;
  if (dist_new > m.y)
  {
    float m_sum = m.x + m.y;
    dist_new = (m_sum + std::sqrt(2 * h * h - (m.x - m.y) * (m.x - m.y))) * 0.5f;

    if (dist_new > m.z)
    {
      m_sum += m.z;
      dist_new = (m_sum + std::sqrt(m_sum * m_sum - 3.f * (m.x * m.x + m.y * m.y + m.z * m.z - h * h))) / 3.f;
    }
  }
  return dist_new;
}


void redistance(float *dist_in, uint3 size_in, float dist_spacing, uint32_t num_iters, float *dist_bord, bool *frozen)
{
  const uint32_t N_in = size_in.x * size_in.y * size_in.z;
  const int3 axes_offsets{(int) (size_in.y * size_in.z), (int) size_in.z, 1};
  const int3 sweep_offsets[4] = { {0,0,0}, {0, (int)size_in.y - 1, 0}, {0, 0, (int)size_in.z - 1}, {(int)size_in.x - 1, 0, 0} };
  bool *updated_values = new bool[N_in]{};

  const float Infin = 1e38f;
  #pragma omp parallel for collapse(3)
  for (int i = 0; i < size_in.x; ++i)
    for (int j = 0; j < size_in.y; ++j)
      for (int k = 0; k < size_in.z; ++k)
      {
        int3 ind_in = { i, j, k };
        uint32_t ind_in_lin = ind_in.x * axes_offsets.x + ind_in.y * axes_offsets.y + ind_in.z;

        frozen[ind_in_lin] = false;

        // Initialize with a big value
        float dist_val = dist_in[ind_in_lin];
        dist_bord[ind_in_lin] = dist_val > 0.f ? BIG_REDIST_CONST : -BIG_REDIST_CONST;

        // Surface itself is not moved
        if (dist_val == 0.f)
        {
          frozen[ind_in_lin] = true;
          dist_bord[ind_in_lin] = 0.f;
        }

        // Also freeze if a surface is between this node and any of its neighbours
        else
        {
          float3 ldistance{0.f};
          bool close_to_surface = false;

          for (int dim = 0; dim < 3; ++dim)
            for (int offset_sign = -1; offset_sign < 2; offset_sign += 2)
            {
              int3 neighbour = ind_in;
              neighbour[dim] += offset_sign;

              if (neighbour.x >= 0 && neighbour.x < size_in.x &&
                  neighbour.y >= 0 && neighbour.y < size_in.y &&
                  neighbour.z >= 0 && neighbour.z < size_in.z)
              {
                float n_val = dist_in[neighbour.x * axes_offsets.x +
                                      neighbour.y * axes_offsets.y +
                                      neighbour.z];
                if (n_val * dist_val < 0)
                {
                  // calculate the distance to the surface
                  close_to_surface = true;
                  float d = dist_spacing * dist_val / (dist_val - n_val);
                  if (ldistance[dim] == 0.f || d < ldistance[dim])
                    ldistance[dim] = d;

                  frozen[ind_in_lin] = true;
                }
              }
            }

          if (close_to_surface)
          {
            float dsum = 0;
            for (int dim=0; dim < 3; dim++)
              if (ldistance[dim] > 0.f)
                dsum += 1.f / ldistance[dim] / ldistance[dim];

            dist_val = dist_val < 0.f ? -sqrt(1.f / dsum) : sqrt(1.f / dsum);
            dist_bord[ind_in_lin] = dist_val;
          }
        }
      }


  // Update loop

  const int max_level = size_in.x + size_in.y + size_in.z - 3;
  bool has_updatable_values = true;
  uint32_t iters_num = 0;

  while (has_updatable_values)
  {
    iters_num += 1;
    has_updatable_values = false;
    for (int ordering = 0; ordering < 8; ++ordering)
    {
      int start, end, step;
      int3 curr_offset = sweep_offsets[ordering & 3];
      if (ordering == 1 || ordering == 4 || ordering == 6 || ordering == 7)
      {
        start = max_level;
        end   = -1;
        step  = -1;
      }
      else
      {
        start = 0;
        end   = max_level + 1;
        step  = 1;
      }

      for (int level = start; level != end; level += step)
      {
        int xs = std::max(0, level - int(size_in.y + size_in.z - 2));
        int ys = std::max(0, level - int(size_in.x + size_in.z - 2));
        int xe = std::min((int) size_in.x - 1, level);
        int ye = std::min((int) size_in.y - 1, level);
        int xr = xe - xs + 1;
        int yr = ye - ys + 1;

        #pragma omp parallel for collapse(2)
        for (int i = xs; i < xs + xr; ++i)
          for (int j = ys; j < ys + yr; ++j)
          {
            int k = level - i - j;
            if (k < 0 || k >= size_in.z) continue; // only k check is needed

            int3 ind_in = LiteMath::abs(int3{ i, j, k } - curr_offset);
            uint32_t ind_in_lin = ind_in.x * axes_offsets.x + ind_in.y * axes_offsets.y + ind_in.z;

            if (frozen[ind_in_lin]) continue;

            float3 axes_mins{BIG_REDIST_CONST};

            for (int dim = 0; dim < 3; ++dim)
            {
              if (ind_in[dim] > 0 && ind_in[dim] < size_in[dim] - 1)
              {
                axes_mins[dim] = dist_bord[ind_in_lin - axes_offsets[dim]];
                float dist_tmp = dist_bord[ind_in_lin + axes_offsets[dim]];
                if (std::abs(dist_tmp) < std::abs(axes_mins[dim]))
                  axes_mins[dim] = dist_tmp;
              }
              else if (ind_in[dim] >  0 && ind_in[dim] == size_in[dim] - 1)
                axes_mins[dim] = dist_bord[ind_in_lin - axes_offsets[dim]];
              else if (ind_in[dim] == 0 && ind_in[dim] <  size_in[dim] - 1)
                axes_mins[dim] = dist_bord[ind_in_lin + axes_offsets[dim]];
            }

            bool pos_part = axes_mins.x >= 0.f && axes_mins.y >= 0.f && axes_mins.z >= 0.f;
            axes_mins = abs(axes_mins);

            if (axes_mins.x < BIG_REDIST_CONST || axes_mins.y < BIG_REDIST_CONST || axes_mins.z < BIG_REDIST_CONST)
            {

              float val_before = dist_bord[ind_in_lin];
              if (pos_part)
              {
                dist_bord[ind_in_lin] = std::min( redistSolveEikonal(axes_mins, dist_spacing), val_before);
              }
              else
              {
                val_before = -std::abs(val_before);
                dist_bord[ind_in_lin] = std::max(-redistSolveEikonal(axes_mins, dist_spacing), val_before);
              }
              if (dist_bord[ind_in_lin] != val_before)
                updated_values[ind_in_lin] = true;
            }
          }
      }
    }
    // Is it a better loop exit condition?
    #pragma omp parallel for
    for (uint32_t upd_i = 0u; upd_i < N_in; ++upd_i)
    {
      bool noninit_value = BIG_REDIST_CONST == dist_bord[upd_i];
      if (noninit_value)
        has_updatable_values = true;
      frozen[upd_i] |= (!noninit_value && !updated_values[upd_i]);
      updated_values[upd_i] = false;
    }
  }

  // Copy dist_bord to dist_in (input array)

  #pragma omp parallel for collapse(3)
  for (int i = 0; i < size_in.x; ++i)
    for (int j = 0; j < size_in.y; ++j)
      for (int k = 0; k < size_in.z; ++k)
      {
        uint32_t ind_in_lin = i * axes_offsets.x + j * axes_offsets.y + k;
        dist_in[ind_in_lin] = dist_bord[ind_in_lin];
      }

  delete[] updated_values;
}



void SparseDR::redistInit(uint32_t sbs_id, float dist_spacing)
{
  const uint32_t v_size       = m_SdfSBSHeaders[sbs_id].brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size());
  const uint32_t dist_offset  = m_SdfSBSData[m_SdfSBSNodes[nodes_offset].data_offset];

  #pragma omp parallel for
  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if (m_SdfSBSNodes[n]._pad & SBS_NODE_PROCESS)
    {
      int3 base_index{ int(m_SdfSBSNodes[n].pos_xy >> 16),
                       int(m_SdfSBSNodes[n].pos_xy & 0xffffu),
                       int(m_SdfSBSNodes[n].pos_z_lod_size >> 16) };

      for (int i = 0; i < v_size; ++i)
        for (int j = 0; j < v_size; ++j)
          for (int k = 0; k < v_size; ++k)
          {
            const uint32_t brick_ind1d = i * v_size*v_size + j * v_size + k;
            const uint32_t ind1d = m_SdfSBSData[m_SdfSBSNodes[n].data_offset + brick_ind1d] - dist_offset;
            float valuef = m_SdfSBSDataF[ind1d + dist_offset];
            int4 mask_in(i,j,k,v_size-1);
            uint32_t mask = 0u;

            if (i+1 == v_size || j+1 == v_size || k+1 == v_size)
              mask = m_SdfSBSNodes[n]._pad & getNeighborInfoMask(mask_in);

            if (mask == 0u) // the value must be handled in this brick
            {
              m_frozen[ind1d] = true;
              m_sparse_grid[ind1d] = valuef;
              if (valuef != 0.f)
              {
                float3 ldistance{0.f};
                bool close_to_surface = false;
                m_frozen[ind1d] = false;
                m_sparse_grid[ind1d] = valuef > 0 ? BIG_REDIST_CONST : -BIG_REDIST_CONST;

                for (int n_id = 0; n_id < 6; ++n_id)
                {
                  uint32_t valuesf_offs = findNeighbourValue(base_index, {i,j,k}, nodes_offset, n_id, v_size);

                  if (valuesf_offs != UINT32_MAX)
                  {
                    float n_val = m_SdfSBSDataF[valuesf_offs];
                    if (n_val * valuef <= 0)
                    {
                      // calculate the distance to the surface
                      close_to_surface = true;
                      float d = dist_spacing * valuef / (valuef - n_val);
                      if (ldistance[n_id>>1] == 0.f || d < ldistance[n_id>>1])
                        ldistance[n_id>>1] = d;
                    }
                  }
                }

                if (close_to_surface)
                {
                  float dsum = 0;
                  for (int dim=0; dim < 3; dim++)
                    if (ldistance[dim] > 0.f)
                      dsum += 1.f / ldistance[dim] / ldistance[dim];

                  valuef = valuef < 0.f ? -sqrt(1.f / dsum) : sqrt(1.f / dsum);
                  m_sparse_grid[ind1d] = valuef;
                  m_frozen[ind1d] = true;
                }
              }
            }
          }
    }
  }
}

// Eikonal on sparse grid
bool SparseDR::redistUpdate(uint32_t sbs_id, float dist_spacing)
{
  const SdfSBSHeader sbs_header = m_SdfSBSHeaders[sbs_id];
  const uint32_t v_size = sbs_header.brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size());
  const uint32_t dist_offset  = m_SdfSBSData[m_SdfSBSNodes[nodes_offset].data_offset];

  bool has_updatable_values = false;
  for (int sweep_i = 0; sweep_i < 8; ++sweep_i) {
    has_updatable_values = false;
  #pragma omp parallel for shared(has_updatable_values)
  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if (m_SdfSBSNodes[n]._pad & SBS_NODE_PROCESS)
    {
      int3 base_index{ int(m_SdfSBSNodes[n].pos_xy >> 16),
                       int(m_SdfSBSNodes[n].pos_xy & 0xffffu),
                       int(m_SdfSBSNodes[n].pos_z_lod_size >> 16) };

      bool req_init = true, has_updated_values = true;
      while (req_init && has_updated_values)
      {
        req_init = false;
        has_updated_values = false;
        for (int i = 0; i < v_size; ++i)
          for (int j = 0; j < v_size; ++j)
            for (int k = 0; k < v_size; ++k)
            {
              const uint32_t brick_ind1d = i * v_size*v_size + j * v_size + k;
              const uint32_t ind1d = m_SdfSBSData[m_SdfSBSNodes[n].data_offset + brick_ind1d] - dist_offset;
              const float valuef = m_sparse_grid[ind1d];

              if (m_frozen[ind1d]) continue;

              const uint32_t ind1d_x1 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 0, v_size);
              const uint32_t ind1d_x2 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 1, v_size);
              const uint32_t ind1d_y1 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 2, v_size);
              const uint32_t ind1d_y2 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 3, v_size);
              const uint32_t ind1d_z1 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 4, v_size);
              const uint32_t ind1d_z2 = findNeighbourValue(base_index, {i,j,k}, nodes_offset, 5, v_size);
              float3 axes_mins{valuef};

              if (valuef > 0.f)
              {
                axes_mins.x = min(axes_mins.x, ind1d_x1 != -1 ? m_sparse_grid[ind1d_x1 - dist_offset] :  BIG_REDIST_CONST);
                axes_mins.x = min(axes_mins.x, ind1d_x2 != -1 ? m_sparse_grid[ind1d_x2 - dist_offset] :  BIG_REDIST_CONST);
                axes_mins.y = min(axes_mins.y, ind1d_y1 != -1 ? m_sparse_grid[ind1d_y1 - dist_offset] :  BIG_REDIST_CONST);
                axes_mins.y = min(axes_mins.y, ind1d_y2 != -1 ? m_sparse_grid[ind1d_y2 - dist_offset] :  BIG_REDIST_CONST);
                axes_mins.z = min(axes_mins.z, ind1d_z1 != -1 ? m_sparse_grid[ind1d_z1 - dist_offset] :  BIG_REDIST_CONST);
                axes_mins.z = min(axes_mins.z, ind1d_z2 != -1 ? m_sparse_grid[ind1d_z2 - dist_offset] :  BIG_REDIST_CONST);

                if (axes_mins.x < BIG_REDIST_CONST || axes_mins.y < BIG_REDIST_CONST || axes_mins.z < BIG_REDIST_CONST)
                  m_sparse_grid[ind1d] =  redistSolveEikonal(axes_mins, dist_spacing);
                req_init |= m_sparse_grid[ind1d] ==  BIG_REDIST_CONST;
              }
              if (valuef < 0.f)
              {
                axes_mins.x = max(axes_mins.x, ind1d_x1 != -1 ? m_sparse_grid[ind1d_x1 - dist_offset] : -BIG_REDIST_CONST);
                axes_mins.x = max(axes_mins.x, ind1d_x2 != -1 ? m_sparse_grid[ind1d_x2 - dist_offset] : -BIG_REDIST_CONST);
                axes_mins.y = max(axes_mins.y, ind1d_y1 != -1 ? m_sparse_grid[ind1d_y1 - dist_offset] : -BIG_REDIST_CONST);
                axes_mins.y = max(axes_mins.y, ind1d_y2 != -1 ? m_sparse_grid[ind1d_y2 - dist_offset] : -BIG_REDIST_CONST);
                axes_mins.z = max(axes_mins.z, ind1d_z1 != -1 ? m_sparse_grid[ind1d_z1 - dist_offset] : -BIG_REDIST_CONST);
                axes_mins.z = max(axes_mins.z, ind1d_z2 != -1 ? m_sparse_grid[ind1d_z2 - dist_offset] : -BIG_REDIST_CONST);

                axes_mins = LiteMath::abs(axes_mins);

                if (axes_mins.x < BIG_REDIST_CONST || axes_mins.y < BIG_REDIST_CONST || axes_mins.z < BIG_REDIST_CONST)
                  m_sparse_grid[ind1d] = -redistSolveEikonal(axes_mins, dist_spacing);
                req_init |= m_sparse_grid[ind1d] == -BIG_REDIST_CONST;
              }
              if (m_sparse_grid[ind1d] != valuef)
                has_updated_values = true;
            }
      }
      if (req_init) has_updatable_values = true;
    }
  }
  }
  return has_updatable_values;
}

// Note: 'out_arr' must have size (v_size^2). Returns dimension shuffling of out_arr (.y.z are 3d dimensions of 2d out_arr).
int3 SparseDR::getBrickSide(uint32_t node_index, uint32_t dist_offset, BrickNeighborType side, uint32_t v_size, float *out_arr)
{
  const int curr_dim_offset = side & (SIDE_XPOS | SIDE_YPOS | SIDE_ZPOS) ? v_size-1 : 0;
  const uint32_t data_offset = m_SdfSBSNodes[node_index].data_offset;

  int3 curr_dim{0,1,2};
  if (side & (SIDE_YNEG | SIDE_YPOS)) curr_dim = {1, 0, 2};
  if (side & (SIDE_ZNEG | SIDE_ZPOS)) curr_dim = {2, 0, 1};

  for (int i = 0; i < v_size; ++i)
    for (int j = 0; j < v_size; ++j)
    {
      int3 index{};
      index[curr_dim.x] += curr_dim_offset;
      index[curr_dim.y] += i;
      index[curr_dim.z] += j;

      out_arr[i * v_size + j] = m_sparse_grid[m_SdfSBSData[data_offset + (index.x*v_size*v_size + index.y*v_size + index.z)] - dist_offset];
    }

  return curr_dim;
}
// TODO: returning minmax sorted by absolute values may simplify code
// Note: the side must not have both initialized values and Big_const_value -
//       in this case noninit values must've been updated in redistUpdate from their neighbors.
float2 SparseDR::getBrickSideMinmax(uint32_t node_index, uint32_t dist_offset, BrickNeighborType side, uint32_t v_size)
{
  const int curr_dim_offset = side & (SIDE_XPOS | SIDE_YPOS | SIDE_ZPOS) ? v_size-1 : 0;
  const uint32_t data_offset = m_SdfSBSNodes[node_index].data_offset;

  int3 curr_dim{0,1,2};
  if (side & (SIDE_YNEG | SIDE_YPOS)) curr_dim = {1, 0, 2};
  if (side & (SIDE_ZNEG | SIDE_ZPOS)) curr_dim = {2, 0, 1};

  float res_min = BIG_REDIST_CONST+1, res_max = -BIG_REDIST_CONST-1;
  bool has_pos_bigconst = false, has_neg_bigconst = false;

  for (int i = 0; i < v_size; ++i)
    for (int j = 0; j < v_size; ++j)
    {
      int3 index{};
      index[curr_dim.x] += curr_dim_offset;
      index[curr_dim.y] += i;
      index[curr_dim.z] += j;

      float val_tmp = m_sparse_grid[m_SdfSBSData[data_offset + (index.x*v_size*v_size + index.y*v_size + index.z)] - dist_offset];
      res_min = std::min(res_min, val_tmp);
      res_max = std::max(res_max, val_tmp);

      has_neg_bigconst |= val_tmp <= -BIG_REDIST_CONST;
      has_pos_bigconst |= val_tmp >=  BIG_REDIST_CONST;
    }

  return {res_min, res_max};
}
// Must be multiplied by 'dist_spacing' to represent correct distance
float getBrickSideMaxDistance(int3 brick_ind1, int side_id1, int3 brick_ind2, int side_id2)
{
  const auto eq = brick_ind1 == brick_ind2;
  if (side_id1 != 0 && (brick_ind1.x > brick_ind2.x || (eq.x && side_id2 == 0))) brick_ind1.x += 1;
  if (side_id1 != 2 && (brick_ind1.y > brick_ind2.y || (eq.y && side_id2 == 2))) brick_ind1.y += 1;
  if (side_id1 != 4 && (brick_ind1.z > brick_ind2.z || (eq.z && side_id2 == 4))) brick_ind1.z += 1;
  if (side_id2 != 0 && (brick_ind2.x > brick_ind1.x || (eq.x && side_id1 != 1))) brick_ind2.x += 1;
  if (side_id2 != 2 && (brick_ind2.y > brick_ind1.y || (eq.y && side_id1 != 3))) brick_ind2.y += 1;
  if (side_id2 != 4 && (brick_ind2.z > brick_ind1.z || (eq.z && side_id1 != 5))) brick_ind2.z += 1;

  brick_ind1 -= brick_ind2;
  return sqrtf((float) dot(brick_ind1, brick_ind1));
}

void SparseDR::addNeighborInfo(uint32_t brick_id, uint32_t n_brick_id, int side_id, int n_side_id)
{
  // Add neighbor
  int neighbor_ind = -1;
  for (int n_bricks_i = 0; n_bricks_i < m_brick_neighbours[brick_id].size(); ++n_bricks_i)
  {
    if (m_brick_neighbours[brick_id][n_bricks_i].x == n_brick_id)
    {
      neighbor_ind = n_bricks_i;
      break;
    }
  }

  if (neighbor_ind == -1)
  {
    neighbor_ind = m_brick_neighbours[brick_id].size();
    m_brick_neighbours[brick_id].emplace_back(n_brick_id, -1u, -1u);
  }

  const uint32_t mask = 7 << (3*side_id);
  side_id   <<= (3*side_id);
  n_side_id <<= (3*side_id);
  m_brick_neighbours[brick_id][neighbor_ind].y = ((m_brick_neighbours[brick_id][neighbor_ind].y)&(~mask)) | (  side_id & mask);
  m_brick_neighbours[brick_id][neighbor_ind].z = ((m_brick_neighbours[brick_id][neighbor_ind].z)&(~mask)) | (n_side_id & mask);
}

// COB - cube of bricks
float SparseDR::checkCOBSideEdges(uint32_t n, uint32_t nodes_offset, uint32_t dist_offset, int rad, int dist_sign,
                        int j_coef, bool is_loop2, const int3 &search_center_ind, const int3 &dims,
                        const int3 &brick_min, const int3 &brick_max, float dist_spacing, uint32_t v_size)
{
  const int side_id = (dims.x << 1) + (j_coef == 1); // what side is checked for neighbors
  const int3 brick_id3d{ int(m_SdfSBSNodes[n].pos_xy >> 16),
                         int(m_SdfSBSNodes[n].pos_xy & 0xffffu),
                         int(m_SdfSBSNodes[n].pos_z_lod_size >> 16) };

  float res_threshold = dist_sign * BIG_REDIST_CONST; // used to update search radius


  for (int i_coef : {-1, 1})
  {
    // check borders for i
    int i = search_center_ind[dims.y] + i_coef*rad;
    if (i < brick_min[dims.y] || i > brick_max[dims.y])
      continue;

    // check borders for j and k
    int2 j_bound{search_center_ind[dims.x]};
    j_bound.y += j_coef*rad;
    j_bound = clamp(j_bound, brick_min[dims.x], brick_max[dims.x]);
    int2 k_bound{-rad + is_loop2, rad - is_loop2};
    k_bound += search_center_ind[dims.z];
    k_bound = clamp(k_bound, brick_min[dims.z], brick_max[dims.z]);

    for (int j = j_bound.x; j != j_bound.y; j += j_coef)
      for (int k = k_bound.x; k <= k_bound.y; ++k)
      {
        int3 n_brick_id3d;
        n_brick_id3d[dims.x] = j;
        n_brick_id3d[dims.y] = i;
        n_brick_id3d[dims.z] = k;

        uint32_t n_brick_id = m_bricks_3D_map.find(n_brick_id3d) != m_bricks_3D_map.end() ? m_bricks_3D_map.at(n_brick_id3d) : UINT32_MAX;
        if (n_brick_id != UINT32_MAX)
        {
          int n_side_id = (dims.y << 1) + (i_coef == -1); // what neighbor side to extrapolate from
          float2 tmp_minmax_dist = getBrickSideMinmax(n, dist_offset, BrickNeighborType(1 << n_side_id), v_size);
          if ((tmp_minmax_dist.x > 0 && dist_sign < 0) || (tmp_minmax_dist.y < 0 && dist_sign > 0)) // the side of the brick is beyond the object surface, don't use it
            continue;

          // printf("AddNeighbourInfo is called: to [%d,%d,%d : %d-%d] from [%d,%d,%d : %d-%d]\n", brick_id3d.x, brick_id3d.y, brick_id3d.z, side_id>>1, side_id&1, n_brick_id3d.x, n_brick_id3d.y, n_brick_id3d.z, n_side_id>>1, n_side_id&1);
          // fflush(stdout);
          addNeighborInfo(n, n_brick_id, side_id, n_side_id);
          float tmp_dist = dist_sign * getBrickSideMaxDistance(brick_id3d, side_id, n_brick_id3d, n_side_id) * dist_spacing;
          tmp_dist += tmp_dist > 0 ? tmp_minmax_dist.y : tmp_minmax_dist.x;
          if (abs(tmp_dist) < abs(res_threshold))
            res_threshold = tmp_dist;
        }
      }
  }

  return res_threshold;
}

void SparseDR::redistFindNeighbors(uint32_t sbs_id, float dist_spacing)
{
  const SdfSBSHeader sbs_header = m_SdfSBSHeaders[sbs_id];
  const uint32_t v_size = sbs_header.brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size());
  const uint32_t dist_offset  = m_SdfSBSData[m_SdfSBSNodes[nodes_offset].data_offset];

  int3 brick_min{(int)1e6}, brick_max{-1};
  for (const auto& brick : m_bricks_3D_map)
  {
    brick_min = min(brick_min, brick.first);
    brick_max = max(brick_max, brick.first);
  }

  const float inv_rad_dist = 1.f / ((v_size-1) * dist_spacing);
  const int max_radius = max(max(brick_max.x - brick_min.x, brick_max.y - brick_min.y), brick_max.z - brick_min.z);
  const int3 brick_offsets[] = {{-1,0,0}, {1,0,0}, {0,-1,0}, {0,1,0}, {0,0,-1}, {0,0,1}};

  // #pragma omp parallel for
  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if ((m_SdfSBSNodes[n]._pad & SBS_NODE_PROCESS) == 0) continue;

    const int3 base_index{ int(m_SdfSBSNodes[n].pos_xy >> 16),
                           int(m_SdfSBSNodes[n].pos_xy & 0xffffu),
                           int(m_SdfSBSNodes[n].pos_z_lod_size >> 16) };

    for (int side_id = 0; side_id < 6; ++side_id)
    {
      uint32_t n_brick_mask = 1 << ((brick_offsets[side_id].x+1)*9 + (brick_offsets[side_id].y+1)*3 + (brick_offsets[side_id].z+1));

      if ((m_SdfSBSNodes[n]._pad & n_brick_mask) == 0) // has no direct neighbour, find one
      {
        const float2 upd_side_minmax = getBrickSideMinmax(n, dist_offset, BrickNeighborType(1 << side_id), v_size); // minmax distances of updated side
        if (upd_side_minmax.x * upd_side_minmax.y <= 0.f) continue; // This side of brick has surface, it doesn't need an update

        const int dist_sign = upd_side_minmax.y < 0.f ? -1 : 1;
        const int3 search_center_ind = base_index + brick_offsets[side_id];
        int radius = min(max_radius, int(abs(dist_sign > 0 ? upd_side_minmax.y : upd_side_minmax.x) * inv_rad_dist));

        const int j_coef = side_id & 1 ? 1 : -1;
        int3 dims{1,0,2};
        if (side_id < 2) dims = {0,1,2};
        if (side_id > 3) dims = {2,0,1};

        if ((j_coef > 0 && base_index[dims.x] == brick_max[dims.x]) ||
            (j_coef < 0 && base_index[dims.x] == brick_min[dims.x]))
            continue; // no bricks to find

        for (int rad = 1; rad < radius; ++rad)
        {
          // loop 1: 'left' and 'right' half-edges
          float res_threshold = checkCOBSideEdges(n, nodes_offset, dist_offset, rad, dist_sign, j_coef, false, search_center_ind, dims, brick_min, brick_max, dist_spacing, v_size);
          radius = min(radius, abs((int)res_threshold));

          // loop 2: 'front' and 'back' half-edges
          res_threshold       = checkCOBSideEdges(n, nodes_offset, dist_offset, rad, dist_sign, j_coef,  true, search_center_ind, LiteMath::shuffle_xzy(dims), brick_min, brick_max, dist_spacing, v_size);

          // loop 3: 'top/bottom' edge
          int j = search_center_ind[dims.x] + j_coef*rad;
          if (j >= brick_min[dims.x] && j <= brick_max[dims.x])
          {
            int2 i_bound{-rad, rad}, k_bound{-rad, rad};
            i_bound += search_center_ind[dims.y];
            i_bound  = clamp(i_bound, brick_min[dims.y], brick_max[dims.y]);
            k_bound += search_center_ind[dims.z];
            k_bound  = clamp(k_bound, brick_min[dims.z], brick_max[dims.z]);

            for (int i = i_bound.x; i <= i_bound.y; ++i) // TODO: *this 2d loop* may be moved to a separate function, instead of checkCOBSideEdges
              for (int k = k_bound.x; k <= k_bound.y; ++k)
              {
                int3 n_brick_id3d;
                n_brick_id3d[dims.x] = j;
                n_brick_id3d[dims.y] = i;
                n_brick_id3d[dims.z] = k;

                uint32_t n_brick_id = m_bricks_3D_map.find(n_brick_id3d) != m_bricks_3D_map.end() ? m_bricks_3D_map.at(n_brick_id3d) : UINT32_MAX;
                if (n_brick_id != UINT32_MAX)
                {
                  int n_side_id = (dims.x << 1) + (j_coef == -1); // what neighbor side to extrapolate from
                  float2 tmp_minmax_dist = getBrickSideMinmax(n_brick_id, dist_offset, BrickNeighborType(1 << n_side_id), v_size);
                  if ((tmp_minmax_dist.x > 0 && dist_sign < 0) || (tmp_minmax_dist.y < 0 && dist_sign > 0)) // the side of the brick is beyond the object surface, don't use it
                    continue;

                  // printf("AddNeighbourInfo is called 2: to [%d,%d,%d : %d-%d] from [%d,%d,%d : %d-%d]\n", base_index.x, base_index.y, base_index.z, side_id>>1, side_id&1, n_brick_id3d.x, n_brick_id3d.y, n_brick_id3d.z, n_side_id>>1, n_side_id&1);
                  // fflush(stdout);
                  addNeighborInfo(n, n_brick_id, side_id, n_side_id);
                  float tmp_dist = dist_sign * getBrickSideMaxDistance(base_index, side_id, n_brick_id3d, n_side_id);
                  tmp_dist += tmp_dist > 0 ? tmp_minmax_dist.y : tmp_minmax_dist.x;
                  if (abs(tmp_dist) < abs(res_threshold))
                    res_threshold = tmp_dist;
                }
              }
          }
          radius = min(radius, abs((int)res_threshold));
        }
      }
    }
  }
}

bool SparseDR::redistExtrapolateSides(uint32_t nodes_offset, uint32_t dist_offset, uint32_t brick_id, uint32_t n_brick_id, uint32_t side_id, uint32_t n_side_id, float dist_spacing, uint32_t v_size)
{
  bool has_updated_values = false;
  const uint32_t v_size2 = v_size*v_size;
  float *side_from = new float[v_size2];

  int3 dims_from{getBrickSide(n_brick_id + nodes_offset, dist_offset, BrickNeighborType(1 << n_side_id), v_size, side_from)};

  int3 dims_to{1,0,2};
  if (side_id < 2) dims_to = {0,1,2};
  if (side_id > 3) dims_to = {2,0,1};

  uint32_t data_offset_to = m_SdfSBSNodes[  brick_id + nodes_offset].data_offset - dist_offset;

  // Getting side 3D ids to compute the distances between their values
  int3   brick_id3d{ int(m_SdfSBSNodes[  brick_id + nodes_offset].pos_xy >> 16),
                     int(m_SdfSBSNodes[  brick_id + nodes_offset].pos_xy & 0xffffu),
                     int(m_SdfSBSNodes[  brick_id + nodes_offset].pos_z_lod_size >> 16) };
  int3 n_brick_id3d{ int(m_SdfSBSNodes[n_brick_id + nodes_offset].pos_xy >> 16),
                     int(m_SdfSBSNodes[n_brick_id + nodes_offset].pos_xy & 0xffffu),
                     int(m_SdfSBSNodes[n_brick_id + nodes_offset].pos_z_lod_size >> 16) };

  if (  side_id & 1)   brick_id3d[dims_to.x  ] += 1;
  brick_id3d   *= v_size-1; // converting   brick_id3d to root node index (for the particular side of that brick)
  if (n_side_id & 1) n_brick_id3d[dims_from.x] += 1;
  n_brick_id3d *= v_size-1; // converting n_brick_id3d to root node index (for the particular side of that brick)

  // Extrapolation
  int dist_sign = m_sparse_grid[data_offset_to] < 0.f ? -1 : 1; // Note: if a side has distance zero or of both signs, then it shouldn't be here in the first place. So this check must be enough.
  // #pragma omp parallel for
  for (uint32_t id_to = 0u; id_to < v_size2; ++id_to)
  {
    int3 dist_id3d{};
    dist_id3d[dims_to.x] += side_id & 1;
    dist_id3d[dims_to.y] += id_to / v_size;
    dist_id3d[dims_to.z] += id_to % v_size;
    uint32_t dist_id = m_sparse_grid[data_offset_to + dist_id3d.x*v_size2 + dist_id3d.y*v_size + dist_id3d.z];
    dist_id3d += brick_id3d;

    if (m_frozen[data_offset_to]) continue;

    float dist_value_new = 0.f;
    // #pragma omp parallel for reduction(+: side_to_val)
    for (uint32_t id_from = 0u; id_from < v_size2; ++id_from)
    {
      int3 n_dist_id3d{n_brick_id3d - dist_id3d};
      n_dist_id3d[dims_from.y] += id_from / v_size;
      n_dist_id3d[dims_from.z] += id_from % v_size;
      float distance = sqrtf((float)dot(n_dist_id3d, n_dist_id3d)) * dist_spacing; // distance between values
      dist_value_new += dist_sign * distance + side_from[id_from];
    }
    dist_value_new /= v_size2;

    if (abs(m_sparse_grid[data_offset_to]) > abs(dist_value_new) && m_sparse_grid[data_offset_to] * dist_value_new >= 0.f)
    {
      m_sparse_grid[data_offset_to] = dist_value_new;
      has_updated_values = true;
    }
  }
  delete[] side_from;
  return has_updated_values;
}

// Correct values from neighbors by extrapolation
bool SparseDR::redistExtrapolate(uint32_t nodes_offset, uint32_t dist_offset, float dist_spacing, uint32_t v_size)
{
  bool has_updated_values = false;
  for (uint32_t brick_id = 0u; brick_id < m_brick_neighbours.size(); ++ brick_id)
  {
    // Extrapolate values from the neighbors found
    for (const auto& neighbour : m_brick_neighbours[brick_id])
    {
      for (int side_id = 0; side_id < 6; ++side_id)
      {
        uint32_t   side = (neighbour.y >> (3*side_id)) & 7;
        uint32_t n_side = (neighbour.z >> (3*side_id)) & 7;
        if (side != 7)
        {
          has_updated_values |= redistExtrapolateSides(nodes_offset, dist_offset, brick_id, neighbour.x, side, n_side, dist_spacing, v_size);
        }
      }
    }
  }

  return has_updated_values;
}

void RedistanceSurfaceSBS(SdfSBS &sbs, float dist_spacing, uint32_t lod)
{
  auto p_sparse_dr = CreateSparseDR(DEVICE_CPU);
  p_sparse_dr->setScene(sbs);
  p_sparse_dr->m_sparse_grid.resize(sbs.values_f.size());
  p_sparse_dr->mapBricks3D(0, lod);
  p_sparse_dr->redistanceSurfaceSBS(0, dist_spacing, lod);
  sbs.values_f = p_sparse_dr->m_SdfSBSDataF;
}

void RedistanceSBS(SdfSBS &sbs, float dist_spacing, uint32_t lod)
{
  auto p_sparse_dr = CreateSparseDR(DEVICE_CPU);
  p_sparse_dr->setScene(sbs);
  p_sparse_dr->m_sparse_grid.resize(sbs.values_f.size());
  p_sparse_dr->mapBricks3D(0, lod, false);
  p_sparse_dr->redistanceSBS(0, dist_spacing, lod);

  // uint32_t count_diff = 0u;
  // uint32_t all_dist = sbs.values[sbs.nodes[0].data_offset + (sbs.header.brick_size+1)*(sbs.header.brick_size+1)*(sbs.header.brick_size+1)];
  // float2 diff{99999.f, -1.f};
  // for (uint32_t i = 0u; i < sbs.values_f.size(); ++i)
  // {
  //   float curr_diff = abs(sbs.values_f[i] - p_sparse_dr->m_SdfSBSDataF[i]);
  //   diff.x = std::min(diff.x, curr_diff);
  //   diff.y = std::max(diff.y, curr_diff);
  //   if (curr_diff > 1e-5f) count_diff += 1;
  // }
  // printf("Diff > 1e-5: %d/%d; min = %f, max = %f\n", count_diff, all_dist, diff.x, diff.y);
  // fflush(stdout);
  sbs.values_f = p_sparse_dr->m_SdfSBSDataF;
}

// void SparseDR::redistanceSurfaceSBS(SdfSBS &grid, float dist_spacing, uint32_t lod)
// {
//   redistanceSurfaceSBS(grid.header, grid.nodes, 0, grid.nodes.size(), grid.values, grid.values_f, dist_spacing, lod);
// }

void SparseDR::redistanceSurfaceSBS(uint32_t sbs_id, float dist_spacing, uint32_t lod)
{
  const SdfSBSHeader sbs_header = m_SdfSBSHeaders[sbs_id];
  const SdfSBSNode   *sbs_nodes = m_SdfSBSNodes.data() + m_SdfSBSRoots[sbs_id];
  const uint32_t v_size = sbs_header.brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size()) - nodes_offset;
  const uint32_t dist_offset  = m_SdfSBSData[sbs_nodes->data_offset];
  const uint32_t dist_end     = m_SdfSBSData[sbs_nodes->data_offset + v_size*v_size*v_size];

  // Brick-local redistancing:
  #pragma omp parallel for
  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if (sbs_nodes[n]._pad & SBS_NODE_PROCESS)
    {
      int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                       int(sbs_nodes[n].pos_xy & 0xffffu),
                       int(sbs_nodes[n].pos_z_lod_size >> 16) };

      std::vector<bool> frozen_bits((size_t)v_size*v_size*v_size, false);
      for (int i = 0; i < v_size; ++i)
        for (int j = 0; j < v_size; ++j)
          for (int k = 0; k < v_size; ++k)
          {
            const uint32_t brick_ind1d = i * v_size*v_size + j * v_size + k;
            const uint32_t ind1d = m_SdfSBSData[sbs_nodes[n].data_offset + brick_ind1d] - dist_offset;
            float valuef = m_SdfSBSDataF[ind1d + dist_offset];
            int4 mask_in(i,j,k,v_size-1);
            uint32_t mask = 0u;

            if (i+1 == v_size || j+1 == v_size || k+1 == v_size)
              mask = sbs_nodes[n]._pad & getNeighborInfoMask(mask_in);

            frozen_bits[brick_ind1d] = true;

            if (mask == 0u) // the value must be handled in this brick
            {
              m_sparse_grid[ind1d] = valuef;
              if (valuef != 0.f)
              {
                float3 ldistance{0.f};
                bool close_to_surface = false;
                frozen_bits[brick_ind1d] = false;
                m_sparse_grid[ind1d] = valuef > 0 ? BIG_REDIST_CONST : -BIG_REDIST_CONST;

                for (int n_id = 0; n_id < 6; ++n_id)
                {
                  uint32_t valuesf_offs = findNeighbourValue(base_index, {i,j,k}, nodes_offset, n_id, v_size);

                  if (valuesf_offs != UINT32_MAX)
                  {
                    float n_val = m_SdfSBSDataF[valuesf_offs];
                    if (n_val * valuef <= 0)
                    {
                      // calculate the distance to the surface
                      close_to_surface = true;
                      float d = dist_spacing * valuef / (valuef - n_val);
                      if (ldistance[n_id>>1] == 0.f || d < ldistance[n_id>>1])
                        ldistance[n_id>>1] = d;
                    }
                  }
                }

                if (close_to_surface)
                {
                  float dsum = 0;
                  for (int dim=0; dim < 3; dim++)
                    if (ldistance[dim] > 0.f)
                      dsum += 1.f / ldistance[dim] / ldistance[dim];

                  valuef = valuef < 0.f ? -sqrt(1.f / dsum) : sqrt(1.f / dsum);
                  m_sparse_grid[ind1d] = valuef;
                  frozen_bits[brick_ind1d] = true;
                }
              }
            }
          }

      bool req_init = true;
      uint32_t tmp_iters = 3;
      while (req_init || tmp_iters)
      {
        if (!req_init) tmp_iters -= 1;
        req_init = false;
        for (int i = 0; i < v_size; ++i)
          for (int j = 0; j < v_size; ++j)
            for (int k = 0; k < v_size; ++k)
            {
              const uint32_t brick_ind1d = i * v_size*v_size + j * v_size + k;
              if (frozen_bits[brick_ind1d]) continue;

              const uint32_t ind1d = m_SdfSBSData[sbs_nodes[n].data_offset + brick_ind1d] - dist_offset;
              const float valuef = m_sparse_grid[ind1d];

              const uint32_t ind1d_x1 = i >        0 ? m_SdfSBSData[sbs_nodes[n].data_offset + ((i-1) * v_size*v_size +  j    * v_size + k  )] : -1;
              const uint32_t ind1d_x2 = i < v_size-1 ? m_SdfSBSData[sbs_nodes[n].data_offset + ((i+1) * v_size*v_size +  j    * v_size + k  )] : -1;
              const uint32_t ind1d_y1 = j >        0 ? m_SdfSBSData[sbs_nodes[n].data_offset + ( i    * v_size*v_size + (j-1) * v_size + k  )] : -1;
              const uint32_t ind1d_y2 = j < v_size-1 ? m_SdfSBSData[sbs_nodes[n].data_offset + ( i    * v_size*v_size + (j+1) * v_size + k  )] : -1;
              const uint32_t ind1d_z1 = k >        0 ? m_SdfSBSData[sbs_nodes[n].data_offset + ( i    * v_size*v_size +  j    * v_size + k-1)] : -1;
              const uint32_t ind1d_z2 = k < v_size-1 ? m_SdfSBSData[sbs_nodes[n].data_offset + ( i    * v_size*v_size +  j    * v_size + k+1)] : -1;
              float3 axes_mins{valuef};

              if (valuef > 0.f)
              {
                axes_mins.x = min(axes_mins.x, ind1d_x1 != -1 ? m_sparse_grid[ind1d_x1] :  BIG_REDIST_CONST);
                axes_mins.x = min(axes_mins.x, ind1d_x2 != -1 ? m_sparse_grid[ind1d_x2] :  BIG_REDIST_CONST);
                axes_mins.y = min(axes_mins.y, ind1d_y1 != -1 ? m_sparse_grid[ind1d_y1] :  BIG_REDIST_CONST);
                axes_mins.y = min(axes_mins.y, ind1d_y2 != -1 ? m_sparse_grid[ind1d_y2] :  BIG_REDIST_CONST);
                axes_mins.z = min(axes_mins.z, ind1d_z1 != -1 ? m_sparse_grid[ind1d_z1] :  BIG_REDIST_CONST);
                axes_mins.z = min(axes_mins.z, ind1d_z2 != -1 ? m_sparse_grid[ind1d_z2] :  BIG_REDIST_CONST);

                if (axes_mins.x < BIG_REDIST_CONST || axes_mins.y < BIG_REDIST_CONST || axes_mins.z < BIG_REDIST_CONST)
                  m_sparse_grid[ind1d] =  redistSolveEikonal(axes_mins, dist_spacing);
                req_init = req_init || m_sparse_grid[ind1d] ==  BIG_REDIST_CONST;
              }
              if (valuef < 0.f)
              {
                axes_mins.x = max(axes_mins.x, ind1d_x1 != -1 ? m_sparse_grid[ind1d_x1] : -BIG_REDIST_CONST);
                axes_mins.x = max(axes_mins.x, ind1d_x2 != -1 ? m_sparse_grid[ind1d_x2] : -BIG_REDIST_CONST);
                axes_mins.y = max(axes_mins.y, ind1d_y1 != -1 ? m_sparse_grid[ind1d_y1] : -BIG_REDIST_CONST);
                axes_mins.y = max(axes_mins.y, ind1d_y2 != -1 ? m_sparse_grid[ind1d_y2] : -BIG_REDIST_CONST);
                axes_mins.z = max(axes_mins.z, ind1d_z1 != -1 ? m_sparse_grid[ind1d_z1] : -BIG_REDIST_CONST);
                axes_mins.z = max(axes_mins.z, ind1d_z2 != -1 ? m_sparse_grid[ind1d_z2] : -BIG_REDIST_CONST);

                axes_mins = LiteMath::abs(axes_mins);

                if (axes_mins.x < BIG_REDIST_CONST || axes_mins.y < BIG_REDIST_CONST || axes_mins.z < BIG_REDIST_CONST)
                  m_sparse_grid[ind1d] = -redistSolveEikonal(axes_mins, dist_spacing);
                req_init = req_init || m_sparse_grid[ind1d] == -BIG_REDIST_CONST;
              }
            }
      }
    }
  }


  #pragma omp parallel for
  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if ((sbs_nodes[n]._pad & SBS_NODE_PROCESS) == 0) continue;
    for (int i = 0; i < v_size*v_size*v_size; ++i)
    {
      const uint32_t ind1d = m_SdfSBSData[sbs_nodes[n].data_offset + i];
      m_SdfSBSDataF[ind1d] = m_sparse_grid[ind1d - dist_offset];
    }
  }
}

void SparseDR::redistanceSBS(uint32_t sbs_id, float dist_spacing, uint32_t lod)
{
  const SdfSBSHeader sbs_header = m_SdfSBSHeaders[sbs_id];
  const SdfSBSNode   *sbs_nodes = m_SdfSBSNodes.data() + m_SdfSBSRoots[sbs_id];
  const uint32_t v_size = sbs_header.brick_size + 1;
  const uint32_t nodes_offset = m_SdfSBSRoots[sbs_id];
  const uint32_t nodes_end    = (sbs_id+1 < m_SdfSBSRoots.size() ? m_SdfSBSRoots[sbs_id+1] : m_SdfSBSNodes.size()) - nodes_offset;
  const uint32_t dist_offset  = m_SdfSBSData[sbs_nodes->data_offset];
  const uint32_t dist_end     = m_SdfSBSData[sbs_nodes->data_offset + v_size*v_size*v_size];

  auto t2 = std::chrono::high_resolution_clock::now();

  m_frozen.resize(dist_end - dist_offset);
  m_brick_neighbours.resize(m_SdfSBSNodes.size(), {});

  redistInit(sbs_id, dist_spacing);
  auto t3 = std::chrono::high_resolution_clock::now();

  bool has_updatable_values = true;
  uint32_t iter = 0u;
  while (has_updatable_values)
  {
    auto t4 = std::chrono::high_resolution_clock::now();
    has_updatable_values = redistUpdate(sbs_id, dist_spacing);
    auto t5 = std::chrono::high_resolution_clock::now();
    auto t6 = t5;
    auto t7 = t5;
    auto t8 = t5;

    if (has_updatable_values || !iter)
    {
      if (!iter)
      {
        redistFindNeighbors(sbs_id, dist_spacing);
        t6 = std::chrono::high_resolution_clock::now();
      }
      t7 = std::chrono::high_resolution_clock::now();

      has_updatable_values = redistExtrapolate(nodes_offset, dist_offset, dist_spacing, v_size);
      t8 = std::chrono::high_resolution_clock::now();
    }
    // printf("Iter %d: upgrade = %ld, findNeighbors = %ld, extrapolate = %ld\n", 2-iters,
    //   std::chrono::duration_cast<std::chrono::milliseconds>(t5 - t4).count(),
    //   std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count(),
    //   std::chrono::duration_cast<std::chrono::milliseconds>(t8 - t7).count()
    // );
    // fflush(stdout);
    iter += 1;
  }

  #pragma omp parallel for
  for (uint32_t elem_i = 0u; elem_i < m_sparse_grid.size(); ++elem_i)
    m_SdfSBSDataF[elem_i + dist_offset] = m_sparse_grid[elem_i];
}



bool sparsifySBS(SdfSBS &grid, uint32_t brick_padding, uint32_t lod, bool copy_tex)
{
  return sparsifySBS(grid.header, grid.nodes, 0, grid.nodes.size(), grid.values, grid.values_f, brick_padding, lod, copy_tex);
}

// Returns 'true' if added new bricks: in this case redistancing is required afterwards.
bool sparsifySBS(const SdfSBSHeader &sbs_header, std::vector<SdfSBSNode> &sbs_nodes, uint32_t nodes_offset,
                 uint32_t nodes_end, std::vector<uint32_t> &sbs_values, std::vector<float> &sbs_values_f, uint32_t brick_padding, uint32_t lod, bool copy_tex)
{
  std::map<int3, uint32_t, CustomLessInt3> all_bricks, new_bricks;
  const uint32_t v_offset = sbs_header.brick_size;
  const uint32_t v_size = v_offset + 1u;
  const uint32_t v_size3 = v_size*v_size*v_size;
  const uint32_t values_offset = v_size3+8*copy_tex;
  int3 all_min{99999}, all_max{-1};
  int3 tmp_min, tmp_max;

  // Gather nodes info: 3d index and whether they have a surface or not
  for (uint32_t i = nodes_offset; i < nodes_end; ++i)
  {
    if ((sbs_nodes[i].pos_z_lod_size & 0xffffu) == lod)
    {
      int3 base_index{ int(sbs_nodes[i].pos_xy >> 16),
                       int(sbs_nodes[i].pos_xy & 0xffffu),
                       int(sbs_nodes[i].pos_z_lod_size >> 16) };

      const uint32_t data_offset = sbs_nodes[i].data_offset;
      bool has_neg = false, has_pos = false;
      for (uint32_t j = 0u; j < v_size3; ++j)
      {
        float val = sbs_values_f[sbs_values[data_offset + j]];
        has_neg |= val <= 0.f;
        has_pos |= val >= 0.f;
      }

      all_min = LiteMath::min(all_min, base_index);
      all_max = LiteMath::max(all_max, base_index);

      all_bricks[base_index] = i;
      if (has_pos && has_neg)
      {
        tmp_min = LiteMath::max(base_index-brick_padding, int3(       0));
        tmp_max = LiteMath::min(base_index+brick_padding, int3((int)lod));
        for (int n_i = tmp_min.x; n_i <= tmp_max.x; ++n_i)
          for (int n_j = tmp_min.y; n_j <= tmp_max.y; ++n_j)
            for (int n_k = tmp_min.z; n_k <= tmp_max.z; ++n_k)
                new_bricks[int3{n_i,n_j,n_k}];
      }
    }
  }
  uint32_t brick_id = 0u;
  for (auto &brick : new_bricks)
    brick.second = brick_id++;

  all_min = LiteMath::max(all_min-1, int3{       0});
  all_max = LiteMath::min(all_max+1, int3{int(lod)});


  std::vector<uint32_t> new_values;
  std::vector<float> new_values_f;
  new_values_f.resize(fillSBSValues(new_bricks, new_values, v_size, all_min, all_max), 1.f);
  sbs_nodes.resize(new_bricks.size());

  bool has_new_bricks = false;
  for (const auto &brick : new_bricks)
  {
    if (all_bricks.find(brick.first) != all_bricks.end())
    {
      const uint32_t old_node_index = all_bricks.at(brick.first);
      // #pragma omp parallel for
      for (int i= 0; i < values_offset; ++i)
        new_values_f[new_values[brick.second*values_offset + i]] = sbs_values_f[sbs_values[old_node_index*values_offset+i]];
    }
    else has_new_bricks = true;

    sbs_nodes[brick.second].pos_xy         = (brick.first.x << 16) | brick.first.y;
    sbs_nodes[brick.second].pos_z_lod_size = (brick.first.z << 16) | lod;
    sbs_nodes[brick.second].data_offset    =  brick.second * values_offset;
  }

  sbs_values   = std::move(new_values);
  sbs_values_f = std::move(new_values_f);
  return has_new_bricks;
}

void upsampleSBS(SdfSBS &grid, uint32_t lod, bool copy_tex)
{
  upsampleSBS(grid.header, grid.nodes, 0, grid.nodes.size(), grid.values, grid.values_f, lod, copy_tex);
}


struct SBSNodeValuesInfo
{
  uint16_t bricksIn, mergesIn;
  uint16_t bricksX , mergesX ;
  uint16_t bricksY , mergesY ;
  uint16_t bricksXY, mergesXY;
};

uint32_t getValueOffset(const uint3 &x_layer_info, const SBSNodeValuesInfo &last_line_info, const SBSNodeValuesInfo &curr_line_info,
                        const SBSNodeValuesInfo &curr_info_cumul, uint32_t v_size, int2 dist_xy)
{
  uint32_t res_offset = x_layer_info.x;

  if (dist_xy.x > 0)
  {
    // x offset (layer)
    res_offset += x_layer_info.z + x_layer_info.y * (dist_xy.x-1);

    // yz offset fot distance (x,0,0)
    res_offset +=  curr_info_cumul.bricksY  * v_size - curr_info_cumul.mergesY;
    res_offset += ( last_line_info.bricksIn * v_size -  last_line_info.mergesIn) * (v_size-2); // can be 0

    // yz offset for distance (x,y,0)
    if (dist_xy.y > 0)
    {
      // rest of y=0 line
      res_offset += (curr_line_info.bricksY - curr_info_cumul.bricksY) * v_size - (curr_line_info.mergesY - curr_info_cumul.mergesY);
      // additional y>0 lines (possibly 0)
      res_offset += (( curr_line_info.bricksIn - last_line_info.bricksIn) * v_size - ( curr_line_info.mergesIn - last_line_info.mergesIn)) * (dist_xy.y - 1);
      // y>0 offset
      res_offset +=  (curr_info_cumul.bricksIn - last_line_info.bricksIn) * v_size - (curr_info_cumul.mergesIn - last_line_info.mergesIn);
    }
  }
  else // if (dist_xy.x == 0) -> x offset is 0
  {
    // yz offset fot distance (0,0,0)
    res_offset +=  curr_info_cumul.bricksXY * v_size - curr_info_cumul.mergesXY;
    res_offset += ( last_line_info.bricksX  * v_size -  last_line_info.mergesX ) * (v_size-2); // can be 0

    // yz offset for (0,y,0)
    if (dist_xy.y > 0)
    {
      // rest of y=0 line
      res_offset += (curr_line_info.bricksXY - curr_info_cumul.bricksXY) * v_size - (curr_line_info.mergesXY - curr_info_cumul.mergesXY);
      // additional y>0 lines (possibly 0)
      res_offset += (( curr_line_info.bricksX - last_line_info.bricksX) * v_size - ( curr_line_info.mergesX - last_line_info.mergesX)) * (dist_xy.y - 1);
      // y>0 offset
      res_offset +=  (curr_info_cumul.bricksX - last_line_info.bricksX) * v_size - (curr_info_cumul.mergesX - last_line_info.mergesX);
    }
  }
  return res_offset;
}
// returns 'values_f' size
uint32_t fillSBSValues(const std::map<int3, uint32_t, CustomLessInt3> &bricks_3D_map, std::vector<uint32_t> &sbs_values, uint32_t v_size, int3 all_min, int3 all_max)
{
  const uint32_t v_size3 = v_size*v_size*v_size;
  const uint32_t brick_values_offset = v_size*v_size*v_size+8;
  uint3 x_layer_info{}, x_layer_info_col{}; // '.x' - values_offset; '.y' - internal_layer_size; '.z' - border_layer_size;
  std::vector<SBSNodeValuesInfo> lines_info_cumul;
  lines_info_cumul.resize(all_max.y+3-all_min.y, SBSNodeValuesInfo{0,0,0,0,0,0,0,0});
  sbs_values.resize(bricks_3D_map.size() * brick_values_offset);

  for (int i = all_min.x; i < all_max.x+2; ++i)
  {
    x_layer_info.y = 0u;
    x_layer_info.z = 0u;
    x_layer_info_col.y = 0.f;
    x_layer_info_col.z = 0.f;
    bool has_brick_in, has_brick_x, has_brick_y, has_brick_xy;

    SBSNodeValuesInfo curr_counts_cumul{0,0,0,0,0,0,0,0};
    for (int j = all_min.y; j < all_max.y+2; ++j)
    {
      has_brick_in = has_brick_x = has_brick_y = has_brick_xy = false;

      for (int k = all_min.z; k < all_max.z+1; ++k)
      {
        uint4 potential_merges{has_brick_in, has_brick_x, has_brick_y, has_brick_xy};
        has_brick_in = bricks_3D_map.find({i  ,j  , k}) != bricks_3D_map.end();
        has_brick_x  = bricks_3D_map.find({i-1,j  , k}) != bricks_3D_map.end();
        has_brick_y  = bricks_3D_map.find({i  ,j-1, k}) != bricks_3D_map.end();
        has_brick_xy = bricks_3D_map.find({i-1,j-1, k}) != bricks_3D_map.end();
        has_brick_x  = has_brick_in || has_brick_x;
        has_brick_y  = has_brick_in || has_brick_y;
        has_brick_xy = has_brick_xy || has_brick_x || has_brick_y;

        curr_counts_cumul.mergesIn += has_brick_in && potential_merges.x;
        curr_counts_cumul.mergesX  += has_brick_x  && potential_merges.y;
        curr_counts_cumul.mergesY  += has_brick_y  && potential_merges.z;
        curr_counts_cumul.mergesXY += has_brick_xy && potential_merges.w;
        curr_counts_cumul.bricksIn += has_brick_in;
        curr_counts_cumul.bricksX  += has_brick_x ;
        curr_counts_cumul.bricksY  += has_brick_y ;
        curr_counts_cumul.bricksXY += has_brick_xy;
      }
      lines_info_cumul[j+1 - all_min.y] = curr_counts_cumul;
    }

    x_layer_info.y =  curr_counts_cumul.bricksY  * v_size - curr_counts_cumul.mergesY +
                     (curr_counts_cumul.bricksIn * v_size - curr_counts_cumul.mergesIn) * (v_size-2);
    x_layer_info.z =  curr_counts_cumul.bricksXY * v_size - curr_counts_cumul.mergesXY +
                     (curr_counts_cumul.bricksX  * v_size - curr_counts_cumul.mergesX ) * (v_size-2);
    x_layer_info_col.z = curr_counts_cumul.bricksXY * 2 - curr_counts_cumul.mergesXY;

    // Write distances (<v_size-1, *, *) for bricks (i,*,*) and distances (v_size-1, *, *) for bricks (i-1,*,*)
    curr_counts_cumul = SBSNodeValuesInfo{0,0,0,0,0,0,0,0};
    for (int j = all_min.y; j < all_max.y+2; ++j)
    {
      has_brick_in = has_brick_x = has_brick_y = has_brick_xy = false;

      for (int k = all_min.z; k < all_max.z+1; ++k)
      {
        uint4 potential_merges{has_brick_in, has_brick_x, has_brick_y, has_brick_xy};
        has_brick_in = bricks_3D_map.find({i  ,j  , k}) != bricks_3D_map.end();
        has_brick_x  = bricks_3D_map.find({i-1,j  , k}) != bricks_3D_map.end();
        has_brick_y  = bricks_3D_map.find({i  ,j-1, k}) != bricks_3D_map.end();
        has_brick_xy = bricks_3D_map.find({i-1,j-1, k}) != bricks_3D_map.end();
        has_brick_x  = has_brick_in || has_brick_x;
        has_brick_y  = has_brick_in || has_brick_y;
        has_brick_xy = has_brick_xy || has_brick_x || has_brick_y;

        curr_counts_cumul.mergesIn += has_brick_in && potential_merges.x;
        curr_counts_cumul.mergesX  += has_brick_x  && potential_merges.y;
        curr_counts_cumul.mergesY  += has_brick_y  && potential_merges.z;
        curr_counts_cumul.mergesXY += has_brick_xy && potential_merges.w;

        if (has_brick_in)
        {
          const uint32_t brick_offset = bricks_3D_map.at({i,j,k}) * brick_values_offset;
          for (int d_i = 0; d_i < v_size-1; ++d_i)
            for (int d_j = 0; d_j < v_size-1; ++d_j)
            {
              uint32_t offset_di_dj = getValueOffset(x_layer_info, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, v_size, {d_i, d_j});
              uint32_t index_offset = d_i * (v_size*v_size) + d_j * v_size;
              for (int d_k = 0; d_k < v_size; ++d_k)
                sbs_values[brick_offset + index_offset + d_k] = offset_di_dj + d_k;
            }
          uint32_t offset_di_dj_color = getValueOffset(x_layer_info_col, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, 2, {0,0});
          sbs_values[brick_offset + v_size3  ] = (offset_di_dj_color  )*3;
          sbs_values[brick_offset + v_size3+1] = (offset_di_dj_color+1)*3;
        }
        if (bricks_3D_map.find({i-1,j, k}) != bricks_3D_map.end())
        {
          const uint32_t brick_offset = bricks_3D_map.at({i-1,j,k}) * brick_values_offset;
          for (int d_j = 0; d_j < v_size; ++d_j)
          {
            uint32_t offset_di_dj = getValueOffset(x_layer_info, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, v_size, {0, d_j});
            uint32_t index_offset = (v_size-1) * (v_size*v_size) + d_j * v_size;
            for (int d_k = 0; d_k < v_size; ++d_k)
              sbs_values[brick_offset + index_offset + d_k] = offset_di_dj + d_k;
          }
          uint32_t offset_di_dj_color = getValueOffset(x_layer_info_col, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, 2, {0,0});
          sbs_values[brick_offset + v_size3+4] = (offset_di_dj_color  )*3;
          sbs_values[brick_offset + v_size3+5] = (offset_di_dj_color+1)*3;
        }
        if (bricks_3D_map.find({i,j-1, k}) != bricks_3D_map.end())
        {
          const uint32_t brick_offset = bricks_3D_map.at({i,j-1,k}) * brick_values_offset;
          for (int d_i = 0; d_i < v_size-1; ++d_i)
          {
            uint32_t offset_di_dj = getValueOffset(x_layer_info, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, v_size, {d_i, 0});
            uint32_t index_offset = d_i * (v_size*v_size) + (v_size-1) * v_size;
            for (int d_k = 0; d_k < v_size; ++d_k)
              sbs_values[brick_offset + index_offset + d_k] = offset_di_dj + d_k;
          }
          uint32_t offset_di_dj_color = getValueOffset(x_layer_info_col, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, 2, {0,0});
          sbs_values[brick_offset + v_size3+2] = (offset_di_dj_color  )*3;
          sbs_values[brick_offset + v_size3+3] = (offset_di_dj_color+1)*3;
        }
        if (bricks_3D_map.find({i-1,j-1, k}) != bricks_3D_map.end())
        {
          const uint32_t brick_offset = bricks_3D_map.at({i-1,j-1,k}) * brick_values_offset;

          uint32_t offset_di_dj = getValueOffset(x_layer_info, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, v_size, {0, 0});
          uint32_t index_offset = (v_size-1) * (v_size*v_size) + (v_size-1) * v_size;
          for (int d_k = 0; d_k < v_size; ++d_k)
            sbs_values[brick_offset + index_offset + d_k] = offset_di_dj + d_k;

          uint32_t offset_di_dj_color = getValueOffset(x_layer_info_col, lines_info_cumul[j - all_min.y], lines_info_cumul[j+1 - all_min.y], curr_counts_cumul, 2, {0,0});
          sbs_values[brick_offset + v_size3+6] = (offset_di_dj_color  )*3;
          sbs_values[brick_offset + v_size3+7] = (offset_di_dj_color+1)*3;
        }
        curr_counts_cumul.bricksIn += has_brick_in;
        curr_counts_cumul.bricksX  += has_brick_x ;
        curr_counts_cumul.bricksY  += has_brick_y ;
        curr_counts_cumul.bricksXY += has_brick_xy;
      }
    }

    x_layer_info.x     += x_layer_info.z + x_layer_info.y * (v_size-2);
    x_layer_info_col.x += x_layer_info_col.z;
  }
  for (uint32_t i = 0u; i < bricks_3D_map.size(); ++i)
  {
    for (int j = 0; j < 8; ++j)
      sbs_values[i*brick_values_offset + v_size3 + j] += x_layer_info.x;
  }
  return x_layer_info.x + x_layer_info_col.x*3;
}

// TODO: upsample colors
void upsampleSBS(const SdfSBSHeader &sbs_header, std::vector<SdfSBSNode> &sbs_nodes, uint32_t nodes_offset,
                 uint32_t nodes_end, std::vector<uint32_t> &sbs_values, std::vector<float> &sbs_values_f, uint32_t lod, bool copy_tex)
{
  std::map<int3, uint32_t, CustomLessInt3> old_bricks, new_bricks;
  int3 all_min{99999}, all_max{-1};
  const uint32_t v_offset = sbs_header.brick_size;
  const uint32_t v_size = v_offset  + 1u;
  const int3 axes_offsets{int(v_size*v_size), int(v_size), 1};

  // Gather nodes info: 3d index and whether they have a surface or not
  for (uint32_t i = nodes_offset; i < nodes_end; ++i)
  {
    if ((sbs_nodes[i].pos_z_lod_size & 0xffffu) == lod)
    {
      int3 base_index{ int(sbs_nodes[i].pos_xy >> 16),
                       int(sbs_nodes[i].pos_xy & 0xffffu),
                       int(sbs_nodes[i].pos_z_lod_size >> 16) };

      all_min = LiteMath::min(all_min, base_index);
      all_max = LiteMath::max(all_max, base_index);
      old_bricks[base_index] = sbs_nodes[i].data_offset; // Only 'data_offset' is used below. TODO: add 'data_offset' to 'all_bricks' in sparsifySBS()
    }
  }

  // Map new bricks to 1D array of nodes
  uint3 brick_counts{0u,0u,0u};
  for (int i = 2*all_min.x; i < 2*(all_max.x+1); ++i)
    for (int j = 2*all_min.y; j < 2*(all_max.y+1); ++j)
      for (int k = 2*all_min.z; k < 2*(all_max.z+1); ++k)
      {
        // Old brick
        const int3 obrick_id{ i>>1, j>>1, k>>1 };
        const int3 nbrick_id{ i,j,k };
        // printf("[%d,%d,%d] OB: %d,%d,%d -> NB: %d,%d,%d\n", i,j,k, obrick_id.x, obrick_id.y, obrick_id.z, nbrick_id.x, nbrick_id.y, nbrick_id.z);
        // fflush(stdout);
        if (old_bricks.find(obrick_id) != old_bricks.end()) // (old) 'obrick_id' exists
        {
          new_bricks[nbrick_id] = new_bricks.size();
        }
      }


  std::vector<uint32_t> new_values;
  std::vector< float> new_values_f;

  new_values_f.resize(fillSBSValues(new_bricks, new_values, v_size, 2*all_min, 2*(all_max+1)), 1.f);


  for (uint32_t n = nodes_offset; n < nodes_end; ++n)
  {
    if ((sbs_nodes[n].pos_z_lod_size & 0xffffu) != lod) continue;

    int3 base_index{ int(sbs_nodes[n].pos_xy >> 16),
                     int(sbs_nodes[n].pos_xy & 0xffffu),
                     int(sbs_nodes[n].pos_z_lod_size >> 16) };

    uint32_t offsets[8]{};
    for (int brick_id = 0; brick_id < 8; ++brick_id)
    {
      int3 brick_offsets{brick_id>>2,(brick_id>>1)&1,brick_id&1};
      brick_offsets = 2*base_index+brick_offsets;
      offsets[brick_id] = new_bricks.at(brick_offsets)*(v_size*v_size*v_size+8);
    }


    // #pragma omp parallel for collapse(3)
    for (int i = 0; i < 2*v_size-1; ++i)
      for (int j = 0; j < 2*v_size-1; ++j)
        for (int k = 0; k < 2*v_size-1; ++k)
        {
          uint32_t old_values_offset = sbs_nodes[n].data_offset;
          old_values_offset += (i>>1) * (v_size*v_size) + (j>>1) * (v_size) + (k>>1);

          int3 brick_offsets{int(i/v_size),int(j/v_size),int(k/v_size)};
          uint32_t new_values_f_offset = offsets[brick_offsets.x * 4 + brick_offsets.y * 2 + brick_offsets.z];
          new_values_f_offset += (i-brick_offsets.x*v_offset) * (v_size*v_size) +
                                 (j-brick_offsets.y*v_offset) * (v_size) +
                                 (k-brick_offsets.z*v_offset);
          new_values_f_offset = new_values[new_values_f_offset];

          bool new_x = i&1, new_y = j&1, new_z = k&1;
          int4 axes_2_1{new_x ? 0 : 1, new_z ? 2 : 1, new_y + new_z*2, new_x+new_y+new_z};

          float value_f = 0.f;
          switch (axes_2_1.w)
          {
            case 3:
              for (int old_i = 0; old_i < 8; ++old_i)
              {
                brick_offsets = int3( old_i>>2, (old_i>>1)&1, old_i&1 );
                value_f += sbs_values_f[ sbs_values[old_values_offset + brick_offsets.x*axes_offsets.x + brick_offsets.y*axes_offsets.y + brick_offsets.z*axes_offsets.z] ];
              }
              value_f *= 0.125f;
              break;
            case 2:
              for (int old_i = 0; old_i < 4; ++old_i)
              {
                brick_offsets = int3( old_i>>2, (old_i>>1)&1, old_i&1 );
                value_f += sbs_values_f[ sbs_values[old_values_offset + brick_offsets.y*axes_offsets[axes_2_1.x] + brick_offsets.z*axes_offsets[axes_2_1.y]] ];
              }
              value_f *= 0.25f;
              break;
            case 1:
              value_f += sbs_values_f[ sbs_values[old_values_offset] ];
              value_f += sbs_values_f[ sbs_values[old_values_offset + axes_offsets[axes_2_1.z]] ];
              value_f *= 0.5f;
              break;
            case 0:
              value_f  = sbs_values_f[ sbs_values[old_values_offset] ];
              break;
          }
          new_values_f[new_values_f_offset] = value_f;
        }
  }

  sbs_values   = std::move(new_values);
  sbs_values_f = std::move(new_values_f);

  sbs_nodes.resize(new_bricks.size());
  for (const auto &nbrick : new_bricks)
  {
    sbs_nodes[nbrick.second].pos_xy         = (nbrick.first.x << 16) | nbrick.first.y;
    sbs_nodes[nbrick.second].pos_z_lod_size = (nbrick.first.z << 16) | (lod<<1);
    sbs_nodes[nbrick.second].data_offset    =  nbrick.second * (v_size*v_size*v_size+8*copy_tex);
  }
}

float3x3 compareRedistancingMethods(const SdfSBS &dense_sbs, const SdfSBS &sparse_sbs, uint32_t lod)
{
  const uint32_t v_size = sparse_sbs.header.brick_size + 1;
  // abs, signed: mean, min, max
  float3 mean_minmax_s{0.f, BIG_REDIST_CONST, -BIG_REDIST_CONST};
  float3 mean_minmax_a{0.f, BIG_REDIST_CONST, -BIG_REDIST_CONST};
  uint32_t value_count = 0u;

  std::ofstream redist_txt("saves/test_spr_bricks_compare.txt");

  for (const auto &node : sparse_sbs.nodes)
  {
    if ((node.pos_z_lod_size & 0xffff) != lod)
      continue;

    redist_txt << '[' << (node.pos_xy >> 16) << ", " << (node.pos_xy & 0xffff) << ", " << (node.pos_z_lod_size >> 16) << "]\n";

    const uint32_t val_f_offset = node.data_offset;
    for (uint32_t i = 0u; i < v_size*v_size*v_size; ++i)
    {
      redist_txt << sparse_sbs.values_f[sparse_sbs.values[val_f_offset + i]] << '(' << dense_sbs.values_f[dense_sbs.values[val_f_offset + i]] << ") ";
      if (i %  v_size         ==        v_size-1) redist_txt << "\n";
      if (i % (v_size*v_size) == v_size*v_size-1) redist_txt << "\n";
      value_count += 1;
      const float diff = dense_sbs.values_f[dense_sbs.values[val_f_offset + i]] - sparse_sbs.values_f[sparse_sbs.values[val_f_offset + i]];

      mean_minmax_a.x += abs(diff);
      mean_minmax_a.y  = min(mean_minmax_a.y, abs(diff));
      mean_minmax_a.z  = max(mean_minmax_a.z, abs(diff));
      mean_minmax_s.x += diff;
      mean_minmax_s.y  = min(mean_minmax_a.y, diff);
      mean_minmax_s.z  = max(mean_minmax_a.z, diff);
    }
  }

  if (!value_count) value_count += 1;
  mean_minmax_a.x /= value_count;
  mean_minmax_s.x /= value_count;

  float3x3 res{};
  res.m_col[0] = mean_minmax_a;
  res.m_col[1] = mean_minmax_s;

  return res;
}

float3 checkEikonal3D(float *dist_in, uint3 size_in, float dist_spacing)
{
  float3 mean_min_max{0, 1e6, -1e6};
  uint32_t counter = 0u;

  for (uint32_t i = 0u; i < size_in.x; ++i)
    for (uint32_t j = 0u; j < size_in.y; ++j)
      for (uint32_t k = 0u; k < size_in.z; ++k)
      {
        const float curr_val = dist_in[i * (size_in.y * size_in.z) + j * size_in.z + k];
        uint3 ind;

        if (i == 0) ind.x = 1;
        else if (i == size_in.x - 1) ind.x = size_in.x - 2;
        else ind.x = dist_in[(i-1) * (size_in.y * size_in.z) +  j    * size_in.z + k  ] <=
                     dist_in[(i+1) * (size_in.y * size_in.z) +  j    * size_in.z + k  ] ? i-1 : i+1;

        if (j == 0) ind.y = 1;
        else if (j == size_in.y - 1) ind.y = size_in.y - 2;
        else ind.y = dist_in[ i    * (size_in.y * size_in.z) + (j-1) * size_in.z + k  ] <=
                     dist_in[ i    * (size_in.y * size_in.z) + (j+1) * size_in.z + k  ] ? j-1 : j+1;

        if (k == 0) ind.z = 1;
        else if (k == size_in.z - 1) ind.z = size_in.z - 2;
        else ind.z = dist_in[ i    * (size_in.y * size_in.z) +  j    * size_in.z + k-1] <=
                     dist_in[ i    * (size_in.y * size_in.z) +  j    * size_in.z + k+1] ? k-1 : k+1;

        float3 x_less{dist_in[ind.x * (size_in.y * size_in.z) +  j    * size_in.z + k    ],
                      dist_in[ i    * (size_in.y * size_in.z) + ind.y * size_in.z + k    ],
                      dist_in[ i    * (size_in.y * size_in.z) +  j    * size_in.z + ind.z]};

        float3 grad{(curr_val - x_less) / dist_spacing};
        float eikonal_val = grad.x * grad.x + grad.y * grad.y + grad.z * grad.z;

        mean_min_max.x += eikonal_val;
        mean_min_max.y  = min(eikonal_val, mean_min_max.y);
        mean_min_max.z  = max(eikonal_val, mean_min_max.z);
        ++counter; // in case some values are skipped
      }

  mean_min_max.x /= max(1u, counter);
  return mean_min_max;
}

float3 checkEikonal3D(const SdfSBS &grid, uint32_t lod, float dist_spacing)
{
  const uint32_t v_size = grid.header.brick_size + 1;
  std::unordered_map<int3, int4, CustomHashInt3, CustomEqualInt3> elements;
  float3 mean_min_max{0, 1e6, -1e6};

  for (uint32_t n = 0u; n < grid.nodes.size(); ++n)
  {
    if ((grid.nodes[n].pos_z_lod_size & 0xffffu) == lod)
    {
      int3 base_index{ int(grid.nodes[n].pos_xy >> 16),
                       int(grid.nodes[n].pos_xy & 0xffffu),
                       int(grid.nodes[n].pos_z_lod_size >> 16) };

      base_index *= grid.header.brick_size;
      for (int i = 0u; i < v_size; ++i)
        for (int j = 0u; j < v_size; ++j)
          for (int k = 0u; k < v_size; ++k)
          {
            const int3 ind3d = base_index + int3(i,j,k);
            const uint32_t ind1d = grid.nodes[n].data_offset + (i * v_size*v_size + j * v_size + k);
            elements[ind3d] = LiteMath::to_int4(ind3d, (int)grid.values[ind1d]);
          }
    }
  }

  for (const auto &elem : elements)
  {
    float2 x_n{BIG_REDIST_CONST}, y_n{BIG_REDIST_CONST}, z_n{BIG_REDIST_CONST};
    auto n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{-1,0,0});
    if (n_elem != elements.end())
      x_n.x = grid.values_f[n_elem->second.w];

    n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{0,-1,0});
    if (n_elem != elements.end())
      x_n.y = grid.values_f[n_elem->second.w];

    n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{0,0,-1});
    if (n_elem != elements.end())
      y_n.x = grid.values_f[n_elem->second.w];

    n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{1,0,0});
    if (n_elem != elements.end())
      y_n.y = grid.values_f[n_elem->second.w];

    n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{0,1,0});
    if (n_elem != elements.end())
      z_n.x = grid.values_f[n_elem->second.w];

    n_elem = elements.find(LiteMath::to_int3(elem.second) + int3{0,0,1});
    if (n_elem != elements.end())
      z_n.y = grid.values_f[n_elem->second.w];

    float3 x_less{ min(x_n.x, x_n.y), min(y_n.x, y_n.y), min(z_n.x, z_n.y) };
    float3 grad{(grid.values_f[elem.second.w] - x_less) / dist_spacing};
    float eikonal_val = grad.x * grad.x + grad.y * grad.y + grad.z * grad.z;

    mean_min_max.x += eikonal_val;
    mean_min_max.y  = min(eikonal_val, mean_min_max.y);
    mean_min_max.z  = max(eikonal_val, mean_min_max.z);
  }

  mean_min_max.x /= max(1u, (uint32_t)elements.size());
  return mean_min_max;
}