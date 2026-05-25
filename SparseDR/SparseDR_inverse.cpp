#include "SparseDR.h"
#include "sdf/simple/sdf_simple.h"

#include <omp.h>


float SparseDR::renderDR(float *out_dLoss_dS, uint32_t params_count)
{
// 1. Render image, calculate internal derivatives
  auto t1_1 = std::chrono::high_resolution_clock::now();
  const uint32_t image_size = m_width * m_height;
  const float base_grad_mult = 1.f / image_size;

  castRayGradBlock(image_size);
  buffersFromGPU(DR_BUFFER_IMAGE_RES | DR_BUFFER_LOSS | DR_BUFFER_DLOSS_TMP);
  auto t1_2 = std::chrono::high_resolution_clock::now();

  float loss = 0.f;
  #pragma omp parallel for reduction(+:loss)
  for (int i = 0; i < image_size; ++i)
    loss += m_loss[i];

  #pragma omp parallel for
  for (uint32_t i = 0u; i < params_count; ++i)
    out_dLoss_dS[i] = base_grad_mult * m_dLossTmp[i] * (std::is_integral<GradBufferT>::value ? 1/2e4f : 1.f);

  auto t1_3 = std::chrono::high_resolution_clock::now();

// 1.1. Mega image for debug - internal
  if (m_preset_dr.debug_mega_image_pixel_size && m_image_debug.size() > 1)
  {
    buffersFromGPU(DR_BUFFER_IMAGE_DEBUG);
    uint32_t wmult = m_preset_dr.debug_mega_image_pixel_size, hmult = m_preset_dr.debug_mega_image_pixel_size;
    uint32_t sw = m_width * wmult, sh = m_height * hmult;
    #pragma omp parallel for
    for (uint32_t mega_i = 0; mega_i < m_debug_mega_image.width() * m_debug_mega_image.height(); ++mega_i)
    {
      m_debug_mega_image.data()[mega_i] = {0,0,0,255};
      if (uint32_t(m_image_debug[mega_i]))
      {
        if ((uint32_t(m_image_debug[mega_i]) % (m_preset_dr.spp+1)))
          m_debug_mega_image.data()[mega_i] = float4{0.98f,0.12f,0.12f,1.f};
        m_image_debug[mega_i] = 0.f;
      }
    }
    // for (int h = 0; h < m_height; h++)
    // {
    //   for (int w = 0; w < m_width; w++)
    //   {
    //     for (int y = 0; y < hmult; y++)
    //       for (int x = 0; x < wmult; x++)
    //       {
    //         uint32_t subpixel_id = (h * hmult + y) * sw + w * wmult + x;
    //         m_debug_mega_image.data()[subpixel_id].x = (uint32_t(m_image_debug[subpixel_id]) % (m_preset_dr.spp+1)) / float(m_preset_dr.spp) * 255;
    //         m_debug_mega_image.data()[subpixel_id].y = (uint32_t(m_image_debug[subpixel_id]) / (m_preset_dr.spp+1)) / float(m_preset_dr.spp) * 255;
    //       }
    //   }
    // }
    buffersToGPU(DR_BUFFER_IMAGE_DEBUG);
  }

  auto t1_4 = std::chrono::high_resolution_clock::now();

// 2. Calculate boundary integral on pixels with border
  if (m_preset_dr.border_spp > 0 && m_preset_dr.dr_diff_mode == DR_DIFF_MODE_DEFAULT &&
      (m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_GEOMETRY))
  {
    std::fill_n(m_dLossTmp.begin(), m_dLossTmp.size(), 0.f);
    buffersToGPU(DR_BUFFER_DLOSS_TMP);
    if (m_preset_dr.dr_border_sampling == DR_BORDER_SAMPLING_RANDOM)
    {
      castRayBorderGradBlock(image_size);
    }
    else if (m_preset_dr.dr_border_sampling == DR_BORDER_SAMPLING_SVM)
    {
      castRayBorderGradSVMBlock(image_size);
    }
    buffersFromGPU(DR_BUFFER_DLOSS_TMP);
    #pragma omp parallel for
    for (uint32_t i = 0u; i < params_count; ++i)
      out_dLoss_dS[i] += base_grad_mult * m_dLossTmp[i] * (std::is_integral<GradBufferT>::value ? 1/2e4f : 1.f);
  }
  auto t1_5 = std::chrono::high_resolution_clock::now();

// 2.1. Mega image for debug - boundary
  if (m_preset_dr.debug_mega_image_pixel_size && m_image_debug.size() > 1 && m_preset_dr.border_spp > 0)
  {
    buffersFromGPU(DR_BUFFER_IMAGE_DEBUG);
    for (uint32_t mega_i = 0; mega_i < m_debug_mega_image.width() * m_debug_mega_image.height(); ++mega_i)
    {
      // Shows two classes of points for SVM, also requires uncommenting code in shader
      // if (m_image_debug[mega_i] == 1)
      //   m_debug_mega_image.data()[mega_i].y = 255;
      // if (m_image_debug[mega_i] == 2)
      //   m_debug_mega_image.data()[mega_i].z = 255;

      // Shows border samples for all
      if (m_image_debug[mega_i])
      {
        // m_debug_mega_image.data()[mega_i] = {0,0.18f,1.f,1.f};
        // m_debug_mega_image.data()[mega_i].z = m_image_debug[mega_i] * 255;
      }
    }

    // uint32_t wmult = m_preset_dr.debug_mega_image_pixel_size, hmult = m_preset_dr.debug_mega_image_pixel_size;
    // uint32_t sw = m_width * wmult, sh = m_height * hmult;
    // for (int h = 0; h < m_height; h++)
    // {
    //   for (int w = 0; w < m_width; w++)
    //   {
    //     for (int y = 0; y < hmult; y++)
    //       for (int x = 0; x < wmult; x++)
    //       {
    //         uint32_t subpixel_id = (h * hmult + y) * sw + w * wmult + x;
    //         m_debug_mega_image.data()[subpixel_id].z = m_image_debug[subpixel_id] / m_preset_dr.border_spp * 255;
    //       }
    //   }
    // }
    LiteImage::SaveImage<float4>("saves/debug_mega_image.png", m_debug_mega_image);
  }

  std::fill(m_dLossTmp.begin(), m_dLossTmp.end(), 0);
  buffersToGPU(DR_BUFFER_DLOSS_TMP);
  auto t1_6 = std::chrono::high_resolution_clock::now();
  // float sumt = 
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_2 - t1_1).count()+
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_3 - t1_2).count()+
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_4 - t1_3).count()+
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_5 - t1_4).count()+
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_6 - t1_5).count();
  // printf("Rendering - i: %f,  l: %f,  d1: %f,  b: %f,  d2: %f,    sum: %f\n",
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_2 - t1_1).count(),
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_3 - t1_2).count(),
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_4 - t1_3).count(),
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_5 - t1_4).count(),
  //       (float)std::chrono::duration_cast<std::chrono::milliseconds>(t1_6 - t1_5).count(), sumt
  // );
  return loss / image_size;
}



static float Loss(uint32_t loss_function, float4 color, float4 ref_color)
{
  switch (loss_function)
  {
    case DR_LOSS_FUNCTION_MSE:
    {
      float4 diff = color - ref_color;
      return dot(diff, diff);
    }
    case DR_LOSS_FUNCTION_MAE:
    {
      float4 diff = abs(color - ref_color);
      return diff.x + diff.y + diff.z + diff.w;
    }
    default: break;
  }
  return 0;
}

float SparseDR::renderDRFiniteDiff(float *out_dLoss_dS, uint32_t params_count,
                                   uint32_t start_index, uint32_t end_index, float delta)
{
  const uint32_t image_size = m_width * m_height;
  const float base_grad_mult = 1.f / image_size;

  assert(end_index > start_index);
  assert(end_index <= params_count);
  float *params = m_SdfSBSDataF.data();

  std::vector<float> m_dLoss_dS_tmp_2(m_dLossSum.size(), 0);

  LiteImage::Image2D<float4> image_1(m_width, m_height, float4(0,0,0,1)), image_2(m_width, m_height, float4(0,0,0,1));

  for (uint32_t i = start_index; i < end_index; i++)
  {
    float p0 = params[i];
    double loss_plus = 0.0f;
    double loss_minus = 0.0f;

    params[i] = p0 + delta;
    renderDR(m_dLoss_dS_tmp_2.data(), params_count);
    for (int j = 0; j < image_size; j++)
    {
      float l = loss(m_preset_dr.dr_loss_function, m_image_res[j], m_image_ref[j]);
      image_1.data()[j] = m_image_res[j];
      loss_plus += l;
    }

    params[i] = p0 - delta;
    renderDR(m_dLoss_dS_tmp_2.data(), params_count);
    for (int j = 0; j < image_size; j++)
    {
      float l = loss(m_preset_dr.dr_loss_function, m_image_res[j], m_image_ref[j]);
      image_2.data()[j] = m_image_res[j];
      loss_minus += l;
    }

    params[i] = p0;

    //it is the same way as loss is accumulated in renderDR
    loss_plus *= base_grad_mult;
    loss_minus *= base_grad_mult;

    if (m_preset_dr.debug_pd_images)
    {
      LiteImage::SaveImage<float4>(("saves/PD_"+std::to_string(i)+"_1.png").c_str(), image_1);
      LiteImage::SaveImage<float4>(("saves/PD_"+std::to_string(i)+"_2.png").c_str(), image_2);

      for (int j = 0; j < image_size; j++)
      {
        float4 c1 = image_1.data()[j];
        float4 c2 = image_2.data()[j];
        float l1 = loss(m_preset_dr.dr_loss_function, c1, m_image_ref[j]);
        float l2 = loss(m_preset_dr.dr_loss_function, c2, m_image_ref[j]);
        float l = (l1 - l2) / (2 * delta);
        image_1.data()[j] = float4(std::max(0.0f, l*m_preset_dr.debug_pd_brightness), std::max(0.0f, -l*m_preset_dr.debug_pd_brightness),0,1);
        image_2.data()[j] = m_preset_dr.finite_diff_brightness*abs(c1 - c2);
        image_2.data()[j].w = 1;
      }

      LiteImage::SaveImage<float4>(("saves/PD_"+std::to_string(i)+"b.png").c_str(), image_1);
      LiteImage::SaveImage<float4>(("saves/PD_"+std::to_string(i)+"_diff.png").c_str(), image_2);
    }

    m_dLoss[i] = (loss_plus - loss_minus) / (2 * delta);
  }

  double res_loss = 0.0f;
  for (int j = 0; j < image_size; j++)
    res_loss += loss(m_preset_dr.dr_loss_function, m_image_res[j], m_image_ref[j]);

  return res_loss / image_size;
}

void SparseDR::castRayGradBlock(uint32_t tidX, uint32_t a_numPasses)
{
  #pragma omp parallel for
  for (int i = 0; i < tidX; i++)
    castRayGrad(i);
}

void SparseDR::castRayBorderGradBlock(uint32_t tidX, uint32_t a_numPasses)
{
  #pragma omp parallel for
  for (int i = 0; i < tidX; i++)
    castRayBorderGrad(i);
}

void SparseDR::castRayBorderGradSVMBlock(uint32_t tidX, uint32_t a_numPasses)
{
  #pragma omp parallel for
  for (int i = 0; i < tidX; i++)
    castRayBorderGradSVM(i);
}

void SparseDR::setPresetDR(const SparseDRPreset& a_preset_dr)
{
  m_preset_dr = a_preset_dr;
  m_ray_flags = m_preset_dr.dr_input_type == DR_INPUT_TYPE_LINEAR_DEPTH ?
                            DR_RAY_FLAG_DDIST_DPOS : DR_RAY_FLAG_NO_DIFF;

  if (m_preset_dr.dr_diff_mode != DR_DIFF_MODE_FINITE_DIFF && m_ray_flags == DR_RAY_FLAG_NO_DIFF)
  {
    if ((m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_COLOR   ) != 0)
    {
      m_ray_flags |= DR_RAY_FLAG_DDIFFUSE_DCOLOR;
    }
    if ((m_preset_dr.dr_reconstruction_flags & DR_RECONSTRUCTION_FLAG_GEOMETRY) != 0)
    {
      switch (m_preset_dr.dr_render_mode) {
        case MULTI_RENDER_MODE_MASK:    m_ray_flags |= DR_RAY_FLAG_NO_DIFF;       break;
        case MULTI_RENDER_MODE_DIFFUSE: m_ray_flags |= DR_RAY_FLAG_DDIFFUSE_DPOS; break;
        case MULTI_RENDER_MODE_LAMBERT: m_ray_flags |= DR_RAY_FLAG_DDIFFUSE_DPOS | DR_RAY_FLAG_DNORM_DPOS; break;
        case MULTI_RENDER_MODE_NORMAL:  m_ray_flags |= DR_RAY_FLAG_DNORM_DPOS;    break;
        default: break;
      }
    }
  }
}

SparseDRPreset& SparseDR::getPresetDR()
{
  return m_preset_dr;
}

void SparseDR::initBuffersDR(uint32_t param_count)
{
  m_image_ref  .resize(m_width*m_height);
  m_image_res  .resize(m_width*m_height);
  m_border_pixels.resize(m_width*m_height);
  m_image_depth.resize(1);
  m_image_debug.resize(max(m_debug_mega_image.width() * m_debug_mega_image.height(), 1u));
  m_loss.resize(m_width*m_height, 0.f);
  m_dLoss.resize(param_count, 0.f);
  m_dLossSum.resize(param_count, 0.f);
  m_dLossTmp.resize(param_count, 0.f);
  m_AdamParam.resize(2*param_count, 0.f);
  m_sparse_grid.resize(param_count);
}

void SparseDR::updateBuffersDR(uint32_t image_id)
{
  std::fill(m_dLoss.begin(), m_dLoss.end(), 0.0f);
  std::fill(m_dLossTmp.begin(), m_dLossTmp.end(), 0.0f);
  std::fill(m_image_res.begin(), m_image_res.end(), float4{0.0f});
  std::fill(m_image_depth.begin(), m_image_depth.end(), 0.0f);
  std::fill(m_image_debug.begin(), m_image_debug.end(), 0.0f);

  #pragma omp parallel for
  for (uint32_t i = 0u; i < m_width*m_height; ++i)
    m_image_ref[i] = m_imagesRef[image_id].data()[i];

  updateCamera(m_worldViewRef[image_id], m_projRef[image_id]);
  UpdateMembersPlainData();
  buffersToGPU(DR_BUFFER_DATA_F | DR_BUFFER_DLOSS_TMP | DR_BUFFER_IMAGE_REF | DR_BUFFER_IMAGE_RES | DR_BUFFER_IMAGE_DEPTH | DR_BUFFER_IMAGE_DEBUG);
}