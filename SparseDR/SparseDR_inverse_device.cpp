#include "SparseDR.h"

#include <float.h>


static constexpr float z_near = 0.1;
static constexpr float z_far = 10;

static float linearToAbsDepth(float lz) { return lz * (z_far - z_near) + z_near ; }
static float absToLinearDepth(float  z) { return (z - z_near) / (z_far - z_near); }


//// Sampling types

// Regular sampling

float2 regular2d(uint32_t i, uint32_t n_sqrt)
{
  return (float2(i / n_sqrt, i % n_sqrt) + 0.5f) / n_sqrt;
}


// Random sampling

float2 pcg2d(uint32_t i, uint32_t n)
{
  uint2 v = uint2(i, n) * 1664525u + 1013904223u;

  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v.x = v.x ^ (v.x >> 16u);
  v.y = v.y ^ (v.y >> 16u);

  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v.x = v.x ^ (v.x >> 16u);
  v.y = v.y ^ (v.y >> 16u);

  return float2(v) * 2.32830643653869629e-10f;
}


// Hammersley sampling

// Van der Corput radical inverse (optimized): https://holger.dammertz.org/stuff/notes_HammersleyOnHemisphere.html
float radicalInverse(uint32_t bits)
{
  bits =  (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.32830643653869629e-10f; // / 0x100000000
}

float2 hammersley2d(uint32_t i, uint32_t n)
{
  return float2(i / float(n), radicalInverse(i));
}


float2 raySampler(uint32_t ray_gen_mode, uint32_t i, uint32_t n, uint32_t n_sqrt)
{
  switch (ray_gen_mode) {
    case RAY_GEN_MODE_REGULAR:
      return    regular2d(i, n_sqrt);
    case RAY_GEN_MODE_RANDOM:
      return        pcg2d(i, n);
    case RAY_GEN_MODE_HAMMERSLEY:
      return hammersley2d(i, n);
  }
  return float2(0.f);
}



float SparseDR::loss(uint32_t loss_function, float4 color, float4 ref_color)
{
  switch (loss_function)
  {
    case DR_LOSS_FUNCTION_MSE:
    {
      float4 diff = color - ref_color;
      diff.w = 0.f;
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

float4 SparseDR::lossGrad(uint32_t loss_function, float4 color, float4 ref_color)
{
  switch (loss_function)
  {
    case DR_LOSS_FUNCTION_MSE:
    {
      float4 diff = color - ref_color;
      // diff.w = 0.f;
      return 2.0f * diff;
    }
    case DR_LOSS_FUNCTION_MAE:
    {
      float4 diff = color - ref_color;
      return sign(diff);
    }
    default: break;
  }
  return float4(0,0,0,0);
}


void SparseDR::castRayGrad(uint32_t tidX)
{
  if (tidX >= m_packedXY.size())
    return;

  const uint32_t XY = m_packedXY[tidX];
  const uint32_t x = (XY & 0x0000FFFF);
  const uint32_t y = (XY & 0xFFFF0000) >> 16;

  if (x >= m_width || y >= m_height)
    return;

  m_border_pixels[tidX] = uint(-1);

  const bool dColor   = (m_ray_flags &  DR_RAY_FLAG_DDIFFUSE_DCOLOR) != 0;
  const bool dDist    = (m_ray_flags &  DR_RAY_FLAG_DDIST_DPOS) != 0;
  const bool dPosNorm = (m_ray_flags & (DR_RAY_FLAG_DDIFFUSE_DPOS | DR_RAY_FLAG_DNORM_DPOS)) != 0;

  // Color derivatives stack
  const uint32_t samples_size = 16; // STATIC ARRAY, power of 2
  const uint32_t color_pd_offset = MAX_PD_COUNT_DIST * samples_size;

  float samples[samples_size];                                                  //     4 * samples_size bytes
  PDFinalColor pd_tmp[(MAX_PD_COUNT_DIST + MAX_PD_COUNT_COLOR) * samples_size]; // 16*16 * samples_size bytes
  uint32_t hit_count = 0, stack_index = 0; // stack_index is always (hit_count & (samples_size - 1))

  // General
  const uint32_t spp_sqrt = uint32_t(sqrt(m_preset_dr.spp));
  float3 res_color = float3(0, 0, 0);
  float  res_loss = 0.f;

  for (uint32_t iter = 0; iter < m_preset_dr.spp; iter++)
  {
    float2 d = raySampler(m_preset_dr.dr_ray_gen_mode, iter, m_preset_dr.spp, spp_sqrt);
    float4 rayPosAndNear, rayDirAndFar;
    kernel_initEyeRay(tidX, d, &rayPosAndNear, &rayDirAndFar);

    RayDiffPayload payload;
    CRT_HitDR hit = kernel_rayTraceInternalDR(tidX, &rayPosAndNear, &rayDirAndFar, payload);


    // Process hit

    float3 color = float3(0, 0, 0);
    float3 dColor_dDiffuse = float3(0, 0, 0);
    float3x3 dColor_dNorm = make_float3x3_by_columns(float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0));

    if (hit.primId != 0xFFFFFFFF) // hit
    {

      color = computeColorGrad(hit, dColor_dDiffuse, dColor_dNorm);

      // fill buffer with final color partial derivatives w.r.t. voxel color
      if (dColor)
      {
        for (int i = 0; i < MAX_PD_COUNT_COLOR; i++)
        {
          float dDiffuse_dSc = payload.dDiffuse_dSc[i].value;
          pd_tmp[color_pd_offset + MAX_PD_COUNT_COLOR * stack_index + i].index = payload.dDiffuse_dSc[i].index;
          pd_tmp[color_pd_offset + MAX_PD_COUNT_COLOR * stack_index + i].dFinalColor = dColor_dDiffuse * float3(dDiffuse_dSc);
        }
      }

      // fill buffer with final color partial derivatives w.r.t. voxel distances
      // in default mode it is done via dDiffuse and dNorm partial derivatives
      // when input data is depth it is done via dDist partial derivative
      if (dPosNorm)
      {
        for (int i = 0; i < MAX_PD_COUNT_DIST; i++)
        {
          PDDist pd = payload.dDiffuseNormal_dSd[i];
          pd_tmp[MAX_PD_COUNT_DIST * stack_index + i].index = pd.index;
          pd_tmp[MAX_PD_COUNT_DIST * stack_index + i].dFinalColor = dColor_dDiffuse * pd.dDiffuse + dColor_dNorm * pd.dNorm;
        }
      }
      else if (dDist)
      {
        for (int i = 0; i < MAX_PD_COUNT_DIST; i++)
        {
          PDDist pd = payload.dDiffuseNormal_dSd[i];
          pd_tmp[MAX_PD_COUNT_DIST * stack_index + i].index = pd.index;
          pd_tmp[MAX_PD_COUNT_DIST * stack_index + i].dFinalColor = float3(pd.dDist / (z_far - z_near));
        }
      }

      if (m_image_debug.size() > 1)
      {
        uint2 subpixel_offset{d * m_preset_dr.debug_mega_image_pixel_size};
        m_image_debug[(y * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.y) * (m_width * m_preset_dr.debug_mega_image_pixel_size) +
                      (x * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.x)] += 1.f;
      }

      samples[hit_count] = hit.t;
      hit_count++;
      stack_index++;
      res_color += color;
    }


    if (m_image_debug.size() > 1 && payload.missed_hit.sdf < m_preset_dr.border_relax_eps)
    {
      uint2 subpixel_offset{d * m_preset_dr.debug_mega_image_pixel_size};
      m_image_debug[(y * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.y) * (m_width * m_preset_dr.debug_mega_image_pixel_size) +
                    (x * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.x)] += m_preset_dr.spp + 1;
    }

    // Process color derivatives every 'samples_size' iterations/on the last iteration

    bool do_process = (((iter+1) % samples_size) == 0 || iter + 1 == m_preset_dr.spp) && iter * stack_index > 0;

    if (do_process)
    {
      // Propagate color derivatives

      // Note: at this stage res_color is not the final color, except when (i + 1 == m_preset_dr.spp) - last iteration
      float4 color_mask = float4(res_color.x, res_color.y, res_color.z, (float)stack_index) / float(iter + 1);
      float3 dLoss_dColor = to_float3(lossGrad(m_preset_dr.dr_loss_function, color_mask, m_image_ref[y * m_width + x]));
      dLoss_dColor = dLoss_dColor / m_preset_dr.spp;

      if (dColor)
      {
        for (int i = color_pd_offset; i < color_pd_offset + MAX_PD_COUNT_COLOR * stack_index; i++)
        {
          if (pd_tmp[i].index == INVALID_INDEX)
            continue;

          float3 diff = dLoss_dColor * pd_tmp[i].dFinalColor;
#ifdef SPARSE_DR_QUANTIZE_GRAD
          diff = clamp(diff, -107374.f, 107374.f) * 2e4f + sign(diff) * 0.5f;
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 0], GradBufferT(diff.x));
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 1], GradBufferT(diff.y));
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 2], GradBufferT(diff.z));
#else
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 0], diff.x);
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 1], diff.y);
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index + 2], diff.z);
#endif
        }
      }

      if (dPosNorm || dDist)
      {
        for (int i = 0; i < MAX_PD_COUNT_DIST * stack_index; i++)
        {
          if (pd_tmp[i].index == INVALID_INDEX)
            continue;

          float diff = dot(dLoss_dColor, pd_tmp[i].dFinalColor);
#ifdef SPARSE_DR_QUANTIZE_GRAD
          diff = clamp(diff, -107374.f, 107374.f) * 2e4f + sign(diff) * 0.5f;
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index], GradBufferT(diff));
#else
          InterlockedAdd(m_dLossTmp[pd_tmp[i].index], diff);
#endif
        }
      }
      stack_index = 0;
    }
  }

  if (hit_count > 0)
    m_border_pixels[tidX] = tidX;

  float4 color_mask = float4(res_color.x, res_color.y, res_color.z, (float)hit_count) / m_preset_dr.spp;
  res_loss = loss(m_preset_dr.dr_loss_function, color_mask, m_image_ref[y * m_width + x]);

  m_image_res[y * m_width + x] = color_mask;
  m_loss[tidX] = res_loss;
}


float4 SparseDR::computeColor(const CRT_HitDR &hit)
{
  float3 final_color = float3(1, 0, 1);

  switch (m_preset_dr.dr_render_mode)
  {
    case MULTI_RENDER_MODE_DIFFUSE:
    {
      final_color = hit.color;
      break;
    }
    case MULTI_RENDER_MODE_LAMBERT:
    {
      final_color = float3(0,0,0);
      for (int i=0;i<m_lights.size();i++)
      {
        if (m_lights[i].type == LIGHT_TYPE_DIRECT)
        {
          float q = max(0.0f, dot(hit.normal, m_lights[i].space));
          final_color += m_lights[i].color * hit.color * q;
        }
        else if (m_lights[i].type == LIGHT_TYPE_POINT)
        {
          // assert(false);
        }
        else
          final_color += m_lights[i].color * hit.color;
      }
      break;
    }
    case MULTI_RENDER_MODE_MASK:
    {
      final_color = float3(1, 1, 1);
      break;
    }
    case MULTI_RENDER_MODE_LINEAR_DEPTH:
    {
      float d = absToLinearDepth(hit.t);
      final_color = float3(d, d, d);
      break;
    }
    case MULTI_RENDER_MODE_NORMAL:
    {
      final_color = hit.normal;
      break;
    }
    default: break;
  }

  return to_float4(final_color, 1.f);
}

float3 SparseDR::computeColorGrad(const CRT_HitDR &hit, float3 &dColor_dDiffuse, float3x3 &dColor_dNorm)
{
  float3 final_color = float3(1, 0, 1);
  // Note: custom operator += for 'dColor_dDiffuse'

  switch (m_preset_dr.dr_render_mode)
  {
    case MULTI_RENDER_MODE_DIFFUSE:
    {
      final_color = hit.color;
      dColor_dDiffuse = float3(1.f);
      // dColor_dNorm = make_float3x3_by_columns(float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0));
      break;
    }
    case MULTI_RENDER_MODE_LAMBERT:
    {
      final_color = float3(0, 0, 0);
      // dColor_dDiffuse = float3(0.f);
      // dColor_dNorm = make_float3x3_by_columns(float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0));

      for (int i = 0; i < m_lights.size(); i++)
      {
        if (m_lights[i].type == LIGHT_TYPE_DIRECT)
        {
          float q = max(0.0f, dot(hit.normal, m_lights[i].space));
          final_color += m_lights[i].color * hit.color * q;

          if (q > 0.0f)
          {
            dColor_dDiffuse += m_lights[i].color * q;
            float3 tmp_color = m_lights[i].color * hit.color;
            dColor_dNorm += make_float3x3_by_columns(tmp_color * m_lights[i].space.x,
                                                     tmp_color * m_lights[i].space.y,
                                                     tmp_color * m_lights[i].space.z);
          }
        }
        // else if (m_lights[i].type == LIGHT_TYPE_POINT)
        // {
        //   // assert(false);
        // }
        else if (m_lights[i].type != LIGHT_TYPE_POINT)
        {
          final_color += m_lights[i].color * hit.color;
          dColor_dDiffuse += m_lights[i].color;
        }
      }
      break;
    }
    case MULTI_RENDER_MODE_MASK:
    {
      final_color = float3(1, 1, 1);
      // dColor_dDiffuse = float3(0.f);
      // dColor_dNorm = make_float3x3_by_columns(float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0));
      break;
    }
    case MULTI_RENDER_MODE_LINEAR_DEPTH:
    {
      float d = absToLinearDepth(hit.t);
      final_color = float3(d, d, d);
      break;
    }
    case MULTI_RENDER_MODE_NORMAL:
    {
      final_color = hit.normal;
      // dColor_dDiffuse = float3(0.f);
      dColor_dNorm = make_float3x3_by_columns(float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1));
      break;
    }
    default: break;
  }

  return final_color;
}

// Note: SDF-only function
void SparseDR::castRayBorderGrad(uint32_t tidX)
{
  if (m_border_pixels[tidX] >= m_packedXY.size())
    return;

  const uint32_t XY = m_packedXY[tidX];
  const uint32_t x = (XY & 0x0000FFFF);
  const uint32_t y = (XY & 0xFFFF0000) >> 16;

  if (x >= m_width || y >= m_height)
    return;

  const uint32_t spp_sqrt = uint32_t(sqrt(m_preset_dr.border_spp));
  const float border_spp_inv = 1.f / m_preset_dr.border_spp;
  const float  relax_eps_inv = 1.f / m_preset_dr.border_relax_eps;

  float4 rayPosAndNear, rayDirAndFar;
  RayDiffPayload payload;
  CRT_HitDR hit;
  // float debug_depth_color = 0.f;
  // int   debug_count_relax = 0;

  for (int sample_id = 0; sample_id < m_preset_dr.border_spp; sample_id++)
  {
    float2 d = raySampler(m_preset_dr.dr_ray_gen_mode, sample_id, m_preset_dr.spp, spp_sqrt);
    kernel_initEyeRay(tidX, d, &rayPosAndNear, &rayDirAndFar);

    hit = kernel_rayTraceBorderDR(tidX, &rayPosAndNear, &rayDirAndFar, payload);

    if (payload.missed_hit.sdf < m_preset_dr.border_relax_eps) // if a ray has relaxed boundary point
    {
      // if (hit.primId != 0xFFFFFFFF) {
      //   debug_count_relax += 1;
      //   debug_depth_color += payload.missed_hit.t / hit.t;
      // }
      float4 color_delta = float4(0, 0, 0, 0);
      if (m_preset_dr.dr_input_type == DR_INPUT_TYPE_COLOR)
      {
        color_delta  = computeColor(payload.missed_hit);
        color_delta -= hit.primId == 0xFFFFFFFF ? float4(0.0f) : computeColor(hit);
      }
      else if (m_preset_dr.dr_input_type == DR_INPUT_TYPE_LINEAR_DEPTH)
      {
        // const float background_depth = 0.0f;
        float d_in = absToLinearDepth(payload.missed_hit.t);
        float d_out = hit.primId == 0xFFFFFFFF ? 0.f : absToLinearDepth(hit.t);
        color_delta = float4(d_in - d_out);
        color_delta.w = hit.primId == 0xFFFFFFFF ? 1.f : 0.f;
      }

      if (m_image_debug.size() > 1)
      {
        uint2 subpixel_offset{d * m_preset_dr.debug_mega_image_pixel_size};
        m_image_debug[(y * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.y) * (m_width * m_preset_dr.debug_mega_image_pixel_size) +
                      (x * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.x)] += 1.f;
      }

      float3 y_star = to_float3(rayPosAndNear) + payload.missed_hit.t * to_float3(rayDirAndFar);
      float3 x_star = y_star - std::max(0.0f, payload.missed_hit.sdf) * payload.missed_hit.normal;

      float2  x_star_2 = worldToSS(to_float4(x_star, 1.0f));
      float2  y_star_2 = worldToSS(to_float4(y_star, 1.0f));
      uint32_t x_pixel = (uint32_t) (x_star_2.x * m_width );
      uint32_t y_pixel = (uint32_t) (x_star_2.y * m_height);

      float4 dLoss_dColor = lossGrad(m_preset_dr.dr_loss_function, m_image_res[y_pixel * m_width + x_pixel], m_image_ref[y_pixel * m_width + x_pixel]);

      if (payload.missed_indices[0] == INVALID_INDEX)
        continue;
      for (int j = 0; j < 8; j++)
      {
        float diff = border_spp_inv * relax_eps_inv * dot(dLoss_dColor, color_delta) * payload.missed_dSDF_dtheta[j];

#ifdef SPARSE_DR_QUANTIZE_GRAD
          diff = clamp(diff, -107374.f, 107374.f) * 2e4f + sign(diff) * 0.5f;
          InterlockedAdd(m_dLossTmp[payload.missed_indices[j]], GradBufferT(diff));
#else
          InterlockedAdd(m_dLossTmp[payload.missed_indices[j]], diff);
#endif
      }
    }
  }
  // debug_depth_color /= max(debug_count_relax, 1);
  // m_image_res[y * m_width + x] = to_float4(to_float3(m_image_res[y * m_width + x]) * 0.1f + float3(debug_depth_color, max(debug_depth_color, 1.f) - 1.f, max(debug_depth_color, 2.f) - 2.f) * 0.9f, 1.f);
}



// This is an implementation of the SVM classification algorithm
// Note that it works only for binary classification (-1, +1)

// ######################   PARAMETERS    ######################
// X_mod: vector<float3>, will be modified in this function
// training data in the form (x_1*y, x_2*y, y)

// etha: float(default - 0.01)
//     Learning rate, gradient step

// alpha: float, (default - 0.1)
//     Regularization parameter in 0.5*alpha*||w||^2

// epochs: int, (default - 200)
//     Number of epochs of training

// SVM BEGIN

// Cohen–Sutherland algorithm for fast line clipping
// https://en.wikipedia.org/wiki/Cohen%E2%80%93Sutherland_algorithm
// clipping plane is [0,0] - [1,1]
uint32_t ComputeOutCode(float2 p)
{
  constexpr uint32_t INSIDE = 0;
  constexpr uint32_t LEFT = 1;
  constexpr uint32_t RIGHT = 2;
  constexpr uint32_t BOTTOM = 4;
  constexpr uint32_t TOP = 8;
  constexpr uint32_t xmin = 0;
  constexpr uint32_t xmax = 1;
  constexpr uint32_t ymin = 0;
  constexpr uint32_t ymax = 1;

  uint32_t code = INSIDE; // initialised as being inside of clip window

  if (p.x < xmin) // to the left of clip window
    code |= LEFT;
  else if (p.x > xmax) // to the right of clip window
    code |= RIGHT;
  if (p.y < ymin) // below the clip window
    code |= BOTTOM;
  else if (p.y > ymax) // above the clip window
    code |= TOP;

  return code;
}

// Cohen–Sutherland clipping algorithm clips a line from
// P0 = (x0, y0) to P1 = (x1, y1) against a rectangle with
// diagonal from (xmin, ymin) to (xmax, ymax).
float4 CohenSutherlandLineClip(float2 p0, float2 p1)
{
  constexpr uint32_t INSIDE = 0;
  constexpr uint32_t LEFT = 1;
  constexpr uint32_t RIGHT = 2;
  constexpr uint32_t BOTTOM = 4;
  constexpr uint32_t TOP = 8;
  constexpr uint32_t xmin = 0;
  constexpr uint32_t xmax = 1;
  constexpr uint32_t ymin = 0;
  constexpr uint32_t ymax = 1;

  // compute outcodes for P0, P1, and whatever point lies outside the clip rectangle
  uint32_t outcode0 = ComputeOutCode(p0);
  uint32_t outcode1 = ComputeOutCode(p1);
  bool accept = false;

  while (true)
  {
    if ((outcode0 | outcode1) != 0)
    {
      // bitwise OR is 0: both points inside window; trivially accept and exit loop
      accept = true;
      break;
    }
    else if ((outcode0 & outcode1) != 0)
    {
      // bitwise AND is not 0: both points share an outside zone (LEFT, RIGHT, TOP,
      // or BOTTOM), so both must be outside window; exit loop (accept is false)
      break;
    }
    else
    {
      // failed both tests, so calculate the line segment to clip
      // from an outside point to an intersection with clip edge
      float x = -1, y = -1;

      // At least one endpoint is outside the clip rectangle; pick it.
      uint32_t outcodeOut = outcode1 > outcode0 ? outcode1 : outcode0;

      // Now find the intersection point;
      // use formulas:
      //   slope = (y1 - y0) / (x1 - x0)
      //   x = x0 + (1 / slope) * (ym - y0), where ym is ymin or ymax
      //   y = y0 + slope * (xm - x0), where xm is xmin or xmax
      // No need to worry about divide-by-zero because, in each case, the
      // outcode bit being tested guarantees the denominator is non-zero
      if ((outcodeOut & TOP) != 0)
      { // point is above the clip window
        x = p0.x + (p1.x - p0.x) * (ymax - p0.y) / (p1.y - p0.y);
        y = ymax;
      }
      else if ((outcodeOut & BOTTOM) != 0)
      { // point is below the clip window
        x = p0.x + (p1.x - p0.x) * (ymin - p0.y) / (p1.y - p0.y);
        y = ymin;
      }
      else if ((outcodeOut & RIGHT) != 0)
      { // point is to the right of clip window
        y = p0.y + (p1.y - p0.y) * (xmax - p0.x) / (p1.x - p0.x);
        x = xmax;
      }
      else if ((outcodeOut & LEFT) != 0)
      { // point is to the left of clip window
        y = p0.y + (p1.y - p0.y) * (xmin - p0.x) / (p1.x - p0.x);
        x = xmin;
      }

      // Now we move outside point to intersection point to clip
      // and get ready for next pass.
      if (outcodeOut == outcode0)
      {
        p0 = {x, y};
        outcode0 = ComputeOutCode(p0);
      }
      else
      {
        p1 = {x, y};
        outcode1 = ComputeOutCode(p1);
      }
    }
  }
  if (!accept)
  {
    p0 = float2{-1};
    p1 = float2{-1};
  }
  return { p0.x, p0.y, p1.x, p1.y };
}

void SparseDR::castRayBorderGradSVM(uint32_t tidX)
{
  const uint32_t real_index = m_border_pixels[tidX];

  if (real_index >= m_packedXY.size())
    return;

  const uint32_t XY = m_packedXY[real_index];
  const uint32_t x = (XY & 0x0000FFFF);
  const uint32_t y = (XY & 0xFFFF0000) >> 16;

  if (x >= m_width || y >= m_height)
    return;

  const float min_sample_radius = 0.15f;
  const float sample_radius_mult = 2.0f;
  const float max_error_rate = 0.05f;
  const float min_stripe_area = 0.005f;
  const uint32_t svm_spp = 36u;
  const uint32_t spp_sqrt = 6u;
  const float relax_eps = m_preset_dr.border_relax_eps;


  // step 1: cast some rays to provide data for SVM

  float3 X_mod[svm_spp];
  float t_samples[svm_spp];
  float3 closest_hit = float3(1e6f);
  float closest_t = 1e6f;
  for (uint32_t sample_id = 0u; sample_id < svm_spp; ++sample_id)
  {
    float2 rnd = pcg2d(sample_id, spp_sqrt);
    float2 d = regular2d(sample_id, spp_sqrt) + rnd / spp_sqrt;
    float4 rayPosAndNear, rayDirAndFar;
    kernel_initEyeRay(real_index, d, &rayPosAndNear, &rayDirAndFar);

    RayDiffPayload payload;
    CRT_HitDR hit = kernel_rayTraceBorderDR(tidX, &rayPosAndNear, &rayDirAndFar, payload);

    X_mod[sample_id] = float3(d.x, d.y, 1);
    t_samples[sample_id] = hit.t;

    if (hit.t < closest_t)
    {
      closest_t = hit.t;
      closest_hit = to_float3(rayPosAndNear) + to_float3(rayDirAndFar) * hit.t;
    }
  }

  // Histogram

  const int GISTO_SIZE = 10;
  const int GISTO_DISC_GAP = 3;
  const float default_value = 0.f;
  const uint32_t default_count = 0;

  float depth_min = t_samples[0];
  float depth_max = t_samples[0];

  if (default_count > 0)
  {
    depth_min = std::min(depth_min, default_value);
    depth_max = std::max(depth_max, default_value);
  }

  for (uint32_t i = 1; i < svm_spp; i++)
  {
    depth_min = std::min(depth_min, t_samples[i]);
    depth_max = std::max(depth_max, t_samples[i]);
  }

  float depth_diff = std::max(1e-9f, depth_max - depth_min);

  uint32_t gisto[GISTO_SIZE];
  for (int i = 0; i < GISTO_SIZE; ++i)
    gisto[i] = 0;
  for (int i = 0; i < svm_spp; i++)
  {
    float d = (t_samples[i] - depth_min) / depth_diff;
    int ind = clamp(int(d * GISTO_SIZE), 0, GISTO_SIZE - 1);
    gisto[ind] += 1;
  }

  // add default values to the histogram
  if (default_count > 0)
  {
    float default_d = (default_value - depth_min) / depth_diff;
    uint32_t ind = clamp(int(default_d * GISTO_SIZE), 0, GISTO_SIZE - 1);
    gisto[ind] += default_count;
  }

  // find the longest gap in the histogram (gisto[0] and gisto[GISTO_SIZE-1] are always >0)
  // if it long enough, we assume that there is depth discontinuity in this pixel
  // we save assumed discontinuity threshold and gap length
  int max_gap_length = 0;
  int max_gap_start = -1;
  int gap_start = -1;
  for (int i = 1; i < GISTO_SIZE; i++)
  {
    if (gap_start != -1)
    {
      if (gisto[i] != 0) // gap end
      {
        int gap_length = i - gap_start;
        if (gap_length > max_gap_length)
        {
          max_gap_length = gap_length;
          max_gap_start = gap_start;
        }
        gap_start = -1;
      }
    }
    else
    {
      if (gisto[i] == 0) // gap start
        gap_start = i;
    }
  }

  const float t_threshold = max_gap_length > GISTO_DISC_GAP ? depth_min + depth_diff * (max_gap_start + 0.5f * max_gap_length) / GISTO_SIZE : 0.f;
  // Histogram END

  uint32_t type_0_samples_count = 0;
  for (int sample_id = 0; sample_id < svm_spp; sample_id++)
  {
    float t = t_samples[sample_id];
    // if (debug_image_size > 1)
    // {
    //   uint2 subpixel_offset{float2(X_mod[sample_id].x, X_mod[sample_id].y) * m_preset_dr.debug_mega_image_pixel_size};
    //   m_image_debug[(y * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.y) * (m_width * m_preset_dr.debug_mega_image_pixel_size) +
    //                 (x * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.x)] = (t <= t_threshold) ? 1.f : 2.f;
    // }
    float d_sign = t <= t_threshold ? -1 : 1;
    type_0_samples_count += (t <= t_threshold ? 1 : 0);
    X_mod[sample_id] *= d_sign;
  }
  // if all samples are of one type, return
  if (type_0_samples_count == svm_spp || type_0_samples_count == 0)
    return;

  // step 2: train SVM
  const float etha = 0.01f, alpha = 0.1f;
  const uint32_t epochs = 200;

  for (int i = 0; i < svm_spp; i++)
    X_mod[i] *= etha;

  uint32_t errors = svm_spp;
  float3 W3 = float3(-1, 1, 0); // y = x
  const float weightMult = 1.0f - etha * alpha / epochs;
  for (int i = 0; i < epochs && errors > 0; i++)
  {
    errors = 0;
    for (int j = 0; j < svm_spp; j++)
    {
      float margin = dot(W3, X_mod[j]);
      W3 = W3 * weightMult;
      if (margin < 0)
      {
        W3 = W3 + X_mod[j];
        errors++;
      }
    }
  }
  float4 W = float4(W3.x, W3.y, W3.z, float(errors) / float(svm_spp));
  float error_rate = W.w;

  float rare_samples_count = (float)type_0_samples_count / svm_spp;
  rare_samples_count = std::min(rare_samples_count, 1.0f - rare_samples_count);
  // printf("threshold: %f count of samples of type 0: %u/%u\n", t_threshold, type_0_samples_count, svm_spp);
  // printf("error rate = %f\n", error_rate);

  float2 p0, p1, r, n;
  float sample_radius, stripe_area;
  bool force_random_ray_cast = false;
  // if error rate is too high, force random ray cast
  if (error_rate > max_error_rate || 2 * error_rate > rare_samples_count)
  {
    force_random_ray_cast = true;
    stripe_area = 1.0f;
  }
  else
  {
    if (std::abs(W.y) > 1e-6f && std::abs(W.x) > 1e-6f)
    {
      p0 = float2(0, -W.z / W.y);
      p1 = float2(1, (-W.z - W.x) / W.y);
      float ry = p1.y - p0.y;

      if (p0.y < -1e-6f || p0.y > 1 + 1e-6f)
      {
        float k1 = -p0.y / ry;
        float k2 = (1 - p0.y) / ry;
        float k = (std::abs(k1) < std::abs(k2)) ? k1 : k2;
        p0 = p0 + k * float2(1, ry);
      }

      if (p1.y < -1e-6f || p1.y > 1 + 1e-6f)
      {
        float k1 = -p1.y / ry;
        float k2 = (1 - p1.y) / ry;
        float k = (std::abs(k1) < std::abs(k2)) ? k1 : k2;
        p1 = p1 + k * float2(1, ry);
      }
    }
    else if (std::abs(W.x) > 1e-6f)
    {
      p0 = float2(-W.z / W.x, 0);
      p1 = float2(-W.z / W.x, 1);
    }
    else
    {
      force_random_ray_cast = true;
    }

    float4 p0p1 = CohenSutherlandLineClip(p0, p1);

    // line is ouside the pixel border
    if (p0p1.x == -1 && p0p1.y == -1 && p0p1.z == -1 && p0p1.w == -1)
      return;
    p0 = { p0p1.x, p0p1.y };
    p1 = { p0p1.z, p0p1.w };

    float max_border_thickness = 0.0f;
    {
      float3 up{m_world_view[0][1], m_world_view[1][1], m_world_view[2][1]};
      float2 p_0 = worldToSS(to_float4(closest_hit, 1.0f));
      float2 p_1 = worldToSS(to_float4(closest_hit + up * relax_eps, 1.0f));
      max_border_thickness = length(p_1 - p_0) * std::max(m_width, m_height);
    }

    sample_radius = std::max(min_sample_radius, max_border_thickness) + sample_radius_mult * error_rate;

    r = p1 - p0;
    p0 -= sample_radius * normalize(r);
    p1 += sample_radius * normalize(r);
    r = p1 - p0;
    n = normalize(float2(-r.y, r.x));

    stripe_area = 2 * sample_radius * length(r);
  }

  // number of border samples is proportional to stripe area
  const float area_mult = std::min(1.0f, 0.05f + 2.0f * stripe_area);
  const uint32_t border_spp = std::max(1u, (uint32_t)(area_mult * m_preset_dr.border_spp));
  const float border_spp_inv = 1.f / border_spp;

  // step 3: cast rays alongside border
  for (int sample_id = svm_spp; sample_id < svm_spp + border_spp; sample_id++)
  {
    float2 d = float2(1000, 1000);
    float sampling_pdf = border_spp_inv;
    if (force_random_ray_cast)
    {
      d = pcg2d(sample_id, spp_sqrt);
    }
    else
    {
      float2 r2 = pcg2d(sample_id, spp_sqrt);
      d = p0 + r2.x * r + (r2.y * 2 - 1) * sample_radius * n;
      d = clamp(d, 1e-6f, 1.f - 1e-6f);
      sampling_pdf *= stripe_area;
    }

    if (d.x >= 0 && d.x <= 1 && d.y >= 0 && d.y <= 1)
    {
      float4 rayPosAndNear, rayDirAndFar;
      RayDiffPayload payload;
      CRT_HitDR hit;

      kernel_initEyeRay(real_index, d, &rayPosAndNear, &rayDirAndFar);
      hit = getRayNearestHitGrad(DR_RAY_FLAG_BORDER, rayPosAndNear, rayDirAndFar, &payload);

      if (payload.missed_hit.sdf < relax_eps) // if a ray has relaxed boundary point
      {
        const float background_depth = 0.0f;
        float4 color_delta = float4(0.f);

        if (m_preset_dr.dr_input_type == DR_INPUT_TYPE_COLOR)
        {
          float4 f_in = computeColor(payload.missed_hit);
          float4 f_out = hit.primId == 0xFFFFFFFF ? float4(0.0f) : computeColor(hit);
          color_delta = f_in - f_out;
        }
        else if (m_preset_dr.dr_input_type == DR_INPUT_TYPE_LINEAR_DEPTH)
        {
          float d_in = absToLinearDepth(payload.missed_hit.t);
          float d_out = hit.primId == 0xFFFFFFFF ? background_depth : absToLinearDepth(hit.t);
          color_delta = float4(d_in - d_out);
          color_delta.w = hit.primId == 0xFFFFFFFF ? 1.f : 0.f;
        }

        if (m_image_debug.size() > 1)
        {
          uint2 subpixel_offset{d * m_preset_dr.debug_mega_image_pixel_size};
          m_image_debug[(y * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.y) * (m_width * m_preset_dr.debug_mega_image_pixel_size) +
                        (x * m_preset_dr.debug_mega_image_pixel_size + subpixel_offset.x)] += m_preset_dr.border_spp * border_spp_inv;
        }

        float3 y_star = to_float3(rayPosAndNear) + payload.missed_hit.t * to_float3(rayDirAndFar);
        float3 x_star = y_star - std::max(0.0f, payload.missed_hit.sdf) * payload.missed_hit.normal;
        float2 x_star_2 = worldToSS(to_float4(x_star, 1.0f));
        float2 y_star_2 = worldToSS(to_float4(y_star, 1.0f));
        uint32_t x_pixel = (uint32_t) (x_star_2.x * m_width);
        uint32_t y_pixel = (uint32_t) (x_star_2.y * m_height);

        float4 dLoss_dColor = lossGrad(m_preset_dr.dr_loss_function, m_image_res[y_pixel * m_width + x_pixel], m_image_ref[y_pixel * m_width + x_pixel]);

        if (payload.missed_indices[0] == INVALID_INDEX)
          continue;
        for (int j = 0; j < 8; j++)
        {
          float diff = border_spp_inv * (1.0f / relax_eps) * dot(dLoss_dColor, color_delta) * payload.missed_dSDF_dtheta[j];

#ifdef SPARSE_DR_QUANTIZE_GRAD
          diff = clamp(diff, -107374.f, 107374.f) * 2e4f + sign(diff) * 0.5f;
          InterlockedAdd(m_dLossTmp[payload.missed_indices[j]], GradBufferT(diff));
#else
          InterlockedAdd(m_dLossTmp[payload.missed_indices[j]], diff);
#endif
        }
      }

      // if (m_preset_dr.debug_border_save_normals > 0 && payload.missed_hit.sdf < relax_eps)
      // {
      //   // BVHDR *bvh_as = static_cast<BVHDR *>(m_pAccelStruct.get());
      //   // float3 intersect_pos = to_float3(rayPosAndNear + payload.missed_hit.t * rayDirAndFar);
      //   // bvh_as->m_GraphicsPrimPoints.push_back(float4(intersect_pos.x, intersect_pos.y, intersect_pos.z, 0.005f));
      //   // bvh_as->m_GraphicsPrimPoints.push_back(to_float4(intersect_pos + normalize(payload.missed_hit.normal) * 0.1f, payload.missed_hit.sdf));
      //   // bvh_as->m_GraphicsPrimPoints.push_back(float4(255.f, 0.f, 0.f, 0.f));
      // }
    }
  }
}

// SVM END



CRT_HitDR SparseDR::kernel_rayTraceBorderDR(uint32_t tidX, const float4* rayPosAndNear, const float4* rayDirAndFar, RayDiffPayload &payload)
{
  return getRayNearestHitGrad(DR_RAY_FLAG_BORDER, *rayPosAndNear, *rayDirAndFar, &payload);
  // WORKAROUNDS, NOICE
  float a1 = m_proj[0][1];
  float a2 = m_world_view[0][1];
  uint32_t a3 = m_lights[0].type;
}


CRT_HitDR SparseDR::kernel_rayTraceInternalDR(uint32_t tidX, const float4* rayPosAndNear, const float4* rayDirAndFar, RayDiffPayload &payload)
{
  return getRayNearestHitGrad(m_ray_flags, *rayPosAndNear, *rayDirAndFar, &payload);
  // WORKAROUNDS, NOICE
  float a1 = m_proj[0][1];
  float a2 = m_world_view[0][1];
  uint32_t a3 = m_lights[0].type;
}


float2 SparseDR::worldToSS(float4 pos)
{
  float4 res = m_proj*m_world_view*pos;
  res = 0.5f*(res/res.w + 1.0f);
  return float2(res.x, 1.0 - res.y);
}



// Intersect: DR part


//it is an EXACT COPY of BVHRT::RayQuery_NearestHit, just using CRT_HitDR instead of CRT_Hit
//but no change it TLAS traversal is needed
CRT_HitDR SparseDR::getRayNearestHitGrad(uint32_t ray_flags, float4 posAndNear, float4 dirAndFar, RayDiffPayload *relax_pt)
{
  bool stopOnFirstHit = (dirAndFar.w <= 0.0f);
  if(stopOnFirstHit)
    dirAndFar.w *= -1.0f;
  stopOnFirstHit = true;
  const float3 rayDirInv = SafeInverse(to_float3(dirAndFar));

  CRT_HitDR hit;
  hit.t      = dirAndFar.w;
  hit.primId = uint32_t(-1);
  hit.instId = uint32_t(-1);
  hit.geomId = uint32_t(-1);
  hit.color  = float3(0.0f, 0.0, 0.0f);
  hit.sdf    = 1000.0f;
  hit.normal = float3(1.0f, 0.0f, 0.0f);
  hit.check_vox_border = 0;

  relax_pt->missed_hit = hit;
  relax_pt->missed_hit.check_vox_border  = 1;
  relax_pt->missed_hit_candidate = relax_pt->missed_hit;

  for (int i=0;i<8;i++)
  {
    relax_pt->missed_indices[i] = INVALID_INDEX;
    relax_pt->missed_dSDF_dtheta[i] = 0.0f;
  }

  for (int i=0;i<MAX_PD_COUNT_COLOR;i++)
  {
    relax_pt->dDiffuse_dSc[i].index = INVALID_INDEX;
    relax_pt->dDiffuse_dSc[i].value = 0.0f;
  }

  for (int i=0;i<MAX_PD_COUNT_DIST;i++)
  {
    relax_pt->dDiffuseNormal_dSd[i].index = INVALID_INDEX;
    relax_pt->dDiffuseNormal_dSd[i].dDiffuse = float3(0.0f, 0.0f, 0.0f);
    relax_pt->dDiffuseNormal_dSd[i].dNorm    = float3(0.0f, 0.0f, 0.0f);
    relax_pt->dDiffuseNormal_dSd[i].dDist    = 0.0f;
  }

  {
    uint32_t nodeIdx = 0;
    do
    {
      uint32_t travFlags  = 0;
      uint32_t leftOffset = 0;
      do
      {
        const BVHNode currNode = m_nodesTLAS[nodeIdx];
        const float2 boxHit    = RayBoxIntersection2(to_float3(posAndNear), rayDirInv, currNode.boxMin, currNode.boxMax);
        const bool intersects  = (boxHit.x <= boxHit.y) && (boxHit.y > posAndNear.w) && (boxHit.x < hit.t); // (tmin <= tmax) && (tmax > 0.f) && (tmin < curr_t)

        travFlags  = (currNode.leftOffset & LEAF_BIT) | uint32_t(intersects); // travFlags  = (((currNode.leftOffset & LEAF_BIT) == 0) ? 0 : LEAF_BIT) | (intersects ? 1 : 0);
        leftOffset = currNode.leftOffset;
        nodeIdx    = isLeafOrNotIntersect(travFlags) ? currNode.escapeIndex : leftOffset;

      } while (notLeafAndIntersect(travFlags) && nodeIdx != 0 && nodeIdx < 0xFFFFFFFE);

      if(isLeafAndIntersect(travFlags))
      {
        const uint32_t instId = EXTRACT_START(leftOffset);
        const uint32_t geomId = m_instanceData[instId].geomId;

        // transform ray with matrix to local space
        //
        const float3 ray_pos = matmul4x3(m_instanceData[instId].transformInv, to_float3(posAndNear));
        const float3 ray_dir = matmul3x3(m_instanceData[instId].transformInv, to_float3(dirAndFar)); // DON'T NORMALIZE IT !!!! When we transform to local space of node, ray_dir must be unnormalized!!!

        BVH2TraverseF32WithGrad(ray_flags, ray_pos, ray_dir, posAndNear.w, instId, geomId, stopOnFirstHit, relax_pt, &hit);
      }
    } while (nodeIdx < 0xFFFFFFFE && !(stopOnFirstHit && hit.primId != uint32_t(-1))); //
  }
  // Note: commented MESH part
  // if(hit.geomId < uint32_t(-1) && ((hit.geomId >> SH_TYPE) == TYPE_MESH_TRIANGLE))
  // {
  //   const uint2 geomOffsets = m_geomData[hit.geomId & GEOM_ID_MASK].offset;
  //   hit.primId = m_primIndices[geomOffsets.x/3 + hit.primId];
  // }

  if (relax_pt->missed_hit_candidate.sdf < relax_pt->missed_hit.sdf)
    relax_pt->missed_hit = relax_pt->missed_hit_candidate;

  return hit;
}

// Functions for intersectBrickGrad

static void evalDistTrilinearDTheta(float dsdf_dtheta[8], float3 dp)
{
  dsdf_dtheta[0] = (1-dp.x)*(1-dp.y)*(1-dp.z);
  dsdf_dtheta[1] = (1-dp.x)*(1-dp.y)*(  dp.z);
  dsdf_dtheta[2] = (1-dp.x)*(  dp.y)*(1-dp.z);
  dsdf_dtheta[3] = (1-dp.x)*(  dp.y)*(  dp.z);
  dsdf_dtheta[4] = (  dp.x)*(1-dp.y)*(1-dp.z);
  dsdf_dtheta[5] = (  dp.x)*(1-dp.y)*(  dp.z);
  dsdf_dtheta[6] = (  dp.x)*(  dp.y)*(1-dp.z);
  dsdf_dtheta[7] = (  dp.x)*(  dp.y)*(  dp.z);
}

static float3 evalColorTrilinear(const float3 values[8], float3 dp)
{
  return (1-dp.x)*(1-dp.y)*(1-dp.z)*values[0] +
         (1-dp.x)*(1-dp.y)*(  dp.z)*values[1] +
         (1-dp.x)*(  dp.y)*(1-dp.z)*values[2] +
         (1-dp.x)*(  dp.y)*(  dp.z)*values[3] +
         (  dp.x)*(1-dp.y)*(1-dp.z)*values[4] +
         (  dp.x)*(1-dp.y)*(  dp.z)*values[5] +
         (  dp.x)*(  dp.y)*(1-dp.z)*values[6] +
         (  dp.x)*(  dp.y)*(  dp.z)*values[7];
}

static float3x3 evalColorTrilinearDdp(const float3 values[8], float3 dp)
{
  float3 dcolor_dx = -(1-dp.y)*(1-dp.z)*values[0] +
                     -(1-dp.y)*(  dp.z)*values[1] +
                     -(  dp.y)*(1-dp.z)*values[2] +
                     -(  dp.y)*(  dp.z)*values[3] +
                      (1-dp.y)*(1-dp.z)*values[4] +
                      (1-dp.y)*(  dp.z)*values[5] +
                      (  dp.y)*(1-dp.z)*values[6] +
                      (  dp.y)*(  dp.z)*values[7];

  float3 dcolor_dy = -(1-dp.x)*(1-dp.z)*values[0] +
                     -(1-dp.x)*(  dp.z)*values[1] +
                      (1-dp.x)*(1-dp.z)*values[2] +
                      (1-dp.x)*(  dp.z)*values[3] +
                     -(  dp.x)*(1-dp.z)*values[4] +
                     -(  dp.x)*(  dp.z)*values[5] +
                      (  dp.x)*(1-dp.z)*values[6] +
                      (  dp.x)*(  dp.z)*values[7];

  float3 dcolor_dz = -(1-dp.x)*(1-dp.y)*values[0] +
                      (1-dp.x)*(1-dp.y)*values[1] +
                     -(1-dp.x)*(  dp.y)*values[2] +
                      (1-dp.x)*(  dp.y)*values[3] +
                     -(  dp.x)*(1-dp.y)*values[4] +
                      (  dp.x)*(1-dp.y)*values[5] +
                     -(  dp.x)*(  dp.y)*values[6] +
                      (  dp.x)*(  dp.y)*values[7];

  return LiteMath::make_float3x3_by_columns(dcolor_dx, dcolor_dy, dcolor_dz);
}

static float3x3 normalizeGrad(float3 v)
{
  float3 n = v/sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
  float a = dot(v, v);
  float b = 1.0/(a*sqrt(a));

  float3 dx_dv = b*float3(v.y*v.y + v.z*v.z, -v.x*v.y, -v.x*v.z);
  float3 dy_dv = b*float3(-v.x*v.y, v.x*v.x + v.z*v.z, -v.y*v.z);
  float3 dz_dv = b*float3(-v.x*v.z, -v.y*v.z, v.x*v.x + v.y*v.y);

  return LiteMath::make_float3x3_by_columns(dx_dv, dy_dv, dz_dv);
}

static float3x3 evalDistTrilinearDdp(const float values[8], float3 dp)
{
  float ddist_dxdx = 0;

  float ddist_dxdy =  (1-dp.z)*values[0] +
                      (  dp.z)*values[1] +
                     -(1-dp.z)*values[2] +
                     -(  dp.z)*values[3] +
                     -(1-dp.z)*values[4] +
                     -(  dp.z)*values[5] +
                      (1-dp.z)*values[6] +
                      (  dp.z)*values[7];

  float ddist_dxdz = (1-dp.y)*values[0] +
                    -(1-dp.y)*values[1] +
                     (  dp.y)*values[2] +
                    -(  dp.y)*values[3] +
                    -(1-dp.y)*values[4] +
                     (1-dp.y)*values[5] +
                    -(  dp.y)*values[6] +
                     (  dp.y)*values[7];



  float ddist_dydx = (1-dp.z)*values[0] +
                     (  dp.z)*values[1] +
                    -(1-dp.z)*values[2] +
                    -(  dp.z)*values[3] +
                    -(1-dp.z)*values[4] +
                    -(  dp.z)*values[5] +
                     (1-dp.z)*values[6] +
                     (  dp.z)*values[7];

  float ddist_dydy = 0;

  float ddist_dydz = (1-dp.x)*values[0] +
                    -(1-dp.x)*values[1] +
                    -(1-dp.x)*values[2] +
                     (1-dp.x)*values[3] +
                     (  dp.x)*values[4] +
                    -(  dp.x)*values[5] +
                    -(  dp.x)*values[6] +
                     (  dp.x)*values[7];



  float ddist_dzdx = (1-dp.y)*values[0] +
                    -(1-dp.y)*values[1] +
                     (  dp.y)*values[2] +
                    -(  dp.y)*values[3] +
                    -(1-dp.y)*values[4] +
                     (1-dp.y)*values[5] +
                    -(  dp.y)*values[6] +
                     (  dp.y)*values[7];

  float ddist_dzdy = (1-dp.x)*values[0] +
                    -(1-dp.x)*values[1] +
                    -(1-dp.x)*values[2] +
                     (1-dp.x)*values[3] +
                     (  dp.x)*values[4] +
                    -(  dp.x)*values[5] +
                    -(  dp.x)*values[6] +
                     (  dp.x)*values[7];

  float ddist_dzdz = 0;

  return LiteMath::make_float3x3_by_columns(float3(ddist_dxdx, ddist_dydx, ddist_dzdx),
                                            float3(ddist_dxdy, ddist_dydy, ddist_dzdy),
                                            float3(ddist_dxdz, ddist_dydz, ddist_dzdz));
}

static void evalDistTrilinearDValues(const float values[8], float3 dp, float out_mat[24])
{
  //ddist_dx_dvalues
  out_mat[0]  = -(1-dp.y)*(1-dp.z);
  out_mat[1]  = -(1-dp.y)*(  dp.z);
  out_mat[2]  = -(  dp.y)*(1-dp.z);
  out_mat[3]  = -(  dp.y)*(  dp.z);
  out_mat[4]  =  (1-dp.y)*(1-dp.z);
  out_mat[5]  =  (1-dp.y)*(  dp.z);
  out_mat[6]  =  (  dp.y)*(1-dp.z);
  out_mat[7]  =  (  dp.y)*(  dp.z);

  //ddist_dy_dvalues
  out_mat[8]  = -(1-dp.x)*(1-dp.z);
  out_mat[9]  = -(1-dp.x)*(  dp.z);
  out_mat[10] =  (1-dp.x)*(1-dp.z);
  out_mat[11] =  (1-dp.x)*(  dp.z);
  out_mat[12] = -(  dp.x)*(1-dp.z);
  out_mat[13] = -(  dp.x)*(  dp.z);
  out_mat[14] =  (  dp.x)*(1-dp.z);
  out_mat[15] =  (  dp.x)*(  dp.z);

  //ddist_dz_dvalues
  out_mat[16] = -(1-dp.x)*(1-dp.y);
  out_mat[17] =  (1-dp.x)*(1-dp.y);
  out_mat[18] = -(1-dp.x)*(  dp.y);
  out_mat[19] =  (1-dp.x)*(  dp.y);
  out_mat[20] = -(  dp.x)*(1-dp.y);
  out_mat[21] =  (  dp.x)*(1-dp.y);
  out_mat[22] = -(  dp.x)*(  dp.y);
  out_mat[23] =  (  dp.x)*(  dp.y);
}


// Functions for intersectBrickGrad END



//it is an EXACT COPY of BVHRT::BVH2TraverseF32, just using CRT_HitDR instead of CRT_Hit
//but no change it BLAS traversal is needed
void SparseDR::BVH2TraverseF32WithGrad(uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir, float tNear,
                                             uint32_t instId, uint32_t geomId, bool stopOnFirstHit,
                                             RayDiffPayload *relax_pt,
                                             CRT_HitDR *pHit)
{
  const uint32_t bvhOffset = m_geomData[geomId].bvhOffset;

  uint32_t stack[STACK_SIZE];
  int top = 0;
  uint32_t leftNodeOffset = 0;

  const float3 rayDirInv = SafeInverse(ray_dir);
  while (top >= 0 && !(stopOnFirstHit && pHit->primId != uint32_t(-1)))
  {
    while (top >= 0 && ((leftNodeOffset & LEAF_BIT) == 0))
    {
      const BVHNodePair fatNode = m_nodePairsBLAS[bvhOffset + leftNodeOffset];

      const uint32_t node0_leftOffset = fatNode.left.leftOffset;
      const uint32_t node1_leftOffset = fatNode.right.leftOffset;

      const float2 tm0 = RayBoxIntersection2(ray_pos, rayDirInv, fatNode.left.boxMin, fatNode.left.boxMax);
      const float2 tm1 = RayBoxIntersection2(ray_pos, rayDirInv, fatNode.right.boxMin, fatNode.right.boxMax);

      const bool hitChild0 = (tm0.x <= tm0.y) && (tm0.y >= tNear) && (tm0.x <= pHit->t);
      const bool hitChild1 = (tm1.x <= tm1.y) && (tm1.y >= tNear) && (tm1.x <= pHit->t);

      // traversal decision
      leftNodeOffset = hitChild0 ? node0_leftOffset : node1_leftOffset;

      if (hitChild0 && hitChild1)
      {
        leftNodeOffset = (tm0.x <= tm1.x) ? node0_leftOffset : node1_leftOffset; // GPU style branch
        stack[top]     = (tm0.x <= tm1.x) ? node1_leftOffset : node0_leftOffset; // GPU style branch
        top++;
      }

      if (!hitChild0 && !hitChild1) // both miss, stack.pop()
      {
        top--;
        leftNodeOffset = stack[std::max(top,0)];
      }

    } // end while (searchingForLeaf)

    // leaf node, intersect triangles
    //
    if (top >= 0 && leftNodeOffset != 0xFFFFFFFF)
    {
      const uint32_t start = EXTRACT_START(leftNodeOffset);
      const uint32_t count = EXTRACT_COUNT(leftNodeOffset);
      const float tNearSdf =   tNear > 0.1f ? tNear : 0.1f;
      intersectBrickGrad(m_geomData[geomId].type, ray_flags, ray_pos, ray_dir, tNearSdf, instId, geomId, start, count, relax_pt, pHit);
    }

    // continue BVH traversal
    //
    top--;
    leftNodeOffset = stack[std::max(top,0)];

  } // end while (top >= 0)

}

//It is generally a copy of BVHRT::IntersectAllPrimitivesInLeaf, but with less types supported
//After implementing HW RT acceleration in BVHRT, this can change
void SparseDR::intersectLeafPrimitivesGrad(uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir,
                                                          float tNear, uint32_t instId, uint32_t geomId,
                                                          uint32_t a_start, uint32_t a_count,
                                                          RayDiffPayload *relax_pt, CRT_HitDR *pHit)
{
  uint32_t type = m_geomData[geomId].type;
  const float SDF_BIAS = 0.1f;
  const float tNearSdf = std::max(tNear, SDF_BIAS);
  switch (type)
  {
    // Note: commented MESH part
    // case TYPE_MESH_TRIANGLE:
    // {
    //   IntersectAllTrianglesInLeafWithGrad(ray_flags, ray_pos, ray_dir, tNear, instId, geomId, a_start, a_count, pHit);
    //   break;
    // }
    case TYPE_SDF_SBS_COL:
    {
      intersectBrickGrad(type, ray_flags, ray_pos, ray_dir, tNearSdf, instId, geomId, a_start, a_count, relax_pt, pHit);
      break;
    }
    default: break;
  }
}


float compute_dP(float3 o, float m0, float m1, float m2, float m3, float3 d3,
                 float t, float dk0, float dk1, float dk2, float dk3,
                 float dk4, float dk5, float dk6, float dk7)
{
    float dm3 = dk5 * o.z  - dk1;
    float dm4 = dk6 * o.z  - dk2;
    float dm5 = dk7 * o.z  - dk3;

    float dc0 = (dk4*o.z - dk0) + o.x*dm3 + o.y*dm4 + m0*dm5;
    float dc1 = d3.x*dm3 + d3.y*dm4 + m2*dm5 + d3.z*(dk4 + dk5*o.x + dk6*o.y + dk7*m0);
    float dc2 = m1*dm5 + d3.z*(dk5*d3.x + dk6*d3.y + dk7*m2);
    float dc3 = dk7 * m1 * d3.z;

    return dc0 + dc1*t + dc2*t*t + dc3*t*t*t;
}



//It is basically a copy of BVHRT::OctreeBrickIntersect, but with additional calculation
//of gradients. And also it supports only indexed SBS (e.g. SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F layout)
void SparseDR::intersectBrickGrad(uint32_t type, uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir,
                                  float tNear, uint32_t instId, uint32_t geomId,
                                  uint32_t bvhNodeId, uint32_t a_count,
                                  RayDiffPayload *relax_pt, CRT_HitDR *pHit)
{
  float values[8], dSDF_dvalues[8], dt_dvalues[8];
  uint32_t  missed_indices_tmp[8];

  uint32_t sdfId = m_geomData[geomId].offset.x;
  uint32_t nodeId = bvhNodeId + m_SdfSBSRoots[sdfId];
  SdfSBSHeader header = m_SdfSBSHeaders[sdfId];
  SdfSBSNode node = m_SdfSBSNodes[nodeId];

  const uint32_t v_size = header.brick_size + 2 * header.brick_pad + 1;
  const uint32_t col_off = node.data_offset + v_size * v_size * v_size;
  const bool do_comp_deriv = (ray_flags & (DR_RAY_FLAG_DDIFFUSE_DPOS | DR_RAY_FLAG_DNORM_DPOS | DR_RAY_FLAG_DDIST_DPOS)) != 0;
  const float sz = node.pos_z_lod_size & 0x0000FFFF;
  const float d = 2.0f / (sz * header.brick_size);
  const float3 brick_min_pos = float3(-1, -1, -1) + (2.0f / sz) * float3(float (node.pos_xy >> 16), float (node.pos_xy & 0x0000FFFF), float (node.pos_z_lod_size >> 16));
  const float3 brick_max_pos = brick_min_pos + (2.0f / sz) * float3(1, 1, 1);

  float qFar;
  float2 fNearFar;
  float3 start_q;


  float2 brick_fNearFar = RayBoxIntersection2(ray_pos, SafeInverse(ray_dir), brick_min_pos, brick_max_pos);
  float old_t = pHit->t;
  while (brick_fNearFar.x < brick_fNearFar.y && pHit->t == old_t)
  {
    const float3 voxelPos = floor(clamp(((ray_pos + brick_fNearFar.x * ray_dir) - brick_min_pos) * (0.5f * sz * header.brick_size), 1e-6f, header.brick_size - 1e-6f));
    const uint3 voxel_pos_u = uint3(voxelPos.x, voxelPos.y, voxelPos.z);
    const float3 min_pos = brick_min_pos + d * voxelPos;
    const float3 max_pos = min_pos + d;

    float vmin = 1.0f;
    for (int i = 0; i < 8; i++)
    {
      uint32_t vId = (voxel_pos_u.x + (i >> 2)) * v_size * v_size + (voxel_pos_u.y + ((i & 2) >> 1)) * v_size + voxel_pos_u.z + (i & 1);
      vId = m_SdfSBSData[node.data_offset + vId];

      missed_indices_tmp[i] = vId;
      values[i] = m_SdfSBSDataF[vId];
      vmin = vmin < values[i] ? vmin : values[i];
    }

    fNearFar = RayBoxIntersection2(ray_pos, SafeInverse(ray_dir), min_pos, max_pos);
    bool analytic_skip = (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_NEWTON || m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ANALYTIC) && vmin > m_preset_dr.border_relax_eps;
    if (tNear < fNearFar.x && !analytic_skip)
    {
      float3 start_pos = ray_pos + fNearFar.x * ray_dir;
      start_q = (start_pos - min_pos) * (0.5f * sz * header.brick_size);
      qFar = (fNearFar.y - fNearFar.x) * (0.5f * sz * header.brick_size);

      float prev_missed_hit_sdf = relax_pt->missed_hit.sdf;
      float t = intersectVoxelTrilinearGrad(ray_flags, ray_dir, values, dt_dvalues, d, 0.0f, qFar, start_q, true, relax_pt); //relax_pt->missed_hit.t is relative here
      float tReal = fNearFar.x + d * t;

      if ((ray_flags & DR_RAY_FLAG_BORDER) != 0)
      {
        //we found better candidate for a closest missed hit along the ray
        //we need to recalculate color, normal and derivatives in a new point
        if (relax_pt->missed_hit.sdf < prev_missed_hit_sdf && relax_pt->missed_hit.t < t)
        {
          const float3  q_ast = start_q + (relax_pt->missed_hit.t) * ray_dir;
          const float3 dp_ast = ((ray_pos + (fNearFar.x + (d * relax_pt->missed_hit.t)) * ray_dir) - brick_min_pos) * (0.5f * sz);
          relax_pt->missed_hit.t = fNearFar.x + d * relax_pt->missed_hit.t; //MultiRendrer expectes t as an absolute distance
          float3 dSDF_dpos = evalDistTrilinearGrad(values, q_ast)*(1/d); // grad

          //eval_dist_trilinear_diff calculates normal by the values in given voxel
          //however, the minimum point is often on the voxel's border and normal on the
          //border is not the same, bu we should calculate the smoothed normal because
          //we need exactly the geomentry normal, i.e. dSDF_dpos.
          //and this multiplier is a small hack how estimate this value
          float3 border_normal_mult = float3(std::abs(q_ast.x - 0.5f) > 0.5f - 1e-5f ? 0.0f : 1.0f,
                                             std::abs(q_ast.y - 0.5f) > 0.5f - 1e-5f ? 0.0f : 1.0f,
                                             std::abs(q_ast.z - 0.5f) > 0.5f - 1e-5f ? 0.0f : 1.0f);
          dSDF_dpos *= (border_normal_mult);
          float dSDF_dpos_len = length(dSDF_dpos);

          if (dSDF_dpos_len > 1e-9f)
          {
            dSDF_dpos_len = 1.f / dSDF_dpos_len;
            evalDistTrilinearDTheta(dSDF_dvalues, q_ast); // dSDF/dTheta
            for (int i=0; i<8; ++i)
            {
              relax_pt->missed_dSDF_dtheta[i] = -dSDF_dvalues[i]*dSDF_dpos_len;
            }

            float3 colors[8];
            for (int i = 0; i < 8; i++)
            {
              colors[i].x = m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 0];
              colors[i].y = m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 1];
              colors[i].z = m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 2];
            }

            relax_pt->missed_hit.color = evalColorTrilinear(colors, dp_ast);
            relax_pt->missed_hit.normal = dSDF_dpos * dSDF_dpos_len;

            for (int i = 0; i < 8; i++)
              relax_pt->missed_indices[i] = missed_indices_tmp[i];
          }
          // else: result is 0, ignore
        }
      }

      if (t <= qFar && tReal < pHit->t)
      {
        //assume 1) header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F(_IN)
        //       2) no instances

        pHit->t = tReal;
        pHit->primId = bvhNodeId;
        pHit->instId = instId;
        pHit->geomId = geomId | (type << SH_TYPE);

        //with normal smoothing normal can depend on up to 64 SDF values
        //while actual intersection position depends only on 8 main values
        //as they are stored in the same structure, we should find out where
        //to store these main values
        // uint32_t dvalues_offset = 0;
        // if (header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN)
        // {
        //   float3 p0 = start_q + t * ray_dir;
        //   dvalues_offset += p0.x < 0.5f ? 4 : 0;
        //   dvalues_offset += p0.y < 0.5f ? 2 : 0;
        //   dvalues_offset += p0.z < 0.5f ? 1 : 0;
        //   dvalues_offset *= 8;
        // }

        //calculate dt_dvalues -> stored in dSDF_dvalues
        for (int i = 0; i < 8; ++i)
          dt_dvalues[i] = 0;

        if (do_comp_deriv)
        {
          if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ST)
            dIntersect_dValues(ray_flags, ray_dir, values, d, 0.0f, qFar, start_q, dt_dvalues);

          for (int i = 0; i < 8; i++)
          {
            uint32_t vId = (voxel_pos_u.x + (i >> 2)) * v_size * v_size + (voxel_pos_u.y + ((i & 2) >> 1)) * v_size + voxel_pos_u.z + (i & 1);
            vId = m_SdfSBSData[node.data_offset + vId];

            relax_pt->dDiffuseNormal_dSd[/* dvalues_offset+ */i].index = vId;
            relax_pt->dDiffuseNormal_dSd[/* dvalues_offset+ */i].dDist = d * dt_dvalues[i]; //d(tReal)/dS
          }
        }

        //calculate hit normal and dNormal_dSd
        float3 p0 = start_q + t * ray_dir;
        float3 dSDF_dp0 = evalDistTrilinearGrad(values, p0);
        pHit->normal = normalize(dSDF_dp0);

        //dNormal_dSd
        if ((ray_flags &  DR_RAY_FLAG_DNORM_DPOS) != 0)
        {
          float3x3 dNormalize_dD = normalizeGrad(dSDF_dp0);
          float dD_d1[24];         evalDistTrilinearDValues(values, p0, dD_d1);
          float3x3 dD_d2         = evalDistTrilinearDdp(values, p0);
          float3 t1 = dD_d2*ray_dir;

          for (int i = 0; i < 8; i++) //dD_d1 = dD_d1 + (dD_d2 * ray_dir) * dt_dvalues
          {
            dD_d1[8*0 + i] += t1.x*dt_dvalues[i];
            dD_d1[8*1 + i] += t1.y*dt_dvalues[i];
            dD_d1[8*2 + i] += t1.z*dt_dvalues[i];
          }

          for (int i = 0; i < 8; i++)
            relax_pt->dDiffuseNormal_dSd[/* dvalues_offset+ */i].dNorm = dNormalize_dD * float3(dD_d1[8*0 + i], dD_d1[8*1 + i], dD_d1[8*2 + i]);
        }

        //calculate color, dDiffuse_dSc and dDiffuse_dSd
        if (true)
        {
          //Diffuse
          float3 dp = ((ray_pos + pHit->t * ray_dir) - brick_min_pos) * (0.5f * sz);
          float3 colors[8];
          for (int i = 0; i < 8; i++)
            colors[i] = float3(m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 0], m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 1], m_SdfSBSDataF[m_SdfSBSData[col_off + i] + 2]);
          pHit->color = evalColorTrilinear(colors, dp);

          //dDiffuse_dSc
          if ((ray_flags & DR_RAY_FLAG_DDIFFUSE_DCOLOR) != 0)
          {
            for (int i = 0; i < 8; i++)
            {
              float3 q = float3((i & 4) >> 2, (i & 2) >> 1, i & 1);
              float3 lq = q*dp + (1-q)*(1-dp); //linear interpolation quotients, as above
              relax_pt->dDiffuse_dSc[i].index = m_SdfSBSData[col_off + i];
              relax_pt->dDiffuse_dSc[i].value = lq.x*lq.y*lq.z;
            }
          }

          //dDiffuse_dSd
          //Diffuse = Lerp(colors, (ray_pos + t(values) * ray_dir - brick_min_pos) * (0.5f * sz))
          //dDiffuse_dValues = dLerp_d1[3x3] * 0.5f*sz*ray_dir[3x1] * dt_dvalues[1x8]
          if ((ray_flags & DR_RAY_FLAG_DDIFFUSE_DPOS) != 0)
          {
            float3x3 dLerp_d1 = evalColorTrilinearDdp(colors, dp);
            for (int i = 0; i < 8; i++)
            {
              relax_pt->dDiffuseNormal_dSd[/* dvalues_offset+ */i].dDiffuse = dLerp_d1 * (0.5f*sz*dt_dvalues[i] * ray_dir);
            }
          }
        }
        break;
      }
    }

    brick_fNearFar.x += std::max(0.0f, fNearFar.y - brick_fNearFar.x) + 1e-6f;
  }
}



//Currently it is and exact copy of BVHRT::LocalSurfaceIntersection, but it will change later
//because differential rendering of SDF requires collection additional data during intersection search
float SparseDR::intersectVoxelTrilinearGrad(uint32_t ray_flags, const float3 ray_dir, float values[8], float dValues[8], float d,
                                float qNear, float qFar, float3 start_q, bool find_missed_hit, RayDiffPayload *relax_pt)
{
  const float EPS = 1e-6f, SDF_EPS = 1e-7f;
  float d_inv = 1.0f / d;
  float t = qNear;
  bool hit = false;
  uint32_t iter = 0;

  if(find_missed_hit)
  {
    relax_pt->missed_hit_candidate.sdf = 1000.f;
  }

  float start_dist = evalDistTrilinear(values, start_q + t * ray_dir);
  if (start_dist <= SDF_EPS || m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_BBOX)
  {
    hit = true;
  }
  else if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ST)
  {
    const uint32_t ST_max_iters = 256;
    float dist = start_dist;
    float3 pp0 = start_q + t * ray_dir;

    // Borders for bisection and SDF min point
    float2 t_dsdf_l { (qFar + 2), 0.f },
           t_dsdf_r { (qFar + 1), 0.f },
           t_sdf_res{ (qFar + 1), find_missed_hit ? relax_pt->missed_hit.sdf : 0.0f };

    // SDF values in t0, tFar
    const float t0 = 0.f;
    float2 sdf_dsdf_near{ evalDistTrilinear(values, start_q + t0 * ray_dir),
                          dot(ray_dir, evalDistTrilinearGrad(values, start_q + t0 * ray_dir)) };
    float2 sdf_dsdf_far{ evalDistTrilinear(values, start_q + qFar * ray_dir),
                          dot(ray_dir, evalDistTrilinearGrad(values, start_q + qFar * ray_dir)) };

    // Checking if nearest ray point in voxel has (SDF' <= 0), set left border if true
    if (sdf_dsdf_near.y <= 0.f)
      t_dsdf_l = { 0.f, sdf_dsdf_near.y };

    while (t < qFar && dist > SDF_EPS && iter < ST_max_iters)
    {
      t += dist * d_inv;
      dist = evalDistTrilinear(values, start_q + t * ray_dir);
      float3 pp = start_q + t * ray_dir;
      iter++;

#ifdef DEBUG_PAYLOAD_STORE_SDF
        // Write minimal SDF value along the ray (found by ST)

        // if (relax_pt->sdf_i.empty())
        //   relax_pt->sdf_i.push_back(dist);
        // relax_pt->sdf_i[0] = std::min(relax_pt->sdf_i[0], dist);
#endif

      if (find_missed_hit && (ray_flags & DR_RAY_FLAG_BORDER) != 0)
      {
        // Looking for SDF min

        float2 t_dsdf_curr{ t, dot(ray_dir, evalDistTrilinearGrad(values, start_q + t * ray_dir)) };

        if (t_dsdf_curr.y <= 0.f)
        {
          t_dsdf_l = t_dsdf_curr;

          // If this is the last ST iteration for the voxel, current point has (SDF' <= 0)
          // and furthest ray point in voxel has (SDF' > 0), set ("current" var, and then) right border
          if ((t >= qFar || dist <= SDF_EPS || iter >= ST_max_iters) && sdf_dsdf_far.y > 0.f)
            t_dsdf_curr = { qFar, sdf_dsdf_far.y };
        }
        if (t_dsdf_curr.y > 0.f)
        {
          t_dsdf_r = t_dsdf_curr;

          if (t_dsdf_l.x < t_dsdf_r.x)
          {
            // Got both borders, start bisection
            const int bisec_num_iters = 12;
            for (int i = 0; i < bisec_num_iters; ++i)
            {
              t_dsdf_curr.x = (t_dsdf_l.x + t_dsdf_r.x) / 2;
              t_dsdf_curr.y = dot(ray_dir, evalDistTrilinearGrad(values, start_q + t_dsdf_curr.x * ray_dir));
              if (t_dsdf_curr.y <= 0.f)
                t_dsdf_l = t_dsdf_curr;
              else
                t_dsdf_r = t_dsdf_curr;
            }
            // Update resulting point if new sdf is lesser
            float2 t_sdf_curr;
            t_sdf_curr.x = std::abs(t_dsdf_l.y) < std::abs(t_dsdf_r.y) ? t_dsdf_l.x : t_dsdf_r.x;
            t_sdf_curr.y = evalDistTrilinear(values, start_q + t_sdf_curr.x * ray_dir);

            if (t_sdf_curr.x >= 0.f && t_sdf_curr.x <= qFar && t_sdf_curr.y > 0.f && t_sdf_curr.y < t_sdf_res.y)
            {
              t_sdf_res = t_sdf_curr;
            }
            // Bisection END, we're in (SDF' > 0) part, clear borders
            t_dsdf_l = { (qFar + 2) * d_inv, 0.f };
            t_dsdf_r = { (qFar + 1) * d_inv, 0.f };
          }
        }
      }
    }
    hit = (dist <= SDF_EPS);

    if (find_missed_hit && (ray_flags & DR_RAY_FLAG_BORDER) != 0)
    {
      if (relax_pt->missed_hit.check_vox_border == 1)
      {
        if (sdf_dsdf_near.y >= 0)
        {
          if (sdf_dsdf_near.x > t0 && sdf_dsdf_near.x < relax_pt->missed_hit.sdf) // Found better relaxation point
          {
            relax_pt->missed_hit.t = t0;
            relax_pt->missed_hit.sdf = sdf_dsdf_near.x;
          }
        }
        relax_pt->missed_hit.check_vox_border = 0;
      }
      if (sdf_dsdf_far.x > 0.f && sdf_dsdf_far.y <= 0.f)
        relax_pt->missed_hit.check_vox_border = 1;

#ifdef DEBUG_PAYLOAD_STORE_SDF
      for (int t_i = 0; t_i <= 10; ++t_i)
      {
        float t_br = float(t_i) / 10.f * qFar;
        relax_pt->sdf_i.push_back(eval_dist_trilinear(values, start_q + t_br * ray_dir));
      }
#endif

      if (t_sdf_res.x >= t0 && t_sdf_res.x <= qFar && t_sdf_res.y > 0.f && t_sdf_res.y < relax_pt->missed_hit.sdf) // Found relaxation point
      {
        relax_pt->missed_hit.t = t_sdf_res.x;
        relax_pt->missed_hit.sdf = t_sdf_res.y;
      }
    }
  }
  else //if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ANALYTIC ||
      //    m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_NEWTON ||
      //    m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_IT)
  {
    //finding exact intersection between surface sdf(x,y,z) = 0 and ray
    // based on paper "Ray Tracing of Signed Distance Function Grids,
    // Journal of Computer Graphics Techniques (JCGT), vol. 11, no. 3, 94-113, 2022"
    // http://jcgt.org/published/0011/03/06/

    // define values and constants as proposed in paper
    float s000 = values[0]*d_inv;
    float s001 = values[1]*d_inv;
    float s010 = values[2]*d_inv;
    float s011 = values[3]*d_inv;
    float s100 = values[4]*d_inv;
    float s101 = values[5]*d_inv;
    float s110 = values[6]*d_inv;
    float s111 = values[7]*d_inv;

    float a = s101-s001;

    float k0 = s000;
    float k1 = s100-s000;
    float k2 = s010-s000;
    float k3 = s110-s010-k1;
    float k4 = k0-s001;
    float k5 = k1-a;
    float k6 = k2-(s011-s001);
    float k7 = k3-(s111-s011-a);

    float3 o = start_q;
    float3 d3 = ray_dir;

    float m0 = o.x*o.y;
    float m1 = d3.x*d3.y;
    float m2 = o.x*d3.y + o.y*d3.x;
    float m3 = k5*o.z - k1;
    float m4 = k6*o.z - k2;
    float m5 = k7*o.z - k3;

    float c0 = (k4*o.z - k0) + o.x*m3 + o.y*m4 + m0*m5;
    float c1 = d3.x*m3 + d3.y*m4 + m2*m5 + d3.z*(k4 + k5*o.x + k6*o.y + k7*m0);
    float c2 = m1*m5 + d3.z*(k5*d3.x + k6*d3.y + k7*m2);
    float c3 = k7*m1*d3.z;

    // the surface is defined by equation c3*t^3 + c2*t^2 + c1*t + c0 = 0;
    // solve this equation analytically or numerically using the Newton's method
    // see "Numerical Recipes - The Art of Scientific Computing - 3rd Edition" for details

    if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ANALYTIC)
    {
      uint32_t type=0;
      float x1 = 1000;
      float x2 = 1000;
      float x3 = 1000;
      float a = c2/c3;
      float b = c1/c3;
      float c = c0/c3;
      if (std::abs(c3) > 1e-4)
      {
        type = 3;
        //it is a cubic equation, transform it to x^3 + a*x^2 + b*x + c = 0
        //use Vieta method to obtain 3 or 1 real roots

        float Q = (a*a - 3*b)/9;
        float R = (2*a*a*a - 9*a*b + 27*c)/54;
        float Q3 = Q*Q*Q;

        if (R*R < Q3) //equation has three real roots
        {
          float theta = std::acos(R/sqrt(Q3));
          Q = -2 * sqrt(Q);
          a /= 3;
          x1 = Q*std::cos(theta/3) - a;
          x2 = Q*std::cos((theta+2*M_PI)/3) - a;
          x3 = Q*std::cos((theta-2*M_PI)/3) - a;
        }
        else //equation has only one real root
        {
          float A = -sign(R)*std::pow(std::abs(R) + sqrt(R*R - Q3), 1.0f/3.0f);
          float B = Q/A;
          if (std::isinf(B)) {A = 0; B = 0;}
          x1 = A+B - a/3;
        }
      }
      else
      {
        type = 2;
        //it is a quadratic equation a*x^2 + b*x + c = 0
        a = c2;
        b = c1;
        c = c0;

        float D = b*b - 4*a*c;
        if (D > 0)
        {
          float q = -0.5f*(b + sign(b)*std::sqrt(D));
          x1 = q/a;
          x2 = c/q;
          if (std::isinf(x1)) x1 = 1000;
          if (std::isinf(x2)) x2 = 1000;
        }

        if (x1 == 1000 && x2 == 1000) // linear
        {
          type = 1;
          x1 = -c0/c1;
          if (std::isinf(x1)) x1 = 1000;
        }
      }

      x1 = x1 < 0 ? 1000 : x1;
      x2 = x2 < 0 ? 1000 : x2;
      x3 = x3 < 0 ? 1000 : x3;

      t = std::min(x1, std::min(x2,x3));
      hit = (t >= 0 && t <= qFar);


      if (find_missed_hit && (ray_flags & DR_RAY_FLAG_BORDER) != 0)
      {
        float a = 3*c3;
        float b = 2*c2;
        float c = c1;

        float t0 = 0;
        float t1 = qFar;
        float t2 = qFar;
        float t3 = qFar;

        float D = b*b - 4*a*c;
        if (D >= 0)
        {
          float q = -0.5f*(b + sign(b)*std::sqrt(D));
          t1 = std::abs(a) > EPS ? q/a : t0;
          t2 = std::abs(q) > EPS ? c/q : qFar;

          float tmp = std::min(t1,t2);
          t2 = std::max(t1, t2);
          t1 = tmp;

          t1 = clamp(t1, t0, t3);
          t2 = clamp(t2, t0, t3);
        }

        //calculate sign of initial polynom at each critical point
        //sdf0 - sdf3 are inversed sdf values
        float sdf0 = c0;
        float sdf1 = (c0 + t1*(c1 + t1*(c2 + t1*c3)));
        float sdf2 = (c0 + t2*(c1 + t2*(c2 + t2*c3)));
        float sdf3 = (c0 + t3*(c1 + t3*(c2 + t3*c3)));
        // Looking for SDF min
        float t_min = qFar + EPS;
        if (std::abs(a) > EPS)
        {
          // first or second root of (3*c3)*t^2 + (2*c2)*t + c1 = 0  (if x1 != x2)
          float root1 = -0.5f*(b + std::sqrt(D)) / a,
                root2 = -0.5f*(b - std::sqrt(D)) / a;

          // t_min = sign(a) > 0 ? std::min(root1, root2) : std::max(root1, root2);
          t_min = (sign(a) > 0) == (root1 < root2) ? root1 : root2;
        }
        else if (b < -EPS)
        {
          // root of b*x + c = 0
          t_min = -c / b;
        }

        float sdf_min = (c0 + t_min*(c1 + t_min*(c2 + t_min*c3)));

        if (relax_pt->missed_hit.check_vox_border == 1)
        {
          if (c1 <= 0) // c1 == SDF'(0)
          {
            if (sdf0 < 0.f && -sdf0*d < relax_pt->missed_hit.sdf) // Found relaxation point
            {
              relax_pt->missed_hit.t = t0;
              relax_pt->missed_hit.sdf = -sdf0*d;
            }
          }
          relax_pt->missed_hit.check_vox_border = 0;
        }

#ifdef DEBUG_PAYLOAD_STORE_SDF
        for (int t_i = 0; t_i <= 10; ++t_i)
        {
          float t_br = float(t_i) / 10.f * qFar;
          relax_pt->sdf_i.push_back(-d*(c0 + t_br*(c1 + t_br*(c2 + t_br*c3))));
        }
#endif

        if (t_min >= 0 && t_min <= qFar && sdf_min < 0.f && -sdf_min*d < relax_pt->missed_hit.sdf) // Found relaxation point
        {
          relax_pt->missed_hit.t = t_min;
          relax_pt->missed_hit.sdf = -sdf_min*d;
        }
        if (sdf3 < 0.f && -sdf3*d < relax_pt->missed_hit.sdf && (c1 + qFar*(2*c2 + qFar*3*c3)) >= 0.f) // sdf3 is SDF(qFar)
        {
          relax_pt->missed_hit.check_vox_border = 1;
          relax_pt->missed_hit_candidate.t = qFar;
          relax_pt->missed_hit_candidate.sdf = -sdf3*d;

        }
      }
    }
    else if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_NEWTON)
    {
      // our polynom is c3*t^3 + c2*t^2 + c1*t + c0 = 0;
      // it's derivative is  3*c3*t^2 + 2*c2*t + c1 = 0;
      // find where it equals 0 to determine interval where the root is located
      // by solving a quadratic equation a*x^2 + b*x + c = 0
      float a = 3*c3;
      float b = 2*c2;
      float c = c1;

      float t0 = 0;
      float t1 = qFar;
      float t2 = qFar;
      float t3 = qFar;

      float D = b*b - 4*a*c;
      if (D >= 0)
      {
        float q = -0.5f*(b + sign(b)*std::sqrt(D));
        t1 = std::abs(a) > EPS ? q/a : t0;
        t2 = std::abs(q) > EPS ? c/q : qFar;

        float tmp = std::min(t1,t2);
        t2 = std::max(t1, t2);
        t1 = tmp;

        t1 = clamp(t1, t0, t3);
        t2 = clamp(t2, t0, t3);
      }

      //calculate sign of initial polynom at each critical point
      //sdf0 - sdf3 are inversed sdf values
      float sdf0 = c0;
      float sdf1 = (c0 + t1*(c1 + t1*(c2 + t1*c3)));
      float sdf2 = (c0 + t2*(c1 + t2*(c2 + t2*c3)));
      float sdf3 = (c0 + t3*(c1 + t3*(c2 + t3*c3)));
      bool s0 = sdf0 > 0;
      bool s1 = sdf1 > 0;
      bool s2 = sdf2 > 0;
      bool s3 = sdf3 > 0;

      //determine the range to apply Newton's method
      float nwt_min = t0;
      float nwt_max = t0;
      if (s0 != s1)
      {
        nwt_min = t0;
        nwt_max = t1;
      }
      else if (s1 != s2)
      {
        nwt_min = t1;
        nwt_max = t2;
      }
      else if (s2 != s3)
      {
        nwt_min = t2;
        nwt_max = t3;
      }

      float rtn = -100;

      if (nwt_min < nwt_max)
      {
        //perform Newton's method
        const uint32_t max_iters = 10;
        uint32_t iter = 0;
        rtn = 0.5f*(nwt_min + nwt_max);
        float f = 1000;
        while (iter < max_iters && std::abs(f) >= SDF_EPS)
        {
          f = c0 + rtn*(c1 + rtn*(c2 + rtn*c3));
          float df = c1 + rtn*(2*c2 + rtn*3*c3);
          float dx = f/(df + sign(df)*1e-9f);
          rtn -= dx;
          iter++;
        }
        t = rtn;
        hit = (t >= 0 && t <= qFar && std::abs(f) < SDF_EPS);
      }
      else
      {
        //no hit
        hit = false;
      }

      if (find_missed_hit && (ray_flags & DR_RAY_FLAG_BORDER) != 0)
      {
        // Looking for SDF min
        float t_min = qFar + EPS;
        if (std::abs(a) > EPS)
        {
          // first or second root of (3*c3)*t^2 + (2*c2)*t + c1 = 0  (if x1 != x2)
          float root1 = -0.5f*(b + std::sqrt(D)) / a,
                root2 = -0.5f*(b - std::sqrt(D)) / a;

          // t_min = sign(a) > 0 ? std::min(root1, root2) : std::max(root1, root2);
          t_min = (sign(a) > 0) == (root1 < root2) ? root1 : root2;
        }
        else if (b < -EPS)
        {
          // root of b*x + c = 0
          t_min = -c / b;
        }

        float sdf_min = (c0 + t_min*(c1 + t_min*(c2 + t_min*c3)));

        if (relax_pt->missed_hit.check_vox_border == 1)
        {
          if (c1 <= 0) // c1 == SDF'(0)
          {
            if (sdf0 < 0.f && -sdf0*d < relax_pt->missed_hit.sdf) // Found relaxation point
            {
              relax_pt->missed_hit.t = t0;
              relax_pt->missed_hit.sdf = -sdf0*d;
            }
          }
          relax_pt->missed_hit.check_vox_border = 0;
        }

#ifdef DEBUG_PAYLOAD_STORE_SDF
        for (int t_i = 0; t_i <= 10; ++t_i)
        {
          float t_br = float(t_i) / 10.f * qFar;
          relax_pt->sdf_i.push_back(-d*(c0 + t_br*(c1 + t_br*(c2 + t_br*c3))));
        }
#endif

        if (t_min >= 0 && t_min <= qFar && sdf_min < 0.f && -sdf_min*d < relax_pt->missed_hit.sdf) // Found relaxation point
        {
          relax_pt->missed_hit.t = t_min;
          relax_pt->missed_hit.sdf = -sdf_min*d;
        }
        if (sdf3 < 0.f && -sdf3*d < relax_pt->missed_hit.sdf && (c1 + qFar*(2*c2 + qFar*3*c3)) >= 0.f) // sdf3 is SDF(qFar)
        {
          relax_pt->missed_hit.check_vox_border = 1;
          relax_pt->missed_hit_candidate.t = qFar;
          relax_pt->missed_hit_candidate.sdf = -sdf3*d;

        }
      }
    }
    else //if (m_preset_dr.dr_sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_IT)
    {
      const uint32_t IT_max_iters = 256;
      const float k = 2;

      float e = 0.1f*qFar;
      float t_max = std::abs(c3) < EPS ? 1e6f : -c2/(3*c3);
      float df_max = 3*c3*t_max*t_max + 2*c2*t_max + c1;

      float dist = start_dist;
      float3 pp = start_q + t * ray_dir;

      while (t < qFar && dist > SDF_EPS && iter < IT_max_iters)
      {
        float df_1 = 3*c3*t*t + 2*c2*t + c1;
        float df_2 = 3*c3*(t+e)*(t+e) + 2*c2*(t+e) + c1;
        float L = (t_max > t && t_max < t + e) ? std::max(df_max, std::max(df_1, df_2)) : std::max(df_1, df_2);
        L = std::max(L, EPS);
        float s = std::min((dist*d_inv)/L, e);
        t += s;
        e = k*s;
        dist = evalDistTrilinear(values, start_q + t * ray_dir);
        pp = start_q + t * ray_dir;
        iter++;
      }
      hit = (dist <= SDF_EPS);

    }

    if (hit && (ray_flags & (DR_RAY_FLAG_DDIFFUSE_DPOS | DR_RAY_FLAG_DNORM_DPOS | DR_RAY_FLAG_DDIST_DPOS)) != 0)
    {
      float dP_dt = 3.f*c3*t*t + 2.f*c2*t + c1;
      float inv_dP_dt = -1.f / dP_dt;

      dValues[0] = compute_dP(o, m0,m1,m2,m3,d3,t,-1,-1,-1, 0,-1,-1,-1, 0) * d_inv * inv_dP_dt;
      dValues[1] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0, 0, 0,-1,+1,+1,-1) * d_inv * inv_dP_dt;
      dValues[2] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0,+1,-1, 0, 0,+1, 0) * d_inv * inv_dP_dt;
      dValues[3] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0, 0, 0, 0, 0,-1,+1) * d_inv * inv_dP_dt;
      dValues[4] = compute_dP(o, m0,m1,m2,m3,d3,t, 0,+1, 0,-1, 0,+1, 0,-1) * d_inv * inv_dP_dt;
      dValues[5] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0, 0, 0, 0,-1, 0,+1) * d_inv * inv_dP_dt;
      dValues[6] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0, 0,+1, 0, 0, 0,+1) * d_inv * inv_dP_dt;
      dValues[7] = compute_dP(o, m0,m1,m2,m3,d3,t, 0, 0, 0, 0, 0, 0, 0,-1) * d_inv * inv_dP_dt;
    }
  }

  return hit ? t : qFar + EPS;
}

void SparseDR::dIntersect_dValues(uint32_t ray_flags, const float3 ray_dir, float values[8], float d,
                                        float qNear, float qFar, float3 start_q, float out_dValues[8])
{
  //use finite differences to calculate dValues for sphere tracing
  float delta = 0.001f;
  RayDiffPayload relax_pt;

  for (int i = 0; i < 8; i++)
  {
    values[i] += delta;
    float d1 = intersectVoxelTrilinearGrad(ray_flags, ray_dir, values, out_dValues, d, qNear, qFar, start_q, false, &relax_pt);
    values[i] -= 2 * delta;
    float d2 = intersectVoxelTrilinearGrad(ray_flags, ray_dir, values, out_dValues, d, qNear, qFar, start_q, false, &relax_pt);
    values[i] += delta;
    out_dValues[i] = (d1 - d2) / (2 * delta);
  }
}