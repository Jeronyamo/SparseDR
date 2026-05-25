#include "SparseDR.h"


// Common

static inline float3 EyeRayDirNormalized(float x, float y, float4x4 a_mViewProjInv)
{
  float4 pos = float4(2.0f*x - 1.0f, -2.0f*y + 1.0f, 1.0f, 1.0f );
  pos = a_mViewProjInv * pos;
  pos /= pos.w;
  return normalize(to_float3(pos));
}

static inline float3 mymul4x3(float4x4 m, float3 v)
{
  return to_float3(m*to_float4(v, 1.0f));
}

static inline void transform_ray3f(float4x4 a_mWorldViewInv,
                                   float3* ray_pos, float3* ray_dir)
{
  float3 pos  = mymul4x3(a_mWorldViewInv, (*ray_pos));
  float3 pos2 = mymul4x3(a_mWorldViewInv, ((*ray_pos) + 100.0f*(*ray_dir)));

  float3 diff = pos2 - pos;

  (*ray_pos)  = pos;
  (*ray_dir)  = normalize(diff);
}

bool SparseDR::needNormal()
{
  return m_preset.render_mode == MULTI_RENDER_MODE_LAMBERT_NO_TEX ||
         m_preset.render_mode == MULTI_RENDER_MODE_LAMBERT ||
         m_preset.render_mode == MULTI_RENDER_MODE_NORMAL  ||
         m_preset.render_mode == MULTI_RENDER_MODE_LOD ||
         m_preset.render_mode == MULTI_RENDER_MODE_PHONG_NO_TEX ||
         m_preset.render_mode == MULTI_RENDER_MODE_PHONG;
}

float SparseDR::evalDistTrilinear(const float values[8], float3 dp)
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

float3 SparseDR::evalDistTrilinearGrad(const float values[8], float3 dp)
{
  float ddist_dx = -(1-dp.y)*(1-dp.z)*values[0] +
                   -(1-dp.y)*(  dp.z)*values[1] +
                   -(  dp.y)*(1-dp.z)*values[2] +
                   -(  dp.y)*(  dp.z)*values[3] +
                    (1-dp.y)*(1-dp.z)*values[4] +
                    (1-dp.y)*(  dp.z)*values[5] +
                    (  dp.y)*(1-dp.z)*values[6] +
                    (  dp.y)*(  dp.z)*values[7];

  float ddist_dy = -(1-dp.x)*(1-dp.z)*values[0] +
                   -(1-dp.x)*(  dp.z)*values[1] +
                    (1-dp.x)*(1-dp.z)*values[2] +
                    (1-dp.x)*(  dp.z)*values[3] +
                   -(  dp.x)*(1-dp.z)*values[4] +
                   -(  dp.x)*(  dp.z)*values[5] +
                    (  dp.x)*(1-dp.z)*values[6] +
                    (  dp.x)*(  dp.z)*values[7];

  float ddist_dz = -(1-dp.x)*(1-dp.y)*values[0] +
                    (1-dp.x)*(1-dp.y)*values[1] +
                   -(1-dp.x)*(  dp.y)*values[2] +
                    (1-dp.x)*(  dp.y)*values[3] +
                   -(  dp.x)*(1-dp.y)*values[4] +
                    (  dp.x)*(1-dp.y)*values[5] +
                   -(  dp.x)*(  dp.y)*values[6] +
                    (  dp.x)*(  dp.y)*values[7];

  return float3(ddist_dx, ddist_dy, ddist_dz);
}

//transition from 0 (x=edge0) to 1 (x=edge1)
static float step(float edge0, float edge1, float x)
{
  float t = clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
  return t;
}

uint32_t SparseDR::encodeRGBA8(float4 c)
{
  uint4 col = uint4(255 * clamp(c, float4(0,0,0,0), float4(1,1,1,1)));
  return (col.w<<24) | (col.z<<16) | (col.y<<8) | col.x;
}

float4 SparseDR::decodeRGBA8(uint32_t c)
{
  uint4 col = uint4(c & 0xFF, (c>>8) & 0xFF, (c>>16) & 0xFF, (c>>24) & 0xFF);
  return float4(col.x * (1.0f/255.0f), col.y * (1.0f/255.0f), col.z * (1.0f/255.0f), col.w * (1.0f/255.0f));
}

//Octahedral Normal Vectors (ONV) encoding https://jcgt.org/published/0003/02/01/
float2 SparseDR::encodeNormal(float3 v)
{
  float2 p = float2(v.x, v.y) * (1.0f / (std::abs(v.x) + std::abs(v.y) + std::abs(v.z)));
  float2 signNotZero = float2((p.x >= 0.0f) ? +1.0f : -1.0f, (p.y >= 0.0f) ? +1.0f : -1.0f);
  return (v.z <= 0.0f) ? ((1.0f - abs(float2(p.y, p.x))) * signNotZero) : p;
}

//Octahedral Normal Vectors (ONV) decoding https://jcgt.org/published/0003/02/01/
float3 SparseDR::decodeNormal(float2 e)
{
  float3 v = float3(e.x, e.y, 1.0f - std::abs(e.x) - std::abs(e.y));
  if (v.z < 0.0f)
  {
    float vx = v.x;
    v.x = (1.0f - std::abs(v.y)) * ((v.x >= 0.0f) ? +1.0f : -1.0f);
    v.y = (1.0f - std::abs( vx)) * ((v.y >= 0.0f) ? +1.0f : -1.0f);
  }
  return normalize(v);
}

static uint3 pcg3d(uint3 v)
{
    v = v * 1664525u + 1013904223u;

    v.x += v.y*v.z;
    v.y += v.z*v.x;
    v.z += v.x*v.y;

    v.x ^= v.x >> 16u;
    v.y ^= v.y >> 16u;
    v.z ^= v.z >> 16u;

    v.x += v.y*v.z;
    v.y += v.z*v.x;
    v.z += v.x*v.y;

    return v;
}

float3 SparseDR::rand3(uint32_t x, uint32_t y, uint32_t iter)
{
  x = x + 1233u*(iter+m_seed) % 171u;
  y = y + 453u*(iter+m_seed) % 765u;
  uint3 v = uint3(x, y, x ^ y);

  // http://www.jcgt.org/published/0009/03/02/
  v = v * 1664525u + 1013904223u;

  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;

  v.x ^= v.x >> 16u;
  v.y ^= v.y >> 16u;
  v.z ^= v.z >> 16u;

  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;

  return float3(v) * (1.0f/float(0xffffffffu));
}

float2 SparseDR::rand2(uint32_t x, uint32_t y, uint32_t iter)
{
  float3 r3 = rand3(x, y, iter);
  return float2(r3.x, r3.y);
}


// Rendering

void SparseDR::castRay(uint32_t tidX, float4* out_color)
{
  if (tidX >= m_packedXY.size())
    return;

  const uint32_t XY = m_packedXY[tidX];
  const uint32_t x  = (XY & 0x0000FFFF);
  const uint32_t y  = (XY & 0xFFFF0000) >> 16;

  if (x >= m_width || y >= m_height)
    return;

  float4 res_color = float4(0,0,0,0);
  uint32_t spp_sqrt = uint32_t(sqrt(m_preset.spp));
  float i_spp_sqrt = 1.0f/spp_sqrt;

  for (uint32_t i = 0; i < m_preset.spp; i++)
  {
    float2 d = m_preset.ray_gen_mode == RAY_GEN_MODE_RANDOM ? rand2(x, y, i + m_seed % 2) : i_spp_sqrt*float2(i/spp_sqrt+0.5, i%spp_sqrt+0.5);
    float4 rayPosAndNear, rayDirAndFar;
    kernel_initEyeRay(tidX, d, &rayPosAndNear, &rayDirAndFar);
    float4 tmp_color = kernel_rayTrace(tidX, &rayPosAndNear, &rayDirAndFar);
    if (m_preset_dr.debug_render_mode == DR_DEBUG_RENDER_MODE_BRICK_BORDER && tmp_color.x == 0.25f && tmp_color.y == 1.f && tmp_color.z == 1.f)
    {
      res_color = m_preset.spp * tmp_color;
      break;
    }
    res_color += tmp_color;
  }
  out_color[y * m_width + x] = res_color / float4(m_preset.spp);
}


// Intersect

float SparseDR::loadDistTricubic(uint32_t nodeId, float3 voxelPos, uint32_t v_size, float sz_inv, const SdfSBSHeader &header, float values[64])
{
  float vmin = 1e6f;

  if (header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F ||
      header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN)
  {
    uint32_t v_off = m_SdfSBSNodes[nodeId].data_offset;

    float3 p0 = float3(int3(voxelPos)) - 1;

    for (int x = 0; x < 4; x++)
    {
      for (int y = 0; y < 4; y++)
      {
        for (int z = 0; z < 4; z++)
        {
          float3 vPos = p0 + float3(x, y, z);
          uint32_t vId = SBS_v_to_i(vPos.x, vPos.y, vPos.z, v_size, header.brick_pad);

          values[16 * z + 4 * y + x] = m_SdfSBSDataF[m_SdfSBSData[v_off + vId]];
          vmin = std::min(vmin, values[16 * z + 4 * y + x]);
        }
      }
    }
  }
  else
  {
    uint32_t v_off = m_SdfSBSNodes[nodeId].data_offset;
    uint32_t vals_per_int = 4 / header.bytes_per_value;
    uint32_t bits = 8 * header.bytes_per_value;
    uint32_t max_val = header.bytes_per_value == 4 ? 0xFFFFFFFF : ((1 << bits) - 1);
    float d_max = 1.73205081f * sz_inv;
    float mult = 2 * d_max / max_val;

    float3 p0 = float3(int3(voxelPos)) - 1;

    for (int x = 0; x < 4; x++)
    {
      for (int y = 0; y < 4; y++)
      {
        for (int z = 0; z < 4; z++)
        {
          float3 vPos = p0 + float3(x, y, z);
          uint32_t vId = SBS_v_to_i(vPos.x, vPos.y, vPos.z, v_size, header.brick_pad);

          values[16 * z + 4 * y + x] = -d_max + mult * ((m_SdfSBSData[v_off + vId / vals_per_int] >> (bits * (vId % vals_per_int))) & max_val);
          vmin = std::min(vmin, values[16 * z + 4 * y + x]);
        }
      }
    }
  }

  return vmin;
}

float SparseDR::loadDistTrilinear(uint32_t nodeId, float3 voxelPos, uint32_t v_size, float sz_inv, const SdfSBSHeader &header, float values[8])
{
  float vmin = 1e6f;

  if (header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F ||
      header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN)
  {
    uint32_t v_off = m_SdfSBSNodes[nodeId].data_offset;

    for (int i = 0; i < 8; i++)
    {
      uint3 vPos = uint3(voxelPos) + uint3((i & 4) >> 2, (i & 2) >> 1, i & 1);
      uint32_t vId = SBS_v_to_i(vPos.x, vPos.y, vPos.z, v_size, header.brick_pad);
      values[i] = m_SdfSBSDataF[m_SdfSBSData[v_off + vId]];
      vmin = std::min(vmin, values[i]);
    }
  }
  else
  {
    uint32_t v_off = m_SdfSBSNodes[nodeId].data_offset;
    uint32_t vals_per_int = 4 / header.bytes_per_value;
    uint32_t bits = 8 * header.bytes_per_value;
    uint32_t max_val = header.bytes_per_value == 4 ? 0xFFFFFFFF : ((1 << bits) - 1);
    float d_max = 1.73205081f * sz_inv;
    float mult = 2 * d_max / max_val;
    for (int i = 0; i < 8; i++)
    {
      uint3 vPos = uint3(voxelPos) + uint3((i & 4) >> 2, (i & 2) >> 1, i & 1);
      uint32_t vId = SBS_v_to_i(vPos.x, vPos.y, vPos.z, v_size, header.brick_pad);;
      values[i] = -d_max + mult * ((m_SdfSBSData[v_off + vId / vals_per_int] >> (bits * (vId % vals_per_int))) & max_val);
      vmin = std::min(vmin, values[i]);
    }
  }

  return vmin;
}


void SparseDR::intersectBrick(uint32_t type, const float3 ray_pos, const float3 ray_dir,
                                          float tNear, uint32_t instId, uint32_t geomId,
                                          uint32_t bvhNodeId, uint32_t a_count,
                                          CRT_Hit *pHit)
{
  const float brick_border_width = 0.004f;
  float tricub_values[64], trilinear_values[8]; // values

  uint32_t nodeId, primId;
  float d, qNear, qFar;
  float2 fNearFar;
  float3 start_q;

  qNear = 1.0f;

  uint32_t sdfId =  m_geomData[geomId].offset.x;
  primId = bvhNodeId; //id of bbox in BLAS
  nodeId = primId + m_SdfSBSRoots[sdfId];
  SdfSBSHeader header = m_SdfSBSHeaders[sdfId];
  uint32_t v_size = header.brick_size + 2*header.brick_pad + 1;

  float px = m_SdfSBSNodes[nodeId].pos_xy >> 16;
  float py = m_SdfSBSNodes[nodeId].pos_xy & 0x0000FFFF;
  float pz = m_SdfSBSNodes[nodeId].pos_z_lod_size >> 16;
  float sz = m_SdfSBSNodes[nodeId].pos_z_lod_size & 0x0000FFFF;
  float sz_inv = 2.0f/sz;

  d = 2.0f/(sz*header.brick_size);

  float3 brick_min_pos = float3(-1,-1,-1) + sz_inv*float3(px,py,pz);
  float3 brick_max_pos = brick_min_pos + sz_inv*float3(1,1,1);
  float3 brick_size = brick_max_pos - brick_min_pos;

  float2 brick_fNearFar = RayBoxIntersection2(ray_pos, SafeInverse(ray_dir), brick_min_pos, brick_max_pos);
  if (m_preset_dr.debug_render_mode == DR_DEBUG_RENDER_MODE_BRICK_BORDER && brick_fNearFar.x < brick_fNearFar.y)
  {
    float3 hit_pos = ray_pos + brick_fNearFar.x*ray_dir;
    int border_hits = int(abs(hit_pos.x - brick_min_pos.x) < brick_border_width) + int(abs(hit_pos.y - brick_min_pos.y) < brick_border_width) + int(abs(hit_pos.z - brick_min_pos.z) < brick_border_width);
    border_hits    += int(abs(hit_pos.x - brick_max_pos.x) < brick_border_width) + int(abs(hit_pos.y - brick_max_pos.y) < brick_border_width) + int(abs(hit_pos.z - brick_max_pos.z) < brick_border_width);
    bool hits_border = border_hits >= 2;
    if (hits_border && pHit->t > brick_fNearFar.x)
    {
      pHit->primId = 0xFFFFFFFF;
      pHit->instId = 369;
      pHit->t = 0.f;
      return;
    }
  }
  float old_t = pHit->t;
  while (brick_fNearFar.x < brick_fNearFar.y && pHit->t == old_t)
  {
    float3 hit_pos = ray_pos + brick_fNearFar.x*ray_dir;
    float3 local_pos = (hit_pos - brick_min_pos) * (0.5f*sz*header.brick_size);
    float3 voxelPos = floor(clamp(local_pos, 1e-6f, header.brick_size-1e-6f));

    float3 min_pos = brick_min_pos + d*voxelPos;
    float3 max_pos = min_pos + d*float3(1,1,1);
    float3 size = max_pos - min_pos;

    float vmin = 0;

    if (m_preset.interpolation_mode == INTERPOLATION_MODE_TRILINEAR)
    {
      vmin = loadDistTrilinear(nodeId, voxelPos, v_size, sz_inv, header, trilinear_values);
    }
    else
    {
      vmin = loadDistTricubic(nodeId, voxelPos, v_size, sz_inv, header, tricub_values);
    }

    fNearFar = RayBoxIntersection2(ray_pos, SafeInverse(ray_dir), min_pos, max_pos);
    if (tNear < fNearFar.x && vmin <= 0.0f)
    {
      float3 start_pos = ray_pos + fNearFar.x*ray_dir;
      start_q = (start_pos - min_pos) * (0.5f*sz*header.brick_size);
      qFar = (fNearFar.y - fNearFar.x) * (0.5f*sz*header.brick_size);

      if (m_preset.interpolation_mode == INTERPOLATION_MODE_TRILINEAR)
      {
        intersectVoxelTrilinear(type, ray_dir, instId, geomId, trilinear_values, nodeId, primId, d, 0.0f, qFar, fNearFar, start_q, /*in */
                               pHit); /*out*/
      }
      else
      {
        intersectVoxelTricubic(type, ray_dir, instId, geomId, tricub_values, nodeId, primId, d, 0.0f, qFar, fNearFar, start_q, /*in */
                               pHit);
      }

      if (m_preset.interpolation_mode == INTERPOLATION_MODE_TRILINEAR && header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN &&
          m_preset.normal_mode == NORMAL_MODE_SDF_SMOOTHED &&
          needNormal() && pHit->t != old_t)
      {
        const float beta = 0.5f;
        float3 dp = start_q + ((pHit->t - fNearFar.x)/d)*ray_dir; //linear interpolation coefficients in voxels

        float3 normals[8];
        float values_n[8];
        for (int i=0;i<8;i++)
          normals[i] = float3(0,0,0);

        float3 nmq = float3(0.5f,0.5f,0.5f);
        nmq.x = dp.x < 0.5f ? step(-beta, beta, dp.x) : step(-beta, beta, dp.x - 1.0f);
        nmq.y = dp.y < 0.5f ? step(-beta, beta, dp.y) : step(-beta, beta, dp.y - 1.0f);
        nmq.z = dp.z < 0.5f ? step(-beta, beta, dp.z) : step(-beta, beta, dp.z - 1.0f);

        int3 voxelPos0 = int3((int)(dp.x < 0.5f ? voxelPos.x - 1 : voxelPos.x),
                              (int)(dp.y < 0.5f ? voxelPos.y - 1 : voxelPos.y),
                              (int)(dp.z < 0.5f ? voxelPos.z - 1 : voxelPos.z));
        for (int i=0;i<8;i++)
        {
          int3 VoxelPosI = voxelPos0 + int3((i & 4) >> 2, (i & 2) >> 1, i & 1);
          int3 BrickPosI = int3((VoxelPosI.x >= 0 ? (VoxelPosI.x < header.brick_size ? 0 : 1) : -1),
                                (VoxelPosI.y >= 0 ? (VoxelPosI.y < header.brick_size ? 0 : 1) : -1),
                                (VoxelPosI.z >= 0 ? (VoxelPosI.z < header.brick_size ? 0 : 1) : -1));

          uint32_t neighborId = 0;
          neighborId += 3*3 * (BrickPosI.x + 1);
          neighborId +=   3 * (BrickPosI.y + 1);
          neighborId +=       (BrickPosI.z + 1);

          float3 dVoxelPos = float3(VoxelPosI) - voxelPos;
          uint32_t neighbor_nodeId;
          float3   neighbor_voxelPos;

          if (neighborId == 9+3+1)//we have our neighbor voxel in the same brick
          {
            neighbor_nodeId = nodeId;
            neighbor_voxelPos = float3(VoxelPosI);
          }
          else //we have our neighbor voxel in a different brick, read it from neigbors data
          {
            uint32_t v_off = m_SdfSBSNodes[nodeId].data_offset;
            uint32_t neighbors_data_offset = v_size*v_size*v_size + 8;

            neighbor_nodeId = m_SdfSBSData[v_off + neighbors_data_offset + neighborId];
            neighbor_voxelPos = float3(VoxelPosI) - header.brick_size*float3(BrickPosI);
          }

          if (neighbor_nodeId != INVALID_IDX)
          {
            loadDistTrilinear(neighbor_nodeId, neighbor_voxelPos, v_size, sz_inv, header, values_n);
            normals[i] = normalize(evalDistTrilinearGrad(values_n, dp - dVoxelPos));
          }
        }

        float3 smoothed_norm = (1-nmq.x)*(1-nmq.y)*(1-nmq.z)*normals[0] +
                               (1-nmq.x)*(1-nmq.y)*(  nmq.z)*normals[1] +
                               (1-nmq.x)*(  nmq.y)*(1-nmq.z)*normals[2] +
                               (1-nmq.x)*(  nmq.y)*(  nmq.z)*normals[3] +
                               (  nmq.x)*(1-nmq.y)*(1-nmq.z)*normals[4] +
                               (  nmq.x)*(1-nmq.y)*(  nmq.z)*normals[5] +
                               (  nmq.x)*(  nmq.y)*(1-nmq.z)*normals[6] +
                               (  nmq.x)*(  nmq.y)*(  nmq.z)*normals[7];
        smoothed_norm = normalize(smoothed_norm);
        float2 encoded_norm = encodeNormal(smoothed_norm);

        pHit->coords[2] = encoded_norm.x;
        pHit->coords[3] = encoded_norm.y;
      }
    }

    brick_fNearFar.x += std::max(0.0f, fNearFar.y-brick_fNearFar.x) + 1e-6f;
  }

  //ray hit a brick
  if (pHit->t < old_t)
  {
    float3 pos = ray_pos + pHit->t*ray_dir;
    float3 dp = (pos - brick_min_pos)*(0.5f*sz);

    if (header.aux_data == SDF_SBS_NODE_LAYOUT_DX_UV16)
    {
      uint32_t vals_per_int = 4/header.bytes_per_value;
      uint32_t t_off = m_SdfSBSNodes[nodeId].data_offset + (v_size*v_size*v_size+vals_per_int-1)/vals_per_int;

      pHit->coords[0] = (1-dp.x)*(1-dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+0] >> 16)) +
                        (1-dp.x)*(1-dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+1] >> 16)) +
                        (1-dp.x)*(  dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+2] >> 16)) +
                        (1-dp.x)*(  dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+3] >> 16)) +
                        (  dp.x)*(1-dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+4] >> 16)) +
                        (  dp.x)*(1-dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+5] >> 16)) +
                        (  dp.x)*(  dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+6] >> 16)) +
                        (  dp.x)*(  dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+7] >> 16));

      pHit->coords[1] = (1-dp.x)*(1-dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+0] & 0xFFFF)) +
                        (1-dp.x)*(1-dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+1] & 0xFFFF)) +
                        (1-dp.x)*(  dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+2] & 0xFFFF)) +
                        (1-dp.x)*(  dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+3] & 0xFFFF)) +
                        (  dp.x)*(1-dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+4] & 0xFFFF)) +
                        (  dp.x)*(1-dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+5] & 0xFFFF)) +
                        (  dp.x)*(  dp.y)*(1-dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+6] & 0xFFFF)) +
                        (  dp.x)*(  dp.y)*(  dp.z)*(1.5259022e-5f*float(m_SdfSBSData[t_off+7] & 0xFFFF));
    }
    else if (header.aux_data == SDF_SBS_NODE_LAYOUT_DX_RGB8)
    {
      uint32_t vals_per_int = 4/header.bytes_per_value;
      uint32_t t_off = m_SdfSBSNodes[nodeId].data_offset + (v_size*v_size*v_size+vals_per_int-1)/vals_per_int;

      float3 color = (1-dp.x)*(1-dp.y)*(1-dp.z)*float3((m_SdfSBSData[t_off+0] >> 0) & 0xFF, (m_SdfSBSData[t_off+0] >> 8) & 0xFF, (m_SdfSBSData[t_off+0] >> 16) & 0xFF) +
                     (1-dp.x)*(1-dp.y)*(  dp.z)*float3((m_SdfSBSData[t_off+1] >> 0) & 0xFF, (m_SdfSBSData[t_off+1] >> 8) & 0xFF, (m_SdfSBSData[t_off+1] >> 16) & 0xFF) +
                     (1-dp.x)*(  dp.y)*(1-dp.z)*float3((m_SdfSBSData[t_off+2] >> 0) & 0xFF, (m_SdfSBSData[t_off+2] >> 8) & 0xFF, (m_SdfSBSData[t_off+2] >> 16) & 0xFF) +
                     (1-dp.x)*(  dp.y)*(  dp.z)*float3((m_SdfSBSData[t_off+3] >> 0) & 0xFF, (m_SdfSBSData[t_off+3] >> 8) & 0xFF, (m_SdfSBSData[t_off+3] >> 16) & 0xFF) +
                     (  dp.x)*(1-dp.y)*(1-dp.z)*float3((m_SdfSBSData[t_off+4] >> 0) & 0xFF, (m_SdfSBSData[t_off+4] >> 8) & 0xFF, (m_SdfSBSData[t_off+4] >> 16) & 0xFF) +
                     (  dp.x)*(1-dp.y)*(  dp.z)*float3((m_SdfSBSData[t_off+5] >> 0) & 0xFF, (m_SdfSBSData[t_off+5] >> 8) & 0xFF, (m_SdfSBSData[t_off+5] >> 16) & 0xFF) +
                     (  dp.x)*(  dp.y)*(1-dp.z)*float3((m_SdfSBSData[t_off+6] >> 0) & 0xFF, (m_SdfSBSData[t_off+6] >> 8) & 0xFF, (m_SdfSBSData[t_off+6] >> 16) & 0xFF) +
                     (  dp.x)*(  dp.y)*(  dp.z)*float3((m_SdfSBSData[t_off+7] >> 0) & 0xFF, (m_SdfSBSData[t_off+7] >> 8) & 0xFF, (m_SdfSBSData[t_off+7] >> 16) & 0xFF);

      color = clamp(floor(color + 0.5f), 0.0f, 255.0f);

      pHit->coords[0] = color.x + color.y/256.0f;
      pHit->coords[1] = color.z;

    }
    else if (header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F ||
             header.aux_data == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN)
    {
      uint32_t t_off = m_SdfSBSNodes[nodeId].data_offset + v_size*v_size*v_size;

      float3 color = (1-dp.x)*(1-dp.y)*(1-dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+0]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+0]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+0]+2]) +
                     (1-dp.x)*(1-dp.y)*(  dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+1]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+1]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+1]+2]) +
                     (1-dp.x)*(  dp.y)*(1-dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+2]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+2]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+2]+2]) +
                     (1-dp.x)*(  dp.y)*(  dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+3]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+3]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+3]+2]) +
                     (  dp.x)*(1-dp.y)*(1-dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+4]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+4]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+4]+2]) +
                     (  dp.x)*(1-dp.y)*(  dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+5]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+5]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+5]+2]) +
                     (  dp.x)*(  dp.y)*(1-dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+6]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+6]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+6]+2]) +
                     (  dp.x)*(  dp.y)*(  dp.z)*float3(m_SdfSBSDataF[m_SdfSBSData[t_off+7]+0], m_SdfSBSDataF[m_SdfSBSData[t_off+7]+1], m_SdfSBSDataF[m_SdfSBSData[t_off+7]+2]);

      color = clamp(floor(255.0f*color + 0.5f), 0.0f, 255.0f);

      pHit->coords[0] = color.x + color.y/256.0f;
      pHit->coords[1] = color.z;
    }
  }
  else if (m_preset_dr.debug_render_mode == DR_DEBUG_RENDER_MODE_BRICK_BORDER && brick_fNearFar.x < brick_fNearFar.y)
  {
    float3 hit_pos = ray_pos + brick_fNearFar.y*ray_dir;
    int border_hits = int(abs(hit_pos.x - brick_min_pos.x) < brick_border_width) + int(abs(hit_pos.y - brick_min_pos.y) < brick_border_width) + int(abs(hit_pos.z - brick_min_pos.z) < brick_border_width);
    border_hits    += int(abs(hit_pos.x - brick_max_pos.x) < brick_border_width) + int(abs(hit_pos.y - brick_max_pos.y) < brick_border_width) + int(abs(hit_pos.z - brick_max_pos.z) < brick_border_width);
    bool hits_border = border_hits >= 2;
    if (hits_border && pHit->t > brick_fNearFar.y)
    {
      pHit->primId = 0xFFFFFFFF;
      pHit->instId = 369;
      pHit->t = 0.f;
    }
  }
}



static inline uint32_t SuperBlockIndex2DOpt(uint32_t tidX, uint32_t tidY, uint32_t a_width)
{
  const uint32_t inBlockIdX = tidX & 0x00000003; // 4x4 blocks
  const uint32_t inBlockIdY = tidY & 0x00000003; // 4x4 blocks
  const uint32_t localIndex = inBlockIdY*4 + inBlockIdX;
  const uint32_t wBlocks    = a_width >> 2;
  const uint32_t blockX     = tidX    >> 2;
  const uint32_t blockY     = tidY    >> 2;

  const uint32_t inHBlockIdX = blockX & 0x00000001; // 2x2 SuperBlocks
  const uint32_t inHBlockIdY = blockY & 0x00000001; // 2x2 SuperBlocks
  const uint32_t localIndexH = inHBlockIdY*2 + inHBlockIdX;
  const uint32_t wBlocksH    = wBlocks >> 1;
  const uint32_t blockHX     = blockX  >> 1;
  const uint32_t blockHY     = blockY  >> 1;

  return (blockHX + blockHY*wBlocksH)*64 + localIndexH*16 + localIndex;
}

void SparseDR::kernel_packXY(uint32_t tidX, uint32_t tidY)
{
  if (tidX >= m_packedXY_width || tidY >= m_packedXY_height)
    return;

  const uint32_t offset   = SuperBlockIndex2DOpt(tidX, tidY, m_packedXY_width);
  m_packedXY[offset] = ((tidY << 16) & 0xFFFF0000) | (tidX & 0x0000FFFF);
}

void SparseDR::packXY(uint32_t tidX, uint32_t tidY)
{
  kernel_packXY(tidX, tidY);
}

void SparseDR::packXYBlock(uint32_t tidX, uint32_t tidY, uint32_t a_passNum)
{
  #pragma omp parallel for default(shared)
  for(int y=0;y<tidY;y++)
    for(int x=0;x<tidX;x++)
      packXY(x, y);
}

void SparseDR::clear(uint32_t a_width, uint32_t a_height, const char* a_what)
{
  packXYBlock(m_packedXY_width, m_packedXY_height, 1);
}





// kernels


void SparseDR::kernel_initEyeRay(uint32_t tidX, float2 d, float4* rayPosAndNear, float4* rayDirAndFar)
{
  const uint32_t XY = m_packedXY[tidX];
  const uint32_t x  = (XY & 0x0000FFFF);
  const uint32_t y  = (XY & 0xFFFF0000) >> 16;

  float3 rayDir = EyeRayDirNormalized((float(x)+d.x)/float(m_packedXY_width), (float(y)+d.y)/float(m_packedXY_height), m_proj_inv);
  float3 rayPos = float3(0,0,0);

  transform_ray3f(m_world_view_inv,
                  &rayPos, &rayDir);

  *rayPosAndNear = to_float4(rayPos, 0.0f);
  *rayDirAndFar  = to_float4(rayDir, 1e9f);
}

float4 SparseDR::kernel_rayTrace(uint32_t tidX, const float4* rayPosAndNear, const float4* rayDirAndFar)
{
  const float4 rayPos = *rayPosAndNear;
  const float4 rayDir = *rayDirAndFar ;
  const uint32_t XY = m_packedXY[tidX];
  const uint32_t x  = (XY & 0x0000FFFF);
  const uint32_t y  = (XY & 0xFFFF0000) >> 16;


  CRT_Hit hit = getRayNearestHit(rayPos, rayDir);

  if (hit.primId == 0xFFFFFFFF) //no hit
  {
    return (m_preset_dr.debug_render_mode == DR_DEBUG_RENDER_MODE_BRICK_BORDER && hit.instId == 369) ? float4(0.25, 1., 1., 1.) :  m_bg_color;
  }

  float z = hit.t;
  float z_near = 0.1;
  float z_far = 10;

  float4 res_color = float4(1,0,1,1); //if pixel is purple at the end, then something gone wrong!
  uint32_t type = hit.geomId >> SH_TYPE;
  uint32_t geomId = hit.geomId & GEOM_ID_MASK;
  float2 tc = float2(0, 0);
  float3 norm = float3(1,0,0);

  tc = float2(hit.coords[0], hit.coords[1]);
  norm = decodeNormal(float2(hit.coords[2], hit.coords[3]));

  float norm_sign = sign(dot(-1.0f*to_float3(rayDir), norm));
  norm = norm * norm_sign;

  switch (m_preset.render_mode)
  {
  case MULTI_RENDER_MODE_MASK:
    res_color = float4(1, 1, 1, 1);
    break;

  case MULTI_RENDER_MODE_DEPTH:
  {
    float d = (1 / z - 1 / z_near) / (1 / z_far - 1 / z_near);
    res_color = float4(d, d, d, 1);
  }
  break;

  case MULTI_RENDER_MODE_LINEAR_DEPTH:
  {
    float d = ((z - z_near) / (z_far - z_near));
    res_color = float4(d, d, d, 1);
  }
  break;

  case MULTI_RENDER_MODE_HSV_DEPTH:
  {
    float3 isect_pt = to_float3(rayPos + z * rayDir);
    float z_transformed = (isect_pt.z + 1.f) * 2.f;
    z_transformed = z_transformed - int(z_transformed);
    if (z_transformed < 0.f)
      z_transformed = 1.f + z_transformed;
    float3 hsv_col = float3(z_transformed, 1.f, 1.f);

    // HSV -> RGB
    res_color = float4(hsv_col.z, hsv_col.z, hsv_col.z, 1.f);
    float Vmin = (1.f - hsv_col.y) * hsv_col.z;
    float H_i = 0.f;
    float a = (hsv_col.z - Vmin) * std::modf(hsv_col.x * 6.f, &H_i);
    uint32_t H_i_int = uint32_t(H_i);
    H_i_int = H_i_int <= 5u ? H_i_int : 5u;

    res_color[(2u + (H_i_int >> 1)) % 3u] = Vmin;
    if ((H_i_int & 1u) != 0u)
      res_color[H_i_int >> 1] = hsv_col.z - a;
    else
      res_color[(1u + (H_i_int >> 1)) % 3u] = Vmin + a;
    res_color.w = 1.f;
  }
  break;

  case MULTI_RENDER_MODE_INVERSE_LINEAR_DEPTH:
  {
    float d = 1 - ((z - z_near) / (z_far - z_near));
    res_color = float4(d, d, d, 1);
  }
  break;

  case MULTI_RENDER_MODE_PRIMITIVE:
  {
    res_color = decodeRGBA8(m_palette[(hit.primId) % palette_size]);
  }
  break;

  case MULTI_RENDER_MODE_TYPE:
  {
    res_color = decodeRGBA8(m_palette[type % palette_size]);
  }
  break;

  case MULTI_RENDER_MODE_GEOM:
  {
    res_color = decodeRGBA8(m_palette[geomId % palette_size]);
  }
  break;

  case MULTI_RENDER_MODE_MATERIAL:
  {
    uint32_t matId = m_matIdbyPrimId[m_matIdOffsets[geomId].x + hit.primId % m_matIdOffsets[geomId].y];
    res_color = decodeRGBA8(m_palette[matId % palette_size]);
  }

  case MULTI_RENDER_MODE_NORMAL:
  {
    res_color = to_float4(abs(norm), 1);
  }
  break;

  case MULTI_RENDER_MODE_BARYCENTRIC:
  {
    res_color = float4(hit.coords[0], hit.coords[1], 1 - hit.coords[0] - hit.coords[1], 1);
  }
  break;

  case MULTI_RENDER_MODE_ST_ITERATIONS:
  {
    if (hit.primId == 0)
    {
      res_color = float4(0.5, 0.5, 0.5, 1);
    }
    else if (hit.primId <= 64)
    {
      float q = clamp(float(hit.primId) / 64, 0.0f, 1.0f);
      res_color = q * float4(0, 0, 1, 1) + (1 - q) * float4(0, 1, 0, 1);
    }
    else
    {
      float q = clamp(float(hit.primId - 64) / (256 - 64), 0.0f, 1.0f);
      res_color = q * float4(1, 0, 0, 1) + (1 - q) * float4(0, 0, 1, 1);
    }
  }
  break;

  case MULTI_RENDER_MODE_TEX_COORDS:
  {
    res_color = float4(tc.x, tc.y, 0, 1);
  }
  break;

  case MULTI_RENDER_MODE_DIFFUSE:
  {
    float4 color = float4(0,0,1,1);
    if (type == TYPE_SDF_SBS_COL)
    {
      color.x = std::round(hit.coords[0])/255.0f;
      color.y = fract(hit.coords[0]);
      color.z = std::round(hit.coords[1])/255.0f;
    }
    else
    {
      uint32_t matId = m_matIdbyPrimId[m_matIdOffsets[geomId].x + hit.primId % m_matIdOffsets[geomId].y];
      color = m_materials[matId].type == MULTI_RENDER_MATERIAL_TYPE_COLORED ? m_materials[matId].base_color : m_textures[m_materials[matId].texId]->sample(tc);
    }
    res_color = to_float4(to_float3(color), 1);
  }
  break;

  case MULTI_RENDER_MODE_LAMBERT:
  case MULTI_RENDER_MODE_LAMBERT_NO_TEX:
  case MULTI_RENDER_MODE_LOD:
  {
    float3 color = float3(0,0,1);
    if (m_preset.render_mode == MULTI_RENDER_MODE_LAMBERT_NO_TEX)
      color = float3(1,1,1);
    else if (m_preset.render_mode == MULTI_RENDER_MODE_LOD)
      color = to_float3(decodeRGBA8(m_lod_palette[hit.primId % palette_size]));
    else if (type == TYPE_SDF_SBS_COL || type == TYPE_GRAPHICS_PRIM)
    {
      color.x = std::round(hit.coords[0])/255.0f;
      color.y = fract(hit.coords[0]);
      color.z = std::round(hit.coords[1])/255.0f;
    }
    else
    {
      uint32_t matId = m_matIdbyPrimId[m_matIdOffsets[geomId].x + hit.primId % m_matIdOffsets[geomId].y];
      color = to_float3(m_materials[matId].type == MULTI_RENDER_MATERIAL_TYPE_COLORED ?
                        m_materials[matId].base_color : m_textures[m_materials[matId].texId]->sample(tc));
    }

    float3 final_color = float3(0,0,0);
    for (int i=0;i<m_lights.size();i++)
    {
      if (m_lights[i].type == LIGHT_TYPE_DIRECT)
      {
        float q = max(0.0f, dot(norm, m_lights[i].space));
        final_color += m_lights[i].color * color * q;
      }
      else if (m_lights[i].type == LIGHT_TYPE_POINT)
      {
        float3 surf_pos = to_float3(rayPos) + hit.t * to_float3(rayDir);
        float3 dir = m_lights[i].space - surf_pos;
        float l = length(dir);
        dir /= l;
        float q = max(0.0f, dot(norm, dir));
        final_color += m_lights[i].color * color * q / (l*l);
      }
      else
        final_color += m_lights[i].color * color;
    }

    res_color = to_float4(final_color, 1);
  }
  break;

  case MULTI_RENDER_MODE_PHONG:
  case MULTI_RENDER_MODE_PHONG_NO_TEX:
  {
    const float Kd = 0.25f;
    const float Ks = 0.25f;
    const int spec_pow = 32;
    const float BIAS = 1e-6f;

    float3 color = float3(0,0,1);
    if (m_preset.render_mode == MULTI_RENDER_MODE_PHONG_NO_TEX)
      color = float3(1,1,1);
    else if (type == TYPE_SDF_SBS_COL || type == TYPE_GRAPHICS_PRIM)
    {
      color.x = std::round(hit.coords[0])/255.0f;
      color.y = fract(hit.coords[0]);
      color.z = std::round(hit.coords[1])/255.0f;
    }
    else
    {
      uint32_t matId = m_matIdbyPrimId[m_matIdOffsets[geomId].x + hit.primId % m_matIdOffsets[geomId].y];
      color = to_float3(m_materials[matId].type == MULTI_RENDER_MATERIAL_TYPE_COLORED ?
                        m_materials[matId].base_color : m_textures[m_materials[matId].texId]->sample(tc));
    }

    float3 final_color = float3(0,0,0);
    for (int i=0;i<m_lights.size();i++)
    {
      if (m_lights[i].type == LIGHT_TYPE_AMBIENT)
      {
        final_color += m_lights[i].color * color;
      }
      else
      {
        float3 surf_pos = to_float3(rayPos) + (hit.t - BIAS) * to_float3(rayDir);
        float3 light_dir = float3(1,1,1);
        float light_dist = 1.0f;
        if (m_lights[i].type == LIGHT_TYPE_DIRECT)
        {
          light_dir = m_lights[i].space;
          light_dist = 1.0f;
          float q = max(0.0f, dot(norm, m_lights[i].space));
          final_color += m_lights[i].color * color * q;
        }
        else if (m_lights[i].type == LIGHT_TYPE_POINT)
        {
          float3 dir = m_lights[i].space - surf_pos;
          float l = length(dir);

          light_dir  = dir / l;
          light_dist = l;
        }

        CRT_Hit shadowHit = getRayNearestHit(to_float4(surf_pos, rayPos.w), to_float4(light_dir, rayDir.w));
        float shade = (shadowHit.primId == 0xFFFFFFFF) ? 1 : 0;
        float3 view_dir = to_float3(rayDir);
        float3 reflect = -1.0f*light_dir + 2.0f * dot(norm, light_dir) * norm;
        float3 f_col = (shade * m_lights[i].color * (Kd * std::max(0.0f, dot(norm, light_dir)) + Ks * pow(std::max(0.0f, dot(norm, reflect)), spec_pow))) * color;
        final_color += f_col;
      }
    }

    res_color = to_float4(final_color, 1);
  }
  break;

  case MULTI_RENDER_MODE_PBR:
  {
    uint32_t matId = m_matIdbyPrimId[m_matIdOffsets[geomId].x + hit.primId % m_matIdOffsets[geomId].y];

    float3 baseColor = to_float3(m_materials[matId].type == MULTI_RENDER_MATERIAL_TYPE_COLORED ?
                        m_materials[matId].base_color : m_textures[m_materials[matId].texId]->sample(tc));
    float metallic = m_materials[matId].metallic;
    float roughness = m_materials[matId].roughness;

    float alpha = roughness * roughness;
    float f0 = 0.04f;

    float3 surf_pos = to_float3(rayPos) + hit.t * to_float3(rayDir);
    float3 eye_dir = -1 * to_float3(rayDir);
    float NV = dot(norm, eye_dir);

    float3 final_color = float3(0,0,0);
    for (int i = 0; i < m_lights.size(); i++)
    {
      float3 light_dir = float3(1,1,1);
      if (m_lights[i].type == LIGHT_TYPE_DIRECT)
      {
        light_dir = m_lights[i].space;
      }
      else if (m_lights[i].type == LIGHT_TYPE_POINT)
      {
        light_dir = m_lights[i].space - surf_pos;
        float l = length(light_dir);
        light_dir = light_dir / l;
      }
      float3 half_vector = eye_dir + light_dir;
      float h = length(half_vector);
      half_vector = half_vector / h;

      float NH = dot(norm, half_vector);
      float NL = dot(norm, light_dir);
      float HL = dot(half_vector, light_dir);
      float HV = dot(half_vector, eye_dir);

      float D = alpha * max(0.0f, NH) / max(M_PI * float(pow(NH * NH * (alpha - 1.0f) + 1.0f, 2.0f)), 0.00001f);
      float V =         max(0.0f, HL) / max(abs(NL) + sqrtf(alpha + (1 - alpha) * NL * NL), 0.00001f);
            V*=         max(0.0f, HV) / max(abs(NV) + sqrtf(alpha + (1 - alpha) * NV * NV), 0.00001f);

      float specular_brdf = V * D;
      float3 diffuse_brdf = 1.0f / M_PI * baseColor;

      float3 metal_brdf = specular_brdf * (baseColor + (1.0f - baseColor) * pow(1.0f - abs(HV), 5.0f));
      float F = f0 + (1.0f - f0) * pow(1.0f - abs(HV), 5.0f);
      float3 dielectric_brdf = (1.0f - F) * diffuse_brdf + F * specular_brdf;

      float3 brdf = (1.0f - metallic) * dielectric_brdf + metallic * metal_brdf;

      final_color += brdf * max(NL, 0.0f);
    }

    res_color = to_float4(final_color, 1);
  }
  break;

  default:
    break;
  }

  // if (m_preset.debug_prim_id == hit.primId &&
  //     m_preset.debug_prim_id != 0xFFFFFFFF)
  // {
  //   res_color.x += 0.5;
  // }

  return res_color;
}



static float tricubic_spline(float p0, float p1, float p2, float p3, float x)
{
  return p1 + 0.5f * x * (p2 - p0 + x * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 + x * (3.0f * (p1 - p2) + p3 - p0)));
}

float SparseDR::tricubicInterpolation(const float grid[64], const float dp[3])
{
  float res = 0;
  float values_yz[16];
  float values_z[4];

  for (uint32_t j = 0; j < 4; ++j)
  {
    for (uint32_t k = 0; k < 4; ++k)
    {
      //m_SdfGridData[off + (vox_u.z)*size.x*size.y + (vox_u.y)*size.x + (vox_u.x)]
      values_yz[4*j + k] =
        tricubic_spline(
            grid[k*4*4 + (j)*4 + (0)],
            grid[k*4*4 + (j)*4 + (1)],
            grid[k*4*4 + (j)*4 + (2)],
            grid[k*4*4 + (j)*4 + (3)],
            dp[0]
      );
    }
  }

  for (uint32_t k = 0; k < 4; ++k)
  {
    values_z[k] =
      tricubic_spline(
          values_yz[4*0 + k],
          values_yz[4*1 + k],
          values_yz[4*2 + k],
          values_yz[4*3 + k],
          dp[1]
    );
  }

  res = tricubic_spline(values_z[0], values_z[1], values_z[2], values_z[3], dp[2]);

  return res;
}

void SparseDR::intersectVoxelTricubic(uint32_t type, const float3 ray_dir, uint32_t instId, uint32_t geomId,
                                                      float values[64], uint32_t nodeId, uint32_t primId, float d, float qNear,
                                                      float qFar, float2 fNearFar, float3 start_q,
                                                      CRT_Hit *pHit)
{
  const float EPS = 1e-6f;
  float d_inv = 1.0f / d;
  float t = qNear;
  bool hit = false;
  uint32_t iter = 0;

  float start_dist = 10000;
  float start_sign = 1;

  float point[3] = {(start_q + t * ray_dir).x, (start_q + t * ray_dir).y, (start_q + t * ray_dir).z};
  start_dist = tricubicInterpolation(values, point);

  if (m_preset.representation_mode == REPRESENTATION_MODE_SURFACE)
    start_sign = sign(start_dist);
  start_dist *= start_sign;

  if (start_dist <= EPS || m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_BBOX)
  {
    hit = true;
  }
  else if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ST)
  {
    const uint32_t ST_max_iters = 256;
    float dist = start_dist;
    float3 pp0 = start_q + t * ray_dir;

    while (t < qFar && dist > EPS && iter < ST_max_iters)
    {
      t += dist * d_inv;

      float point[3] = {(start_q + t * ray_dir).x, (start_q + t * ray_dir).y, (start_q + t * ray_dir).z};
      dist = tricubicInterpolation(values, point);

      float3 pp = start_q + t * ray_dir;
      iter++;
    }
    hit = (dist <= EPS);
  }

  float tReal = fNearFar.x + d * t;

  if (t <= qFar && hit && tReal < pHit->t)
  {
    float3 norm = float3(0, 0, 1);
    if (needNormal())
    {
      float3 p0 = start_q + t * ray_dir;
      const float h = 0.001f;

      float p1[3] = {(p0 + float3(h, 0, 0)).x, (p0).y, (p0).z};
      float p2[3] = {(p0 + float3(-h, 0, 0)).x, p0.y, p0.z};

      float ddx = (tricubicInterpolation(values, p1) -
                   tricubicInterpolation(values, p2)) /
                  (2 * h);

      float p3[3] = {p0.x, (p0 + float3(0, h, 0)).y, p0.z};
      float p4[3] = {p0.x, (p0 + float3(0, -h, 0)).y, p0.z};
      float ddy = (tricubicInterpolation(values, p3) -
                   tricubicInterpolation(values, p4)) /
                  (2 * h);

      float p5[3] = {p0.x, p0.y, (p0 + float3(0, 0, h)).z};
      float p6[3] = {p0.x, p0.y, (p0 + float3(0, 0, -h)).z};

      float ddz = (tricubicInterpolation(values, p5) -
                   tricubicInterpolation(values, p6)) /
                  (2 * h);

      norm = start_sign * normalize(matmul4x3(m_instanceData[instId].transformInvTransposed, float3(ddx, ddy, ddz)));
    }

    float2 encoded_norm = encodeNormal(norm);

    pHit->t = tReal;
    pHit->primId = primId;
    pHit->instId = instId;
    pHit->geomId = geomId | (type << SH_TYPE);
    pHit->coords[0] = 0;
    pHit->coords[1] = 0;
    pHit->coords[2] = encoded_norm.x;
    pHit->coords[3] = encoded_norm.y;

    if (m_preset.render_mode == MULTI_RENDER_MODE_ST_ITERATIONS)
      pHit->primId = iter;
  }
}

void SparseDR::intersectVoxelTrilinear(uint32_t type, const float3 ray_dir, uint32_t instId, uint32_t geomId,
                                     float values[8], uint32_t nodeId, uint32_t primId, float d, float qNear,
                                     float qFar, float2 fNearFar, float3 start_q,
                                     CRT_Hit *pHit)
{
  const float EPS = 1e-6f;
  float d_inv = 1.0f / d;
  float t = qNear;
  bool hit = false;
  uint32_t iter = 0;

  float start_dist = 10000;
  float start_sign = 1;

  start_dist = evalDistTrilinear(values, start_q + t * ray_dir);
  /*If we want to represent thin surfaces, we should find rays that reach
  //zero distance regardless of what thww sign of initial distance is.
  //However, it can lead to visual artifacts and disabled by default
  */
  if (m_preset.representation_mode == REPRESENTATION_MODE_SURFACE)
    start_sign = sign(start_dist);
  start_dist *= start_sign;

  if (start_dist <= EPS || m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_BBOX)
  {
    hit = true;
  }
  else if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ST)
  {
    const uint32_t ST_max_iters = 256;
    float dist = start_dist;
    float3 pp0 = start_q + t * ray_dir;

    while (t < qFar && dist > EPS && iter < ST_max_iters)
    {
      t += dist * d_inv;

      dist = start_sign*evalDistTrilinear(values, start_q + t * ray_dir);

      float3 pp = start_q + t * ray_dir;
      iter++;
    }
    hit = (dist <= EPS);
  }
  else //if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ANALYTIC ||
       //    m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_NEWTON ||
       //    m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_IT)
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

    if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_ANALYTIC)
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
    }
    else if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_NEWTON)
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
      bool s0 = c0 > 0;
      bool s1 = (c0 + t1*(c1 + t1*(c2 + t1*c3))) > 0;
      bool s2 = (c0 + t2*(c1 + t2*(c2 + t2*c3))) > 0;
      bool s3 = (c0 + t3*(c1 + t3*(c2 + t3*c3))) > 0;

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
        while (iter < max_iters && std::abs(f) >= EPS)
        {
          f = c0 + rtn*(c1 + rtn*(c2 + rtn*c3));
          float df = c1 + rtn*(2*c2 + rtn*3*c3);
          float dx = f/(df + sign(df)*1e-9f);
          rtn -= dx;
          iter++;
        }
        t = rtn;
        hit = (t >= 0 && t <= qFar && std::abs(f) < EPS);
      }
      else
      {
        //no hit
        hit = false;
      }
    }
    else //if (m_preset.sdf_node_intersect == SDF_OCTREE_NODE_INTERSECT_IT)
    {
      const uint32_t IT_max_iters = 256;
      const float k = 2;

      float e = 0.1f*qFar;
      float t_max = std::abs(c3) < EPS ? 1e6f : -c2/(3*c3);
      float df_max = 3*c3*t_max*t_max + 2*c2*t_max + c1;

      float dist = start_dist;
      float3 pp = start_q + t * ray_dir;

      while (t < qFar && dist > EPS && iter < IT_max_iters)
      {
        float df_1 = 3*c3*t*t + 2*c2*t + c1;
        float df_2 = 3*c3*(t+e)*(t+e) + 2*c2*(t+e) + c1;
        float L = (t_max > t && t_max < t + e) ? std::max(df_max, std::max(df_1, df_2)) : std::max(df_1, df_2);
        L = std::max(L, EPS);
        float s = std::min((dist*d_inv)/L, e);
        t += s;
        e = k*s;
        dist = start_sign*evalDistTrilinear(values, start_q + t * ray_dir);
        pp = start_q + t * ray_dir;
        iter++;
      }
      hit = (dist <= EPS);

    }
  }

  float tReal = fNearFar.x + d * t;

  if (t <= qFar && hit && tReal < pHit->t)
  {
    float3 norm = float3(0, 0, 1);
    if (needNormal())
    {
      float3 p0 = start_q + t * ray_dir;
      const float h = 0.001f;
      float ddx = (evalDistTrilinear(values, p0 + float3(h, 0, 0)) -
                   evalDistTrilinear(values, p0 + float3(-h, 0, 0))) /
                  (2 * h);
      float ddy = (evalDistTrilinear(values, p0 + float3(0, h, 0)) -
                   evalDistTrilinear(values, p0 + float3(0, -h, 0))) /
                  (2 * h);
      float ddz = (evalDistTrilinear(values, p0 + float3(0, 0, h)) -
                   evalDistTrilinear(values, p0 + float3(0, 0, -h))) /
                  (2 * h);

      norm = start_sign*normalize(matmul4x3(m_instanceData[instId].transformInvTransposed, float3(ddx, ddy, ddz)));
    }

    float2 encoded_norm = encodeNormal(norm);

    pHit->t = tReal;
    pHit->primId = primId;
    pHit->instId = instId;
    pHit->geomId = geomId | (type << SH_TYPE);
    pHit->coords[0] = 0;
    pHit->coords[1] = 0;
    pHit->coords[2] = encoded_norm.x;
    pHit->coords[3] = encoded_norm.y;

    if (m_preset.render_mode == MULTI_RENDER_MODE_ST_ITERATIONS)
      pHit->primId = iter;
  }
}


CRT_Hit SparseDR::getRayNearestHit(float4 posAndNear, float4 dirAndFar)
{
  bool stopOnFirstHit = (dirAndFar.w <= 0.0f);
  if(stopOnFirstHit)
    dirAndFar.w *= -1.0f;
  const float3 rayDirInv = SafeInverse(to_float3(dirAndFar));

  CRT_Hit hit;
  hit.t      = dirAndFar.w;
  hit.primId = uint32_t(-1);
  hit.instId = uint32_t(-1);
  hit.geomId = uint32_t(-1);
  hit.coords[0] = 1.0f;
  hit.coords[1] = 0.0f;
  hit.coords[2] = 0.0f;
  hit.coords[3] = 0.0f;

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
        const float3 ray_dir = matmul3x3(m_instanceData[instId].transformInv, to_float3(dirAndFar)); // DON'float NORMALIZE IT !!!! When we transform to local space of node, ray_dir must be unnormalized!!!

        BVH2TraverseF32(ray_pos, ray_dir, posAndNear.w, instId, geomId, stopOnFirstHit, &hit);
      }
    } while (nodeIdx < 0xFFFFFFFE && !(stopOnFirstHit && hit.primId != uint32_t(-1))); //
  }

  return hit;
}

void SparseDR::BVH2TraverseF32(const float3 ray_pos, const float3 ray_dir, float tNear,
                                     uint32_t instId, uint32_t geomId, bool stopOnFirstHit,
                                     CRT_Hit* pHit)
{
  const uint32_t bvhOffset = m_geomData[geomId].bvhOffset;

  uint32_t stack[STACK_SIZE];
  int top = 0;
  uint32_t leftNodeOffset = 0;
  bool hitFound = false; //set to true if we found a hit with an opaque object
                         //1) if stopOnFirstHit = true, it is some hit, not closest
                         //2) if we hit and object of some specific type (i.e. octree)
                         //   we can guarantee that the first hit will be the closest

  const float3 rayDirInv = SafeInverse(ray_dir);
  while (top >= 0 && !hitFound)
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
      CRT_LeafInfo leafInfo;
      leafInfo.primId = 0xFFFFFFFF;
      leafInfo.aabbId = EXTRACT_START(leftNodeOffset);
      leafInfo.instId = instId;
      leafInfo.geomId = geomId;
      leafInfo.rayxId = 0xFFFFFFFF;
      leafInfo.rayyId = 0xFFFFFFFF;

      const float SDF_BIAS = 0.01f;
      const float tNearSdf = std::max(tNear, SDF_BIAS);

      uint32_t hitTag = m_abstractObjectPtrs[geomId]->Intersect(to_float4(ray_pos, tNearSdf), to_float4(ray_dir, 1e9f), leafInfo, pHit, this);
      hitFound = (hitTag != 0 /*TAG_NONE*/) && stopOnFirstHit; // Note: differs from in BVH2Common, doesn't use 'first_hit_is_closest' because types aren't supported
    }

    // continue BVH traversal
    //
    top--;
    leftNodeOffset = stack[std::max(top,0)];

  } // end while (top >= 0)

}
