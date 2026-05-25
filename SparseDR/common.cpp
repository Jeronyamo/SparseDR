#include "common.h"

#include <cassert>
#include <chrono>



SparseDRPreset getDefaultPresetDR()
{
  SparseDRPreset preset;

  preset.spp = 1;
  preset.render_width = 0; //use sizes of reference images
  preset.render_height = 0;

  preset.dr_loss_function = DR_LOSS_FUNCTION_MSE;
  preset.dr_render_mode = MULTI_RENDER_MODE_LAMBERT;
  preset.dr_diff_mode = DR_DIFF_MODE_DEFAULT;
  preset.dr_reconstruction_flags = DR_RECONSTRUCTION_FLAG_GEOMETRY;
  preset.dr_input_type = DR_INPUT_TYPE_COLOR;
  preset.dr_border_sampling = DR_BORDER_SAMPLING_RANDOM;
  preset.dr_ray_gen_mode = RAY_GEN_MODE_REGULAR;
  preset.dr_sdf_node_intersect = SDF_OCTREE_NODE_INTERSECT_NEWTON;

  preset.dr_raycasting_mask = DR_RAYCASTING_MASK_OFF;
  preset.dr_raycasting_thickness = 5;

  preset.border_spp = 256;
  preset.border_relax_eps = 1e-4f;
  preset.border_integral_mult = 1.0f;

  preset.opt_lr = 0.01f;
  preset.opt_beta_1 = 0.9f;
  preset.opt_beta_2 = 0.999f;
  preset.opt_eps = 1e-8f;
  preset.opt_iterations = 500;
  preset.image_batch_size = 4;

  preset.reg_function = DR_REG_FUNC_LAPLACE_SPARSE;
  preset.reg_lambda = 1e-5f;
  preset.reg_power  = 2.0f;

  preset.redistancing_type = DR_REDISTANCING_TYPE_NONE;

  preset.debug_print = true;
  preset.debug_print_interval = 1;
  preset.debug_progress_images = DEBUG_PROGRESS_RAW;
  preset.debug_progress_interval = 1;
  preset.debug_mega_image_pixel_size = 0; // 0 means no mega image
  preset.debug_mega_image_view_id = 0;

  preset.debug_forced_border = false;

  preset.debug_render_mode = DR_DEBUG_RENDER_MODE_NONE;
  preset.finite_diff_delta = 0.001f;
  preset.finite_diff_brightness = 100.0f;

  preset.debug_pd_images = false;
  preset.debug_pd_brightness = 0.1f;

  preset.debug_border_samples = false;
  preset.debug_border_samples_mega_image = false;
  preset.debug_border_save_normals = false;

  return preset;
}

static double urand(double from=0, double to=1)
{
  return ((double)rand() / RAND_MAX) * (to - from) + from;
}

float sdfCircle(float3 center, float radius, float3 p)
{
  return length(p - center) - radius;
}
float sdfBox(float3 center, float3 size, float3 p)
{
  float3 d = abs(p-center) - size;
  return std::min(std::max(d.x, std::max(d.y, d.z)), 0.f) + length(max(d, float3(0.f)));
}
float3 gradientColor(float3 p)
{
  return  (1-p.x)*(1-p.y)*(1-p.z)*float3(1,0,0) +
          (1-p.x)*(1-p.y)*(  p.z)*float3(1,0,0) +
          (1-p.x)*(  p.y)*(1-p.z)*float3(0,1,0) +
          (1-p.x)*(  p.y)*(  p.z)*float3(0,1,0) +
          (  p.x)*(1-p.y)*(1-p.z)*float3(1,0,0) +
          (  p.x)*(1-p.y)*(  p.z)*float3(1,0,0) +
          (  p.x)*(  p.y)*(1-p.z)*float3(0,1,0) +
          (  p.x)*(  p.y)*(  p.z)*float3(0,1,0);
}

//creates SBS where all nodes are present, i.e.
//it is really a regular grid, but with more indexes
//distance and color fields must be given
//it is for test purposes only
//SBS is created in [-1,1]^3 cube, as usual
SdfSBS createSBSFromAnalyticSDF(unsigned brick_count, unsigned brick_size,
                      std::function<float(float3)>  sdf_func,
                      std::function<float3(float3)> color_func)
{
  unsigned v_size = brick_size+1;
  unsigned dist_per_node = v_size*v_size*v_size;
  unsigned colors_per_node = 8;
  unsigned p_count = brick_count*brick_size + 1u;
  unsigned c_count = brick_count + 1u;
  unsigned c_offset = p_count*p_count*p_count;

  SdfSBS scene;
  scene.header.brick_size = brick_size;
  scene.header.brick_pad  = 0;
  scene.header.bytes_per_value = 4;
  scene.header.aux_data = SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F;

  scene.values_f.resize(p_count*p_count*p_count + 3*c_count*c_count*c_count);
  scene.values.resize(brick_count*brick_count*brick_count*(dist_per_node+colors_per_node));
  scene.nodes.resize(brick_count*brick_count*brick_count);

  //fill the distances
  for (unsigned x = 0; x < p_count; x++)
  {
    for (unsigned y = 0; y < p_count; y++)
    {
      for (unsigned z = 0; z < p_count; z++)
      {
        unsigned idx = x*p_count*p_count + y*p_count + z;
        float3 p = 2.0f*(float3(x, y, z) / float3(brick_count*brick_size)) - 1.0f;
        scene.values_f[idx] = sdf_func(p);
      }
    }
  }

  //fill the colors
  for (unsigned x = 0; x < c_count; x++)
  {
    for (unsigned y = 0; y < c_count; y++)
    {
      for (unsigned z = 0; z < c_count; z++)
      {
        unsigned idx = x*c_count*c_count + y*c_count + z;
        float3 dp = float3(x, y, z) / float3(brick_count);
        float3 color = color_func(2.0f*dp - 1.0f);
        scene.values_f[c_offset + 3*idx + 0] = color.x;
        scene.values_f[c_offset + 3*idx + 1] = color.y;
        scene.values_f[c_offset + 3*idx + 2] = color.z;
      }
    }
  }

  //fill the nodes and indices
  for (unsigned bx = 0; bx < brick_count; bx++)
  {
    for (unsigned by = 0; by < brick_count; by++)
    {
      for (unsigned bz = 0; bz < brick_count; bz++)
      {

        //nodes
        unsigned n_idx = bx*brick_count*brick_count + by*brick_count + bz;
        unsigned offset = n_idx*(dist_per_node+colors_per_node);
        scene.nodes[n_idx].pos_xy = (bx << 16) | by;
        scene.nodes[n_idx].pos_z_lod_size = (bz << 16) | brick_count;
        scene.nodes[n_idx].data_offset = offset;

        //indices for distances
        for (unsigned x = 0; x < v_size; x++)
        {
          for (unsigned y = 0; y < v_size; y++)
          {
            for (unsigned z = 0; z < v_size; z++)
            {
              unsigned idx = x*v_size*v_size + y*v_size + z;
              unsigned val_idx = (bx*brick_size + x)*p_count*p_count + (by*brick_size + y)*p_count + (bz*brick_size + z);
              scene.values[offset + idx] = val_idx;
            }
          }
        }

        //indices for colors
        for (unsigned x = 0; x < 2; x++)
        {
          for (unsigned y = 0; y < 2; y++)
          {
            for (unsigned z = 0; z < 2; z++)
            {
              unsigned idx = x*2*2 + y*2 + z;
              unsigned val_idx = c_offset + 3*((bx + x)*c_count*c_count + (by + y)*c_count + (bz + z));
              scene.values[offset + dist_per_node + idx] = val_idx;
            }
          }
        }
      }
    }
  }

  return scene;
}


SdfSBS getSceneDenseSBS(uint32_t scene_type, uint32_t brick_count, uint32_t brick_size,
                        const float3 &s_color, bool use_gradient_color)
{
  // Color options
  const std::function<float3(float3)> func_single_color = [&](float3 p) { return s_color; };

  const std::function<float3(float3)> func_single_color_two_sph =
  [&](float3 p) { return sdfCircle(float3(0.f, 0.3f, 0.5f), 0.5f, p) >
                         sdfCircle(float3(0.f,-0.3f,-0.5f), 0.5f, p) ? s_color : 1.f - s_color; };

  const std::function<float3(float3)> func_gradient_color =
  [&](float3 p) { return gradientColor(p); };


  // Scene SDFs
  const std::function<float(float3)> func_sphere_sdf =
  [&](float3 p) { return sdfCircle(float3(0.f), 0.6f, p); };

  const std::function<float(float3)> func_two_sph_sdf =
  [&](float3 p) { return std::min(sdfCircle(float3(0.f, 0.3f, 0.5f), 0.5f, p),
                                  sdfCircle(float3(0.f,-0.3f,-0.5f), 0.5f, p)); };

  const std::function<float(float3)> func_sdfBox =
  [&](float3 p) { return sdfBox(float3(0.f), float3(0.5f), p); };

  const std::function<float(float3)> func_torus_sdf =
  [&](float3 p)
  {
    float2 t = float2(0.6f, 0.3f);
    float2 q = float2(length(float2(p.x, p.y)) - t.x, p.z);
    return length(q) - t.y;
  };


  // Return
  switch (scene_type)
  {
    case DR_SCENE_SPHERE:
      return createSBSFromAnalyticSDF(brick_count, brick_size, func_sphere_sdf , use_gradient_color ? gradientColor : func_single_color);
    case DR_SCENE_TWO_SPHERES:
      return createSBSFromAnalyticSDF(brick_count, brick_size, func_two_sph_sdf, use_gradient_color ? gradientColor : func_single_color_two_sph);
    case DR_SCENE_TORUS:
      return createSBSFromAnalyticSDF(brick_count, brick_size, func_torus_sdf  , use_gradient_color ? gradientColor : func_single_color);
    case DR_SCENE_BOX:
      return createSBSFromAnalyticSDF(brick_count, brick_size, func_sdfBox     , use_gradient_color ? gradientColor : func_single_color);
    default:
      throw std::invalid_argument("[Error] getSceneDenseSBS -- unknown scene type");
  }
  return {};
}

std::vector<float4x4> getCamUniformSphere(int count, float3 center, float radius)
{
  std::vector<float4x4> cameras;
  for (int i = 0; i < count; i++)
  {
    float phi = 2 * LiteMath::M_PI * urand();
    float psi = (LiteMath::M_PI / 2) * (1 - sqrtf(urand()));
    if (urand() > 0.5)
      psi = -psi;

    float3 view_dir = float3(cos(psi) * sin(phi), sin(psi), cos(psi) * cos(phi));
    float3 tangent = normalize(cross(view_dir, -float3(0, 1, 0)));
    float3 new_up = normalize(cross(view_dir, tangent));
    cameras.push_back(LiteMath::lookAt(center - radius * view_dir, center, new_up));
  }

  return cameras;
}

std::vector<float4x4> getCamTurntable(int count, float3 center, float radius, float height)
{
  std::vector<float4x4> cameras;
  for (int i = 0; i < count; i++)
  {
    float phi = (2.0f * LiteMath::M_PI * i) / count;

    float3 view_dir = float3(sin(phi), -height/radius, cos(phi));
    float3 tangent = normalize(cross(view_dir, -float3(0, 1, 0)));
    float3 new_up = normalize(cross(view_dir, tangent));
    cameras.push_back(LiteMath::lookAt(center - radius * view_dir, center, new_up));
  }

  return cameras;
}

std::vector<float4x4> getCamH2Sensors(int num_sensor_theta, int num_sensor_phi,
                                      int resx, int resy, float radius, float height)
{
  std::vector<float4x4> cameras;

  radius *= 2;

  for (int j = 0; j < num_sensor_phi; ++j)
  {
    for (int i = 0; i < num_sensor_theta / (j+1); ++i)
    {
      float theta = LiteMath::M_PI * 2 * i / (num_sensor_theta / (j+1));
      float phi = LiteMath::M_PI / 3 * j / num_sensor_phi;

      float z = std::cos(phi) * std::cos(theta) * radius;
      float x = std::cos(phi) * std::sin(theta) * radius;
      float y = std::sin(phi) * radius;

      cameras.push_back(LiteMath::lookAt(float3(x,y,z), float3(0.f), float3(0, 1, 0)));
    }
  }
  return cameras;
}

void randomizeColor(SdfSBS &sbs)
{
  int v_size = sbs.header.brick_size + 2 * sbs.header.brick_pad + 1;
  int dist_per_node = v_size * v_size * v_size;
  for (auto &n : sbs.nodes)
  {
    for (int i = 0; i < 8; i++)
    {
      unsigned off = sbs.values[n.data_offset + dist_per_node + i];
      for (int j = 0; j < 3; j++)
        sbs.values_f[off + j] = urand();
    }
  }
}

void randomizeDistance(SdfSBS &sbs, float delta)
{
  int v_size = sbs.header.brick_size + 2 * sbs.header.brick_pad + 1;
  int dist_per_node = v_size * v_size * v_size;
  for (auto &n : sbs.nodes)
  {
    for (int i = 0; i < dist_per_node; i++)
    {
      sbs.values_f[sbs.values[n.data_offset + i]] += delta*urand(-1,1);
    }
  }
}