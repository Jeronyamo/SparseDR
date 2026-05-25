#pragma once

#include "common.h"
#include "core/IRenderer.h"
#include "core/render_settings.h"
#include "sdf/simple/sdf_simple_shared.h"
#include "utils/raytracing/raytrace_common.h"
#include "utils/raytracing/intersection_common.h"
#include "Image2d.h"
#include "MultiRenderer/MultiRenderer.h"

#ifndef KERNEL_SLICER
#include <map>
#include <unordered_map>
#endif


// This flag forces CPU-only version of CreateSparseDR
// #define SPARSE_DR_CREATE_DEBUG_VERSION

#ifdef SPARSE_DR_LOC
#undef SPARSE_DR_LOC
#endif
#define SPARSE_DR_LOC "SparseDR"

#define SPARSEDR_COL_C "\33[38;5;14m"
#define SPARSEDR_COL_Y "\33[38;5;11m"
#define SPARSEDR_COL_R "\33[38;5;9m"
#define SPARSEDR_COL_G "\33[38;5;10m"
#define SPARSEDR_COL_B "\33[38;5;12m"
#define SPARSEDR_COL_0 "\33[0m"

#define SPARSEDR_INFO(SPARSEDR_WHERE, SPARSEDR_WHAT) "[" SPARSEDR_COL_C SPARSE_DR_LOC " Info" SPARSEDR_COL_0 "] " SPARSEDR_WHERE " :: " SPARSEDR_WHAT "\n"
#define SPARSEDR_WARN(SPARSEDR_WHERE, SPARSEDR_WHAT) "[" SPARSEDR_COL_Y SPARSE_DR_LOC " Warn" SPARSEDR_COL_0 "] " SPARSEDR_WHERE " :: " SPARSEDR_WHAT "\n"
#define SPARSEDR_ERR( SPARSEDR_WHERE, SPARSEDR_WHAT) "[" SPARSEDR_COL_R SPARSE_DR_LOC " Err"  SPARSEDR_COL_0 "] " SPARSEDR_WHERE " :: " SPARSEDR_WHAT "\n"



using std::abs;
using LiteImage::clamp;
using LiteMath::fract;
using LiteMath:: M_PI;
using LiteMath::float3x3;
using LiteMath::InterlockedAdd;
using LiteMath::float4;
using LiteMath::uint;
using LiteImage::Image2D;
using LiteImage::Sampler;
using LiteImage::ICombinedImageSampler;

#ifdef SPARSE_DR_QUANTIZE_GRAD
typedef   int GradBufferT;
#else
typedef float GradBufferT;
#endif

#ifndef KERNEL_SLICER
struct CustomLessInt3 {
  bool operator()(const int3 &lhs, const int3 &rhs) const
  {
    if (lhs.x <  rhs.x) return true;
    if (lhs.x == rhs.x && lhs.y <  rhs.y) return true;
    if (lhs.x == rhs.x && lhs.y == rhs.y && lhs.z < rhs.z) return true;
    return false;
  }
};
// Assuming Grid size is less than (1024*1024) ^ 3
struct CustomHashInt3
{
  std::size_t operator()(const int3 &k) const
  {
    if (k.x < 0 || k.y < 0 || k.z < 0) return UINT64_MAX;
    return (size_t(k.x) << 40) + (size_t(k.y) << 20) + size_t(k.z);
  }
};
struct CustomEqualInt3
{
  bool operator()(const int3 &k1, const int3 &k2) const
  {
    return k1.x == k2.x && k1.y == k2.y && k1.z == k2.z;
  }
};

enum BrickNeighborType
{
  SIDE_XNEG = 1 << 0,
  SIDE_XPOS = 1 << 1,
  SIDE_YNEG = 1 << 2,
  SIDE_YPOS = 1 << 3,
  SIDE_ZNEG = 1 << 4,
  SIDE_ZPOS = 1 << 5,
};
#endif


class SparseDR;
struct SdfSBSView;
struct SBSInfoArrays;

struct RedistElemInfo
{
  int4  pos3_val_index;
  uint4 n_min;
  uint4 n_max;
};

struct AbstractObjectDR
{
  static constexpr uint32_t TAG_NONE      = 0;
  static constexpr uint32_t TAG_SDF_BRICK = 4;

  AbstractObjectDR(){}
  virtual ~AbstractObjectDR() {}
  virtual uint32_t GetTag() const { return TAG_NONE; }
  virtual uint32_t Intersect(float4 rayPosAndNear, float4 rayDirAndFar, CRT_LeafInfo info,
                             CRT_Hit *pHit, SparseDR *pData) const { return 0; }

  uint32_t m_tag;
  uint32_t geomId;
}; // AbstractObjectDR END



class SparseDR
{
public:
  SparseDR(const char *a_buildName = nullptr, const char *a_layoutName = nullptr);
  virtual ~SparseDR() {}


// Data: common config

  uint32_t m_seed;
  float4   m_bg_color;
  uint32_t m_ray_flags;
  uint32_t m_width, m_height;
  MultiRenderPreset m_preset;
  SparseDRPreset m_preset_dr;

  uint32_t m_packedXY_width, m_packedXY_height;
  std::vector<uint32_t> m_packedXY;

  float4x4 m_proj;
  float4x4 m_proj_inv;
  float4x4 m_world_view;
  float4x4 m_world_view_inv;

  // Format name the tree is built from
  const std::string m_buildName;
  const std::string m_layoutName;


// Data: DR images and image arrays + reference cameras

  std::vector<LiteImage::Image2D<float4>> m_imagesRef;          // accessed by 'image_id'
  std::vector<float4x4> m_worldViewRef;       // accessed by 'image_id'
  std::vector<float4x4> m_projRef;            // accessed by 'image_id'

  LiteImage::Image2D<float4> m_imageRes;      // accessed by 'image_id'
  LiteImage::Image2D<float4> m_debug_mega_image;


// Data: DR buffers

  std::vector<float4>      m_image_ref, m_image_res;
  std::vector<float>       m_image_depth, m_image_debug;
  std::vector<float>       m_loss, m_dLoss, m_dLossSum, m_AdamParam;
  std::vector<GradBufferT> m_dLossTmp;
  std::vector<uint32_t>    m_border_pixels;

  // Redistancing buffers

#ifndef KERNEL_SLICER
  // CPU-only data
  std::unordered_map<int3, uint32_t, CustomHashInt3, CustomEqualInt3> m_bricks_3D_map;
  std::vector<RedistElemInfo> m_elem_neighbors;
  std::vector<uint8_t>     m_frozen;
  std::vector<std::vector<uint3>> m_brick_neighbours;
  std::vector<float>    m_sparse_grid;
#endif


// Data: other scene elements

  std::vector<Light> m_lights;
  std::vector<MultiRendererMaterial> m_materials;
  std::vector<std::shared_ptr<ICombinedImageSampler>> m_textures;

  std::vector<uint32_t> m_matIdbyPrimId;
  std::vector<uint2>    m_matIdOffsets; // For each object, start and size of its part in m_matIdbyPrimId
  uint32_t m_activeTexturesCount = 0;

  // color palette to select color for objects based on mesh/instance id
  static constexpr uint32_t palette_size = 20;
  static constexpr uint32_t m_palette[palette_size] = {
    0xffe6194b, 0xff3cb44b, 0xffffe119, 0xff0082c8,
    0xfff58231, 0xff911eb4, 0xff46f0f0, 0xfff032e6,
    0xffd2f53c, 0xfffabebe, 0xff008080, 0xffe6beff,
    0xffaa6e28, 0xfffffac8, 0xff800000, 0xffaaffc3,
    0xff808000, 0xffffd8b1, 0xff000080, 0xff808080
  };

  static constexpr uint32_t m_lod_palette[palette_size] = {
    0xff000000, 0xff000040, 0xff000080, 0xff0000c0,
    0xff0040ff, 0xff0080ff, 0xff00c0ff, 0xff00ffff,
    0xff00ffc0, 0xff00ff80, 0xff00ff40, 0xff00ff00,
    0xff00c000, 0xff008000, 0xff004000, 0xff000000,
    0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000,
  };


// Data: BVH/Geometry

  std::vector<GeomData>          m_geomData; // Geometry data, indexed by geomId
  std::vector<AbstractObjectDR>  m_abstractObjects;
  std::vector<AbstractObjectDR*> m_abstractObjectPtrs;
  std::vector<uint2>             m_geomStartEnd;

  std::vector<InstanceData> m_instanceData;
  std::vector<uint32_t>     m_primIdCount; // AABB data, indexed by globalAABBId: for each AABB stores start index and number of primitives stored in this AABB
  std::vector<BVHNode>      m_nodesTLAS;
  std::vector<BVHNodePair>  m_nodePairsBLAS;

  //SDF Sparse Brick Sets
  std::vector<SdfSBSNode>   m_SdfSBSNodes;   //nodes for all SDF Sparse Brick Sets
  std::vector<uint32_t>     m_SdfSBSData;    //raw data for all Sparse Brick Sets
  std::vector<float>        m_SdfSBSDataF;   //raw float data for all indexed Sparse Brick Sets
  std::vector<uint32_t>     m_SdfSBSRoots;   //root node ids for each SDF Sparse Voxel Set
  std::vector<SdfSBSHeader> m_SdfSBSHeaders; //header for each SDF Sparse Voxel Set


// Scene configuration

  void setViewport(int a_xStart, int a_yStart, int a_width, int a_height);
  void updateCamera(const float4x4& worldView, const float4x4& proj);

  void clearGeom();
  void clearScene();
  void commitScene(uint32_t a_qualityLevel = BUILD_HIGH);

  virtual void GetExecutionTime(const char *a_funcName, float a_out[4]) {}
  virtual void CommitDeviceData() {}
  virtual void UpdateMembersPlainData() {}
  virtual void UpdateMembersVectorData() {}

  void setPreset(const MultiRenderPreset& a_preset);
  MultiRenderPreset& getPreset();
  void setPresetDR(const SparseDRPreset& a_preset_dr);
  SparseDRPreset& getPresetDR();

  void setSeed(uint32_t seed) { m_seed = seed; }
  uint32_t getSeed() const { return m_seed; }

  void clear(uint32_t a_width, uint32_t a_height, const char *a_what);

  std::string getAllExecTimesHeader();
  std::string getAllExecTimes();


// Adding geometry and whatnot

  uint32_t addTexture (const Image2D<float4> &image);
  uint32_t addMaterial(const MultiRendererMaterial &material);
  void     setMaterial(uint32_t matId, uint32_t geomId);

  const std::vector<MultiRendererMaterial>& getMaterials() { return m_materials; }
  const std::vector<std::shared_ptr<ICombinedImageSampler>> &getTextures() { return m_textures; }

  void setLights(const std::vector<Light>& lights);

  uint32_t addInstance(uint32_t a_geomId, const float4x4 &a_matrix);
  uint32_t addGeomAABB(uint32_t a_typeId, const CRT_AABB *boxMinMaxF8, size_t a_boxNumber, void** a_customPrimPtrs, size_t a_customPrimCount);

#ifndef KERNEL_SLICER
  void setScene(SdfSBSView scene);

  uint32_t addGeomSBS(SdfSBSView octree, BuildOptions a_qualityLevel = BUILD_HIGH);
#endif


// Rendering

  void render(float4 *imageData, uint32_t a_width, uint32_t a_height, const char *a_what, int a_passNum = 1);
  void render(float4 *imageData, uint32_t a_width, uint32_t a_height,
                   const float4x4& a_worldView, const float4x4& a_proj,
                   MultiRenderPreset preset, int a_passNum = 1);

  virtual void castRayBlock(uint32_t tidX, float4 *out_color, uint32_t a_numPasses);
  virtual void castRay(uint32_t tidX, float4 *out_color __attribute__((size("tidX"))));

  virtual void packXYBlock(uint32_t tidX, uint32_t tidY, uint32_t a_passNum);
  virtual void packXY(uint32_t tidX, uint32_t tidY);
  void CPUPackXY();


// Intersect

  float  evalDistTrilinear(const float values[8], float3 dp);
  float3 evalDistTrilinearGrad(const float values[8], float3 dp);
  float  loadDistTrilinear(uint32_t nodeId, float3 voxelPos, uint32_t v_size, float sz_inv, const SdfSBSHeader &header, float values[8]);
  float  loadDistTricubic(uint32_t nodeId, float3 voxelPos, uint32_t v_size, float sz_inv, const SdfSBSHeader &header, float values[64]);
  float  tricubicInterpolation(const float grid[64], const float dp[3]);

  uint32_t encodeRGBA8(  float4 c);
  float4   decodeRGBA8(uint32_t c);
  float2   encodeNormal( float3 n);
  float3   decodeNormal( float2 v);
  bool needNormal();


  float3 rand3(uint32_t x, uint32_t y, uint32_t iter);
  float2 rand2(uint32_t x, uint32_t y, uint32_t iter);


  CRT_Hit getRayNearestHit(float4 posAndNear, float4 dirAndFar);

  void BVH2TraverseF32(const float3 ray_pos, const float3 ray_dir, float tNear,
                       uint32_t instId, uint32_t geomId, bool stopOnFirstHit,
                       CRT_Hit *pHit);

  void intersectVoxelTrilinear(uint32_t type, const float3 ray_dir, uint32_t instId, uint32_t geomId,
                               float values[8], uint32_t nodeId, uint32_t primId, float d, float qNear,
                               float qFar, float2 fNearFar, float3 start_q,
                               CRT_Hit *pHit);

  void intersectVoxelTricubic(uint32_t type, const float3 ray_dir, uint32_t instId, uint32_t geomId,
                              float values[64], uint32_t nodeId, uint32_t primId, float d, float qNear,
                              float qFar, float2 fNearFar, float3 start_q,
                              CRT_Hit *pHit);

  void intersectBrick(uint32_t type, const float3 ray_pos, const float3 ray_dir,
                      float tNear, uint32_t instId, uint32_t geomId,
                      uint32_t a_start, uint32_t a_count,
                      CRT_Hit *pHit);


// Optimization

  void optimize(const std::string &metrics_dir, uint32_t start_grid_size, bool no_last_step_resize, std::vector<SparseDRPreset> presets,
                    const std::string &scene_name = "", uint32_t ckpt_offset = 0u, uint32_t preset_offset = UINT32_MAX);
  void optimizationEpoch(SparseDRPreset preset, SdfSBS &sbs, uint32_t iter_offset = 0u, const std::string &scene_name = "", const std::string &metrics_dir = "");

  void optimizerAdam(uint32_t iter, const float *dX, float *X, float *tmp, uint32_t size);

  float regularization(float *out_dLoss_dS, uint3 size_in, float *reg_array);
  float regularizeSBS(uint32_t sbs_id);

  void setReference(const std::vector<LiteImage::Image2D<float4>>& images,
                    const std::vector<LiteMath::float4x4>& worldView,
                    const std::vector<LiteMath::float4x4>& proj);

  uint32_t findNeighbourValue(int3 brick_id3d, int3 dist_id3d, uint32_t nodes_offset, uint32_t n_id, uint32_t v_size);
  void mapBricks3D(uint32_t sbs_id, uint32_t lod, bool surface_bricks_only = true);

  const LiteImage::Image2D<float4> &getLastImage(uint32_t view_id) const { return m_imageRes; }
  const float *getLastdLoss_dS() const { return m_dLossSum.data(); }
  void debugRenderBrickBorder(SdfSBSView scene, const std::string &img_fpath);

// Rendering: DR part

  float renderDR(float *out_dLoss_dS, uint32_t params_count);
  float renderDRFiniteDiff(float *out_dLoss_dS, uint32_t params_count, uint32_t start_index, uint32_t end_index, float delta);

  virtual void castRayGradBlock(uint32_t tidX, uint32_t a_numPasses = 1);
  virtual void castRayGrad(uint32_t tidX);

  virtual void castRayBorderGradBlock(uint32_t tidX, uint32_t a_numPasses = 1);
  virtual void castRayBorderGrad(uint32_t tidX);

  virtual void castRayBorderGradSVMBlock(uint32_t tidX, uint32_t a_numPasses = 1);
  virtual void castRayBorderGradSVM(uint32_t tidX);

  float2 worldToSS(float4 pos);

  float4 computeColor(const CRT_HitDR &hit);
  float3 computeColorGrad(const CRT_HitDR &hit, float3 &dColor_dDiffuse, float3x3 &dColor_dNorm);
  void initBuffersDR(uint32_t param_count);
  void updateBuffersDR(uint32_t image_id);
  void initBuffersSBSInfo(uint32_t geomId, uint32_t lod, SBSInfoArrays &sbs_info);
  void initBuffersSBSInfo(uint32_t brick_size, const std::vector<SdfSBSNode> &sbs_nodes, uint32_t nodes_offset,
                          uint32_t  nodes_end, const std::vector<uint32_t>  &sbs_values, const std::vector<float> &sbs_values_f, uint32_t lod, SBSInfoArrays &sbs_info);

  // CPU -> GPU
  virtual void buffersToGPU  (uint32_t dr_buffer_flags) {}
  // GPU -> CPU
  virtual void buffersFromGPU(uint32_t dr_buffer_flags) {}


// Intersect: DR part

  CRT_HitDR getRayNearestHitGrad(uint32_t ray_flags, float4 posAndNear, float4 dirAndFar, RayDiffPayload *relax_pt);

  void BVH2TraverseF32WithGrad(uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir, float tNear,
                               uint32_t instId, uint32_t geomId, bool stopOnFirstHit, RayDiffPayload *relax_pt, CRT_HitDR *pHit);

  void intersectLeafPrimitivesGrad(uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir, float tNear, uint32_t instId, uint32_t geomId,
                                   uint32_t a_start, uint32_t a_count, RayDiffPayload *relax_pt, CRT_HitDR *pHit);

  void intersectBrickGrad(uint32_t type, uint32_t ray_flags, const float3 ray_pos, const float3 ray_dir, float tNear, uint32_t instId, uint32_t geomId,
                          uint32_t bvhNodeId, uint32_t a_count, RayDiffPayload *relax_pt, CRT_HitDR *pHit);

  float intersectVoxelTrilinearGrad(uint32_t ray_flags, const float3 ray_dir, float values[8], float dValues[8], float d,
                  float qNear, float qFar, float3 start_q, bool find_missed_hit, RayDiffPayload *relax_pt);

  void dIntersect_dValues(uint32_t ray_flags, const float3 ray_dir, float values[8], float d,
                          float qNear, float qFar, float3 start_q, float out_dValues[8]);

  float4 lossGrad(uint32_t loss_function, float4 color, float4 ref_color);
  float  loss    (uint32_t loss_function, float4 color, float4 ref_color);

  void redistanceSBS(uint32_t sbs_id, float dist_spacing, uint32_t lod);
  void redistanceSurfaceSBS(uint32_t sbs_id, float dist_spacing, uint32_t lod);

#ifndef KERNEL_SLICER
  void redistInit         (uint32_t sbs_id, float dist_spacing);
  bool redistUpdate       (uint32_t sbs_id, float dist_spacing);
  void redistFindNeighbors(uint32_t sbs_id, float dist_spacing);

  int3   getBrickSide      (uint32_t node_index, uint32_t dist_offset, BrickNeighborType side, uint32_t v_size, float *out_arr);
  float2 getBrickSideMinmax(uint32_t node_index, uint32_t dist_offset, BrickNeighborType side, uint32_t v_size);
  void  addNeighborInfo(uint32_t brick_id, uint32_t n_brick_id, int side_id, int n_side_id);
  float checkCOBSideEdges(uint32_t n, uint32_t nodes_offset, uint32_t dist_offset, int rad, int dist_sign,
                          int j_coef, bool is_loop2, const int3 &search_center_ind, const int3 &dims,
                          const int3 &brick_min, const int3 &brick_max, float dist_spacing, uint32_t v_size);
  bool redistExtrapolate     (uint32_t nodes_offset, uint32_t dist_offset, float dist_spacing, uint32_t v_size);
  bool redistExtrapolateSides(uint32_t nodes_offset, uint32_t dist_offset, uint32_t brick_id, uint32_t n_brick_id,
                              uint32_t side_id, uint32_t n_side_id, float dist_spacing, uint32_t v_size);
#endif


// kernels

  virtual void kernel_packXY(uint32_t tidX, uint32_t tidY);
  void kernel_initEyeRay(uint32_t tidX, float2 d, float4 *rayPosAndNear, float4 *rayDirAndFar);
  float4 kernel_rayTrace(uint32_t tidX, const float4 *rayPosAndNear, const float4 *rayDirAndFar);

  CRT_HitDR kernel_rayTraceBorderDR(uint32_t tidX, const float4 *rayPosAndNear, const float4 *rayDirAndFar, RayDiffPayload &payload);
  CRT_HitDR kernel_rayTraceInternalDR(uint32_t tidX, const float4 *rayPosAndNear, const float4 *rayDirAndFar, RayDiffPayload &payload);


// Delete later?
  virtual void SceneRestrictions(uint32_t a_restrictions[4]) const
  {
    // TODO: Mesh support
    const uint32_t maxMeshes            = 0;
    const uint32_t maxTotalVertices     = 0;
    const uint32_t maxTotalPrimitives   = 0;
    const uint32_t maxPrimitivesPerMesh = 0;

    a_restrictions[0] = maxMeshes;
    a_restrictions[1] = maxTotalVertices;
    a_restrictions[2] = maxTotalPrimitives;
    a_restrictions[3] = maxPrimitivesPerMesh;
  }
}; // SparseDR END


// Functions

#ifndef KERNEL_SLICER
uint32_t fillSBSValues(const std::map<int3, uint32_t, CustomLessInt3> &existing_bricks, std::vector<uint32_t> &sbs_values, uint32_t v_size, int3 all_min, int3 all_max);
#endif

bool sparsifySBS(SdfSBS &grid, uint32_t brick_padding, uint32_t lod, bool copy_tex = true);
bool sparsifySBS(const SdfSBSHeader &sbs_header, std::vector<SdfSBSNode> &sbs_nodes, uint32_t nodes_offset,
                 uint32_t nodes_end, std::vector<uint32_t> &sbs_values, std::vector<float> &sbs_valuesf, uint32_t brick_padding, uint32_t lod, bool copy_tex = true);

void upsampleGrid(SdfSBS &grid, uint32_t &grid_size, int brick_size);
void upsampleSBS (SdfSBS &grid, uint32_t lod, bool copy_tex = true);
void upsampleSBS(const SdfSBSHeader &sbs_header, std::vector<SdfSBSNode> &sbs_nodes, uint32_t nodes_offset,
                 uint32_t nodes_end, std::vector<uint32_t> &sbs_values, std::vector<float> &sbs_values_f, uint32_t lod, bool copy_tex = true);

void redistance(float *dist_in, uint3 size_in, float dist_spacing, uint32_t num_iters, float *dist_bord, bool *frozen);
float redistSolveEikonal(float3 axes_mins, float dist_spacing);

void RedistanceSBS(SdfSBS &grid, float dist_spacing, uint32_t lod);
void RedistanceSurfaceSBS(SdfSBS &grid, float dist_spacing, uint32_t lod);

float3 checkEikonal3D(float *dist_in, uint3 size_in, float dist_spacing);
float3 checkEikonal3D(const SdfSBS &grid, uint32_t lod, float dist_spacing);
float3x3 compareRedistancingMethods(const SdfSBS &dense_sbs, const SdfSBS &sparse_sbs, uint32_t lod);

std::shared_ptr<SparseDR> CreateSparseDR(uint32_t device, const char *a_buildName = nullptr, const char *a_layoutName = nullptr);


struct EmptyGeomDataDR : public AbstractObjectDR
{
  EmptyGeomDataDR() {m_tag = GetTag();}

  uint32_t GetTag() const override { return TAG_NONE; }
  uint32_t Intersect(float4 rayPosAndNear, float4 rayDirAndFar, CRT_LeafInfo info,
                     CRT_Hit *pHit, SparseDR *pData)   const override
  {
    return TAG_NONE;
  }
};

struct GeomDataSdfBrickDR : public AbstractObjectDR
{
  GeomDataSdfBrickDR() {m_tag = GetTag();}

  uint32_t GetTag() const override { return TAG_SDF_BRICK; }
  uint32_t Intersect(float4 rayPosAndNear, float4 rayDirAndFar, CRT_LeafInfo info,
                     CRT_Hit *pHit, SparseDR *SparseDR)   const override
  {
    float3 ray_pos = to_float3(rayPosAndNear);
    float3 ray_dir = to_float3(rayDirAndFar);
    float tNear    = rayPosAndNear.w;
    float tPrev    = pHit->t;
    uint32_t geometryId = geomId;
    uint32_t globalAABBId = SparseDR->m_geomStartEnd[geometryId].x + info.aabbId;
    uint32_t start_count_packed = SparseDR->m_primIdCount[globalAABBId];
    uint32_t a_start = EXTRACT_START(start_count_packed);
    uint32_t a_count = EXTRACT_COUNT(start_count_packed);
    uint32_t type = SparseDR->m_geomData[geometryId].type;

    SparseDR->intersectBrick(type, ray_pos, ray_dir, tNear, info.instId, geometryId, a_start, a_count, pHit);
    return pHit->t >= tPrev  ? TAG_NONE : TAG_SDF_BRICK;
  }
};
