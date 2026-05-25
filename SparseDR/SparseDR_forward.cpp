#include "SparseDR.h"
#include "sdf/simple/sdf_simple.h"

#include <fstream>


// Scene configuration

static constexpr std::size_t reserveSize = 1000;

static uint32_t type_to_tag(uint32_t type)
{
  switch (type)
  {
    case TYPE_SDF_SBS:
    case TYPE_SDF_SBS_TEX:
    case TYPE_SDF_SBS_COL:
      return AbstractObjectDR::TAG_SDF_BRICK;

    default:
      return AbstractObjectDR::TAG_NONE;
  }
}


SparseDR::SparseDR(const char *a_buildName, const char *a_layoutName) :
                                m_buildName(a_buildName != nullptr ? a_buildName : ""),
                                m_layoutName(a_layoutName != nullptr ? a_layoutName : "") {
  m_preset    = getDefaultPreset  ();
  m_preset_dr = getDefaultPresetDR();

  m_textures.resize(MULTI_RENDER_MAX_TEXTURES);

  LiteImage::Image2D<float4> texture = LiteImage::Image2D<float4>(16, 16, float4(0,1,1,1)); //LiteImage::LoadImage<float4>("scenes/porcelain.jpg");
  for (int i=0;i<MULTI_RENDER_MAX_TEXTURES;i++)
    addTexture(texture);
  addMaterial({MULTI_RENDER_MATERIAL_TYPE_TEXTURED, DEFAULT_TEXTURE});
  m_activeTexturesCount = 1;

  m_matIdbyPrimId.push_back(DEFAULT_MATERIAL);

  m_seed = rand();

  m_lights = {create_direct_light(float3(1,1,1), float3(2.0f/3.0f)), create_ambient_light(float3(0.25, 0.25, 0.25))};

  m_bg_color = float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void SparseDR::setViewport(int a_xStart, int a_yStart, int a_width, int a_height)
{
  m_width  = a_width;
  m_height = a_height;
  m_packedXY_width  = PACK_XY_BLOCK_SIZE*((a_width  + PACK_XY_BLOCK_SIZE - 1) / PACK_XY_BLOCK_SIZE);
  m_packedXY_height = PACK_XY_BLOCK_SIZE*((a_height + PACK_XY_BLOCK_SIZE - 1) / PACK_XY_BLOCK_SIZE);;
  m_packedXY.resize(m_packedXY_width*m_packedXY_height);
}

void SparseDR::setPreset(const MultiRenderPreset& a_preset) { m_preset = a_preset; }
MultiRenderPreset& SparseDR::getPreset() { return m_preset; }

void SparseDR::updateCamera(const LiteMath::float4x4& worldView, const LiteMath::float4x4& proj)
{
  m_proj = proj;
  m_world_view = worldView;
  m_proj_inv      = inverse4x4(proj);
  m_world_view_inv = inverse4x4(worldView);
}

void SparseDR::clearGeom()
{
  m_geomData.reserve(std::max<std::size_t>(reserveSize, m_geomData.capacity()));
  m_geomData.resize(0);
  m_abstractObjectPtrs.reserve(m_geomData.capacity());
  m_abstractObjectPtrs.resize(0);

  m_geomStartEnd.reserve(m_geomData.capacity());
  m_geomStartEnd.resize(0);

  m_nodePairsBLAS.reserve(std::max<std::size_t>(100000, m_nodePairsBLAS.capacity()));
  m_nodePairsBLAS.resize(0);

  m_abstractObjects.reserve(reserveSize);
  m_abstractObjects.resize(0);

  m_primIdCount.resize(0);
  m_nodesTLAS.resize(0);

  m_SdfSBSData.resize(0);
  m_SdfSBSDataF.resize(0);
  m_SdfSBSNodes.resize(0);
  m_SdfSBSHeaders.resize(0);
  m_SdfSBSRoots.resize(0);

  clearScene();
}

void SparseDR::clearScene()
{
  m_instanceData.reserve(std::max<std::size_t>(reserveSize, m_instanceData.capacity()));
  m_instanceData.resize(0);
}

void SparseDR::commitScene(uint32_t a_qualityLevel)
{
  assert(m_instanceData.size() > 0);

  //if there is only 1 instance, there is no need in TLAS
  if (m_instanceData.size() > 1)
  {
    std::vector<Box4f> instBoxes(m_instanceData.size());
    for (size_t i = 0; i < m_instanceData.size(); i++) {
      instBoxes[i].boxMin = m_instanceData[i].boxMin;
      instBoxes[i].boxMax = m_instanceData[i].boxMax;
    }

    BuilderPresets presets = {BVH2_LEFT_OFFSET, BVHQuality::HIGH, 1};
    m_nodesTLAS = BuildBVH((const BVHNode *)instBoxes.data(), instBoxes.size(), presets).nodes;
  }
  else
  {
    m_nodesTLAS = {BVHNode()};
    m_nodesTLAS[0].boxMin = to_float3(m_instanceData[0].boxMin);
    m_nodesTLAS[0].boxMax = to_float3(m_instanceData[0].boxMax);
    m_nodesTLAS[0].leftOffset = LEAF_BIT;
    m_nodesTLAS[0].escapeIndex = LEAF_NORMAL;
  }

  //Create a vector of pointers from geom data
  //It is required to use virtual functions on GPU
  //And call different intersection shaders for each type

  m_abstractObjectPtrs.resize(m_abstractObjects.size());
  for (size_t i = 0; i < m_abstractObjects.size(); i++)
    m_abstractObjectPtrs[i] = m_abstractObjects.data() + i;
}

std::string SparseDR::getAllExecTimesHeader()
{
  std::string res;
  res +=  "Forw_exec;Forw_toGPU;Forw_fromGPU;Forw_overhead;";
  res +=  "BackInternal_exec;BackInternal_toGPU;BackInternal_fromGPU;BackInternal_overhead;";
  res +=  "BackExternal_exec;BackExternal_toGPU;BackExternal_fromGPU;BackExternal_overhead;";
  return res + '\n';
}

std::string SparseDR::getAllExecTimes()
{
  float cast_ray_float_single[4] = {0.f, 0.f, 0.f, 0.f};
  float cast_ray_with_grad[4] = {0.f, 0.f, 0.f, 0.f};
  float cast_ray_border[4] = {0.f, 0.f, 0.f, 0.f};

  GetExecutionTime("castRay", cast_ray_float_single);
  GetExecutionTime("castRayGrad", cast_ray_with_grad);
  GetExecutionTime("castRayBorderGrad", cast_ray_border);

  std::string res;
  res += std::to_string(cast_ray_float_single[0]) + ';' + std::to_string(cast_ray_float_single[1]) + ';' + std::to_string(cast_ray_float_single[2]) + ';' + std::to_string(cast_ray_float_single[3]) + ';';
  res +=    std::to_string(cast_ray_with_grad[0]) + ';' +    std::to_string(cast_ray_with_grad[1]) + ';' +    std::to_string(cast_ray_with_grad[2]) + ';' +    std::to_string(cast_ray_with_grad[3]) + ';';
  res +=       std::to_string(cast_ray_border[0]) + ';' +       std::to_string(cast_ray_border[1]) + ';' +       std::to_string(cast_ray_border[2]) + ';' +       std::to_string(cast_ray_border[3]) + ';';
  return res + '\n';
}

// Adding geometry and whatnot

uint32_t SparseDR::addTexture(const Image2D<LiteMath::float4> &image)
{
  assert(m_activeTexturesCount < m_textures.size());
  std::shared_ptr<Image2D<LiteMath::float4>> pTexture1 = std::make_shared<Image2D<LiteMath::float4>>(image.width(), image.height(), image.data());
  Sampler sampler;
  sampler.filter   = Sampler::Filter::LINEAR;
  sampler.addressU = Sampler::AddressMode::CLAMP;
  sampler.addressV = Sampler::AddressMode::CLAMP;
  m_textures[m_activeTexturesCount] = MakeCombinedTexture2D(pTexture1, sampler);
  m_activeTexturesCount++;

  return m_activeTexturesCount - 1;
}
uint32_t SparseDR::addMaterial(const MultiRendererMaterial &material)
{
  m_materials.push_back(material);
  return m_materials.size() - 1;
}
void SparseDR::setMaterial(uint32_t matId, uint32_t geomId)
{
  m_matIdbyPrimId.push_back(matId);
  if (geomId >= m_matIdOffsets.size())
    m_matIdOffsets.resize(geomId + 1, uint2(0,1));
  m_matIdOffsets[geomId] = uint2(m_matIdbyPrimId.size()-1, 1);
}

void SparseDR::setLights(const std::vector<Light>& lights) { m_lights = lights; }

void SparseDR::setScene(SdfSBSView scene)
{
  clearGeom();
  auto geomId = addGeomSBS(scene);
  addInstance(geomId, LiteMath::float4x4());
  commitScene();
}


uint32_t SparseDR::addGeomAABB(uint32_t a_typeId, const CRT_AABB *boxMinMaxF8, size_t a_boxNumber, void** a_customPrimPtrs, size_t a_customPrimCount)
{
  // append data to global arrays and fix offsets
  auto presets = BuilderPresetsFromString(m_buildName.c_str());
  auto layout  = LayoutPresetsFromString(m_layoutName.c_str());
  auto bvhData = BuildBVHFatCustom((const BVHNode*)boxMinMaxF8, a_boxNumber, presets, layout);

  m_nodePairsBLAS.insert(m_nodePairsBLAS.end(), bvhData.nodes.begin(), bvhData.nodes.end());

  const size_t oldSize = m_primIdCount.size();
  m_primIdCount.resize(oldSize + a_boxNumber);
  for (int i=0; i<a_boxNumber; i++)
    m_primIdCount[oldSize+i] = i;
  m_geomStartEnd.push_back(uint2(uint32_t(oldSize), uint32_t(m_primIdCount.size())));

  return uint32_t(m_geomStartEnd.size() - 1);
}

uint32_t SparseDR::addGeomSBS(SdfSBSView octree, BuildOptions a_qualityLevel)
{
  assert(octree.size > 0 && octree.values_count > 0);
  assert(octree.size < (1u<<28) && octree.values_count < (1u<<28));

  uint32_t type = TYPE_SDF_SBS;
  uint32_t node_layout = octree.header.aux_data & SDF_SBS_NODE_LAYOUT_MASK;
  if (node_layout == SDF_SBS_NODE_LAYOUT_UNDEFINED || node_layout == SDF_SBS_NODE_LAYOUT_DX) //only distances
  {
    type = TYPE_SDF_SBS;
  }
  else if (node_layout == SDF_SBS_NODE_LAYOUT_DX_UV16) //textured
  {
    type = TYPE_SDF_SBS_TEX;
  }
  else if (node_layout == SDF_SBS_NODE_LAYOUT_DX_RGB8 ||
           node_layout == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F ||
           node_layout == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN) //colored
  {
    type = TYPE_SDF_SBS_COL;
  }
  else
  {
    fprintf(stderr, SPARSEDR_ERR("AddGeom_SdfSBS", "Unsupported node layout %u"), node_layout);
  }

  //SDF octree is always a unit cube
  float4 mn = float4(-1,-1,-1,1);
  float4 mx = float4( 1, 1, 1,1);

  //fill geom data array
  m_abstractObjects.resize(m_abstractObjects.size() + 1);
  uint32_t typeTag = type_to_tag(type);
  new (m_abstractObjects.data() + m_abstractObjects.size() - 1) GeomDataSdfBrickDR();

  m_abstractObjects.back().geomId = m_abstractObjects.size() - 1;
  m_abstractObjects.back().m_tag = typeTag;


  m_geomData.emplace_back();
  m_geomData.back().boxMin = mn;
  m_geomData.back().boxMax = mx;
  m_geomData.back().offset = uint2(m_SdfSBSRoots.size(), 0);
  m_geomData.back().bvhOffset = m_nodePairsBLAS.size();
  m_geomData.back().type = type;

  //fill octree-specific data arrays
  uint32_t n_offset = m_SdfSBSNodes.size();
  uint32_t v_offset = m_SdfSBSData.size();
  m_SdfSBSRoots.push_back(n_offset);
  m_SdfSBSHeaders.push_back(octree.header);
  m_SdfSBSNodes.insert(m_SdfSBSNodes.end(), octree.nodes, octree.nodes + octree.size);
  m_SdfSBSData.insert(m_SdfSBSData.end(), octree.values, octree.values + octree.values_count);

  for (int i=n_offset; i<m_SdfSBSNodes.size(); i++)
    m_SdfSBSNodes[i].data_offset += v_offset;

  if (node_layout == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F ||
      node_layout == SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN) //indexed layout reqires float values
  {
    uint32_t f_offset = m_SdfSBSDataF.size();
    m_SdfSBSDataF.insert(m_SdfSBSDataF.end(), octree.values_f, octree.values_f + octree.values_f_count);

    //all integer values are indices, so we need to remap them
    for (int i=v_offset; i<m_SdfSBSData.size(); i++)
      m_SdfSBSData[i] += f_offset;
  }
  else
  {
    assert(octree.values_f_count == 0);
  }

  //create list of bboxes for BLAS
  std::vector<BVHNode> orig_nodes;

  //one node for each brick
    orig_nodes.resize(octree.size);
    for (int i=0;i<octree.size;i++)
    {
      float px = octree.nodes[i].pos_xy >> 16;
      float py = octree.nodes[i].pos_xy & 0x0000FFFF;
      float pz = octree.nodes[i].pos_z_lod_size >> 16;
      float sz = octree.nodes[i].pos_z_lod_size & 0x0000FFFF;

      orig_nodes[i].boxMin = float3(-1,-1,-1) + 2.0f*float3(px,py,pz)/sz;
      orig_nodes[i].boxMax = orig_nodes[i].boxMin + 2.0f*float3(1,1,1)/sz;
    }

  //edge case - one node for whole scene
  //add one more node, because embree breaks when
  //it tries to build BVH with only one node
  if (orig_nodes.size() == 1)
  {
    orig_nodes.resize(2);
    orig_nodes[1].boxMin = orig_nodes[0].boxMin - 0.001f*float3(1,1,1);
    orig_nodes[1].boxMax = orig_nodes[0].boxMin;
  }

  return addGeomAABB(typeTag, (const CRT_AABB*)orig_nodes.data(), orig_nodes.size(), nullptr, 1);
}

uint32_t SparseDR::addInstance(uint32_t a_geomId, const float4x4 &a_matrix)
{
  if(a_geomId & CRT_GEOM_MASK_AABB_BIT) // TEMP SOLUTION !!!
    a_geomId = (a_geomId & 0x7fffffff); // TEMP SOLUTION !!!

  const auto &boxMin = m_geomData[a_geomId].boxMin;
  const auto &boxMax = m_geomData[a_geomId].boxMax;

  // (1) mult mesh bounding box vertices with matrix to form new bouding box for instance
  float4 boxVertices[8]{
      a_matrix * float4{boxMin.x, boxMin.y, boxMin.z, 1.0f},
      a_matrix * float4{boxMax.x, boxMin.y, boxMin.z, 1.0f},
      a_matrix * float4{boxMin.x, boxMax.y, boxMin.z, 1.0f},
      a_matrix * float4{boxMin.x, boxMin.y, boxMax.z, 1.0f},
      a_matrix * float4{boxMax.x, boxMax.y, boxMin.z, 1.0f},
      a_matrix * float4{boxMax.x, boxMin.y, boxMax.z, 1.0f},
      a_matrix * float4{boxMin.x, boxMax.y, boxMax.z, 1.0f},
      a_matrix * float4{boxMax.x, boxMax.y, boxMax.z, 1.0f},
  };

  Box4f newBox;
  for (size_t i = 0; i < 8; i++)
    newBox.include(boxVertices[i]);

  // (2) append bounding box and matrices
  const uint32_t oldSize = uint32_t(m_instanceData.size());
  InstanceData instance;
  instance.boxMin = newBox.boxMin;
  instance.boxMax = newBox.boxMax;
  instance.geomId = a_geomId;
  instance.transform = a_matrix;
  instance.transformInv = inverse4x4(a_matrix);
  instance.transformInvTransposed = transpose(inverse4x4(a_matrix));

  m_instanceData.push_back(instance);

  return oldSize;
}

void SparseDR::CPUPackXY()
{
  #pragma omp parallel for collapse(2)
  for(int y=0;y<m_packedXY_height;y++)
    for(int x=0;x<m_packedXY_width;x++)
      kernel_packXY(x, y);
}


// Rendering (forward)

void SparseDR::render(float4 *imageData, uint32_t a_width, uint32_t a_height,
                                 const LiteMath::float4x4& a_worldView, const LiteMath::float4x4& a_proj,
                                 MultiRenderPreset preset, int a_passNum)
{
  setViewport(0,0, a_width, a_height);
  updateCamera(a_worldView, a_proj);
  setPreset(preset);
  CommitDeviceData();
  clear(a_width, a_height, "color");
  render(imageData, a_width, a_height, "color", a_passNum);
}

void SparseDR::render(float4 *a_outColor, uint32_t a_width, uint32_t a_height, const char *a_what, int a_passNum)
{
//   profiling::Timer timer;
  for (int i=0;i<a_passNum;i++)
    castRayBlock(m_packedXY_width*m_packedXY_height, a_outColor, a_passNum);
//   timeDataByName["CastRayFloatSingleBlock"] = timer.getElapsedTime().asMilliseconds();
}

void SparseDR::castRayBlock(uint32_t tidX, float4 *out_color, uint32_t a_numPasses)
{
  //CPU version is mostly used by debug, so better make it single-threaded
  //also per-pixel debug does not work with multithreading
  //#ifndef _DEBUG
  #pragma omp parallel for default(shared)
  //#endif
  for(int i=0;i<tidX;i++)
    castRay(i, out_color);
}


#ifdef SPARSE_DR_CREATE_DEBUG_VERSION
std::shared_ptr<SparseDR> CreateSparseDR(uint32_t device, const char *a_buildName, const char *a_layoutName)
{
  return std::shared_ptr<SparseDR>(new SparseDR(a_buildName, a_layoutName));
}
#else
#ifdef USE_GPU
  #include "vk_context.h"
  #include "SparseDR_glsl.h"
  std::shared_ptr<SparseDR> CreateSparseDR_glsl(const char *a_buildName, const char *a_layoutName,
                                                           vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
#endif

std::shared_ptr<SparseDR> CreateSparseDR(uint32_t device, const char *a_buildName, const char *a_layoutName)
{
  if (device == DEVICE_GPU)
  {
#ifdef USE_GPU
    //create context with maximum supported features (i.e. with HW-RTX support even if we want comp shaders)
    std::vector<const char*> requiredExtensions;
    VkPhysicalDeviceFeatures2 deviceFeatures;

    requiredExtensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    deviceFeatures = SparseDR_glsl::ListRequiredDeviceFeatures(requiredExtensions);


#ifdef SPARSE_DR_QUANTIZE_GRAD
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    atomicFeatures.pNext = deviceFeatures.pNext;
    atomicFeatures.shaderBufferFloat32AtomicAdd = VK_TRUE;
    atomicFeatures.shaderSharedFloat32AtomicAdd = VK_TRUE;
    atomicFeatures.shaderImageFloat32AtomicAdd = VK_TRUE;

    deviceFeatures.pNext = &atomicFeatures;
#endif

    //globalContextInit will initialize context on first use
    bool use_validation_layer = false;
#ifdef _DEBUG
    printf(SPARSEDR_INFO("CreateSparseDR", "Using validation layer!"));
    use_validation_layer = true;
#endif
    vk_utils::VulkanContext context = vk_utils::globalContextInit(requiredExtensions, use_validation_layer, vk_utils::CHOOSE_DEVICE_AUTO, &deviceFeatures);

    std::shared_ptr<SparseDR> res_ptr_gpu = CreateSparseDR_glsl(a_buildName, a_layoutName, context, 256);

    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFeatures_get{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 deviceFeatures_get{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    deviceFeatures_get.pNext = &atomicFeatures_get;


    vkGetPhysicalDeviceFeatures2(context.physicalDevice, &deviceFeatures_get);
    printf(SPARSEDR_INFO("CreateSparseDR", "Is FP32 atomicAdd() available (buf/shared/img): [%d,%d,%d]"), atomicFeatures_get.shaderBufferFloat32AtomicAdd,
                                                                                                          atomicFeatures_get.shaderSharedFloat32AtomicAdd,
                                                                                                          atomicFeatures_get.shaderImageFloat32AtomicAdd);
    return res_ptr_gpu;
#endif

    printf(SPARSEDR_INFO("CreateSparseDR", "GPU not used, falling back to CPU"));
    device = DEVICE_CPU;
  }

  if (device == DEVICE_CPU)
    return std::shared_ptr<SparseDR>(new SparseDR(a_buildName, a_layoutName));
  else
    fprintf(stderr, SPARSEDR_ERR("CreateSparseDR", "Unsupported render device: %d"), device);
  return nullptr;
}
#endif