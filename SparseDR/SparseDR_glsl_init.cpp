#include <cstdint>
#include <vector>
#include <array>
#include <memory>
#include <limits>
#include <cassert>
#include "vk_copy.h"
#include "vk_context.h"
#include "ray_tracing/vk_rt_funcs.h"
#include "ray_tracing/vk_rt_utils.h"
#include "SparseDR_glsl.h"


std::shared_ptr<SparseDR> CreateSparseDR_glsl(const char * a_buildName, const char * a_layoutName, vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated)
{
  auto pObj = std::make_shared<SparseDR_glsl>(a_buildName, a_layoutName);
  pObj->SetVulkanContext(a_ctx);
  pObj->InitVulkanObjects(a_ctx.device, a_ctx.physicalDevice, a_maxThreadsGenerated);
  return pObj;
}

vk_utils::VulkanDeviceFeatures SparseDR_glsl_ListRequiredDeviceFeatures()
{
  vk_utils::VulkanDeviceFeatures res;
  res.features2 = SparseDR_glsl::ListRequiredDeviceFeatures(res.extensionNames);
  res.apiVersion = VK_API_VERSION_1_1;
  return res;
}

void SparseDR_glsl::InitVulkanObjects(VkDevice a_device, VkPhysicalDevice a_physicalDevice, size_t a_maxThreadsCount)
{
  m_physicalDevice = a_physicalDevice;
  m_device         = a_device;
  m_allCreatedPipelineLayouts.reserve(256);
  m_allCreatedPipelines.reserve(256);
  InitHelpers();
  InitBuffers(a_maxThreadsCount, true);
  InitKernels(".spv");
  AllocateAllDescriptorSets();
  // get timestampPeriod from device props
  //
  VkPhysicalDeviceProperties2 physicalDeviceProperties{};
  VkPhysicalDeviceSubgroupProperties  subgroupProperties{};
  subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  subgroupProperties.pNext = nullptr;
  physicalDeviceProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  physicalDeviceProperties.pNext = &subgroupProperties;
  vkGetPhysicalDeviceProperties2(m_physicalDevice, &physicalDeviceProperties);
  m_subgroupSize    = subgroupProperties.subgroupSize;
}

static uint32_t ComputeReductionAuxBufferElements(uint32_t whole_size, uint32_t wg_size)
{
  uint32_t sizeTotal = 0;
  while (whole_size > 1)
  {
    whole_size  = (whole_size + wg_size - 1) / wg_size;
    sizeTotal  += std::max<uint32_t>(whole_size, 1);
  }
  return sizeTotal;
}

VkBufferUsageFlags SparseDR_glsl::GetAdditionalFlagsForUBO() const
{
  return VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
}

uint32_t SparseDR_glsl::GetDefaultMaxTextures() const { return 256; }

void SparseDR_glsl::MakeComputePipelineAndLayout(const char* a_shaderPath, const char* a_mainName, const VkSpecializationInfo *a_specInfo, const VkDescriptorSetLayout a_dsLayout, VkPipelineLayout* pPipelineLayout, VkPipeline* pPipeline)
{
  VkPipelineShaderStageCreateInfo shaderStageInfo = {};
  shaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  shaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;

  auto shaderCode   = vk_utils::readSPVFile(a_shaderPath);
  auto shaderModule = vk_utils::createShaderModule(m_device, shaderCode);

  shaderStageInfo.module              = shaderModule;
  shaderStageInfo.pName               = a_mainName;
  shaderStageInfo.pSpecializationInfo = a_specInfo;

  VkPushConstantRange pcRange = {};
  pcRange.stageFlags = shaderStageInfo.stage;
  pcRange.offset     = 0;
  pcRange.size       = 128; // at least 128 bytes for push constants for all Vulkan implementations

  VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
  pipelineLayoutInfo.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineLayoutInfo.pushConstantRangeCount = 1;
  pipelineLayoutInfo.pPushConstantRanges    = &pcRange;
  pipelineLayoutInfo.pSetLayouts            = &a_dsLayout;
  pipelineLayoutInfo.setLayoutCount         = 1;

  VkResult res = vkCreatePipelineLayout(m_device, &pipelineLayoutInfo, nullptr, pPipelineLayout);
  if(res != VK_SUCCESS)
  {
    std::string errMsg = vk_utils::errorString(res);
    std::cout << "[ShaderError]: vkCreatePipelineLayout have failed for '" << a_shaderPath << "' with '" << errMsg.c_str() << "'" << std::endl;
  }
  else
    m_allCreatedPipelineLayouts.push_back(*pPipelineLayout);

  VkComputePipelineCreateInfo pipelineInfo = {};
  pipelineInfo.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.flags              = 0;
  pipelineInfo.stage              = shaderStageInfo;
  pipelineInfo.layout             = (*pPipelineLayout);
  pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
  res = vkCreateComputePipelines(m_device, m_pipelineCache, 1, &pipelineInfo, nullptr, pPipeline);
  if(res != VK_SUCCESS)
  {
    std::string errMsg = vk_utils::errorString(res);
    std::cout << "[ShaderError]: vkCreateComputePipelines have failed for '" << a_shaderPath << "' with '" << errMsg.c_str() << "'" << std::endl;
  }
  else
    m_allCreatedPipelines.push_back(*pPipeline);

  if (shaderModule != VK_NULL_HANDLE)
    vkDestroyShaderModule(m_device, shaderModule, VK_NULL_HANDLE);
}

void SparseDR_glsl::MakeComputePipelineOnly(const char* a_shaderPath, const char* a_mainName, const VkSpecializationInfo *a_specInfo, const VkDescriptorSetLayout a_dsLayout, VkPipelineLayout pipelineLayout, VkPipeline* pPipeline)
{
  VkPipelineShaderStageCreateInfo shaderStageInfo = {};
  shaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  shaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;

  auto shaderCode   = vk_utils::readSPVFile(a_shaderPath);
  auto shaderModule = vk_utils::createShaderModule(m_device, shaderCode);

  shaderStageInfo.module              = shaderModule;
  shaderStageInfo.pName               = a_mainName;
  shaderStageInfo.pSpecializationInfo = a_specInfo;

  VkComputePipelineCreateInfo pipelineInfo = {};
  pipelineInfo.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.flags              = 0;
  pipelineInfo.stage              = shaderStageInfo;
  pipelineInfo.layout             = pipelineLayout;
  pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
  VkResult res = vkCreateComputePipelines(m_device, m_pipelineCache, 1, &pipelineInfo, nullptr, pPipeline);
  if(res != VK_SUCCESS)
  {
    std::string errMsg = vk_utils::errorString(res);
    std::cout << "[ShaderError]: vkCreateComputePipelines have failed for '" << a_shaderPath << "' with '" << errMsg.c_str() << "'" << std::endl;
  }
  else
    m_allCreatedPipelines.push_back(*pPipeline);

  if (shaderModule != VK_NULL_HANDLE)
    vkDestroyShaderModule(m_device, shaderModule, VK_NULL_HANDLE);
}

void SparseDR_glsl::DeleteDeviceData()
{
  if(m_commitCount == 0)
    return;
  vkDestroyBuffer(m_device, m_classDataBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.all_referencesBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_SdfSBSDataBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_SdfSBSDataFBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_SdfSBSHeadersBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_SdfSBSNodesBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_SdfSBSRootsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_abstractObjectPtrsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_abstractObjectPtrs_dataSBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_abstractObjectPtrs_dataVBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_border_pixelsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_dLossTmpBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_geomDataBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_geomStartEndBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_image_debugBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_image_refBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_image_resBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_instanceDataBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_lightsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_lossBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_matIdOffsetsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_matIdbyPrimIdBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_materialsBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_nodePairsBLASBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_nodesTLASBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_packedXYBuffer, nullptr);
  vkDestroyBuffer(m_device, m_vdata.m_primIdCountBuffer, nullptr);
  for(auto obj : m_vdata.m_texturesArrayTexture)
    vkDestroyImage(m_device, obj, nullptr);
  for(auto obj : m_vdata.m_texturesArrayView)
    vkDestroyImageView(m_device, obj, nullptr);
  for(auto obj : m_vdata.m_texturesArraySampler)
  vkDestroySampler(m_device, obj, nullptr);
  if(copyKernelFloatDSLayout != VK_NULL_HANDLE)
     vkDestroyDescriptorSetLayout(m_device, copyKernelFloatDSLayout, nullptr);
  FreeAllAllocations(m_allMems);
}

SparseDR_glsl::~SparseDR_glsl()
{
  for(size_t i=0;i<m_allCreatedPipelines.size();i++)
    vkDestroyPipeline(m_device, m_allCreatedPipelines[i], nullptr);
  for(size_t i=0;i<m_allCreatedPipelineLayouts.size();i++)
    vkDestroyPipelineLayout(m_device, m_allCreatedPipelineLayouts[i], nullptr);
  vkDestroyDescriptorSetLayout(m_device, castRayBorderGradMegaDSLayout, nullptr);
  castRayBorderGradMegaDSLayout = VK_NULL_HANDLE;
  vkDestroyDescriptorSetLayout(m_device, castRayBorderGradSVMMegaDSLayout, nullptr);
  castRayBorderGradSVMMegaDSLayout = VK_NULL_HANDLE;
  vkDestroyDescriptorSetLayout(m_device, castRayGradMegaDSLayout, nullptr);
  castRayGradMegaDSLayout = VK_NULL_HANDLE;
  vkDestroyDescriptorSetLayout(m_device, packXYMegaDSLayout, nullptr);
  packXYMegaDSLayout = VK_NULL_HANDLE;
  vkDestroyDescriptorSetLayout(m_device, castRayMegaDSLayout, nullptr);
  castRayMegaDSLayout = VK_NULL_HANDLE;
  vkDestroyDescriptorPool(m_device, m_dsPool, NULL); m_dsPool = VK_NULL_HANDLE;
  DeleteDeviceData();
}

void SparseDR_glsl::InitHelpers()
{
  vkGetPhysicalDeviceProperties(m_physicalDevice, &m_devProps);
}

VkBufferMemoryBarrier SparseDR_glsl::BarrierForObjCounters(VkBuffer a_buffer)
{
  VkBufferMemoryBarrier bar = {};
  bar.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bar.buffer              = a_buffer;
  bar.offset              = 0;
  bar.size                = VK_WHOLE_SIZE; // TODO: count offset and size carefully, actually we can do this!
  return bar;
}

void SparseDR_glsl::InitKernel_castRayBorderGradMega(const char* a_filePath)
{
  std::string shaderPath = AlterShaderPath("shaders_glsl/castRayBorderGradMega.comp.spv");
  const VkSpecializationInfo* kspec = nullptr;
  castRayBorderGradMegaDSLayout = CreatecastRayBorderGradMegaDSLayout();
  if(m_megaKernelFlags.enablecastRayBorderGradMega)
  {
    MakeComputePipelineAndLayout(shaderPath.c_str(), "main", kspec, castRayBorderGradMegaDSLayout, &castRayBorderGradMegaLayout, &castRayBorderGradMegaPipeline);
  }
  else
  {
    castRayBorderGradMegaLayout   = nullptr;
    castRayBorderGradMegaPipeline = nullptr;
  }
}

void SparseDR_glsl::InitKernel_castRayBorderGradSVMMega(const char* a_filePath)
{
  std::string shaderPath = AlterShaderPath("shaders_glsl/castRayBorderGradSVMMega.comp.spv");
  const VkSpecializationInfo* kspec = nullptr;
  castRayBorderGradSVMMegaDSLayout = CreatecastRayBorderGradSVMMegaDSLayout();
  if(m_megaKernelFlags.enablecastRayBorderGradSVMMega)
  {
    MakeComputePipelineAndLayout(shaderPath.c_str(), "main", kspec, castRayBorderGradSVMMegaDSLayout, &castRayBorderGradSVMMegaLayout, &castRayBorderGradSVMMegaPipeline);
  }
  else
  {
    castRayBorderGradSVMMegaLayout   = nullptr;
    castRayBorderGradSVMMegaPipeline = nullptr;
  }
}

void SparseDR_glsl::InitKernel_castRayGradMega(const char* a_filePath)
{
  std::string shaderPath = AlterShaderPath("shaders_glsl/castRayGradMega.comp.spv");
  const VkSpecializationInfo* kspec = nullptr;
  castRayGradMegaDSLayout = CreatecastRayGradMegaDSLayout();
  if(m_megaKernelFlags.enablecastRayGradMega)
  {
    MakeComputePipelineAndLayout(shaderPath.c_str(), "main", kspec, castRayGradMegaDSLayout, &castRayGradMegaLayout, &castRayGradMegaPipeline);
  }
  else
  {
    castRayGradMegaLayout   = nullptr;
    castRayGradMegaPipeline = nullptr;
  }
}

void SparseDR_glsl::InitKernel_packXYMega(const char* a_filePath)
{
  std::string shaderPath = AlterShaderPath("shaders_glsl/packXYMega.comp.spv");
  const VkSpecializationInfo* kspec = nullptr;
  packXYMegaDSLayout = CreatepackXYMegaDSLayout();
  if(m_megaKernelFlags.enablepackXYMega)
  {
    MakeComputePipelineAndLayout(shaderPath.c_str(), "main", kspec, packXYMegaDSLayout, &packXYMegaLayout, &packXYMegaPipeline);
  }
  else
  {
    packXYMegaLayout   = nullptr;
    packXYMegaPipeline = nullptr;
  }
}

void SparseDR_glsl::InitKernel_castRayMega(const char* a_filePath)
{
  std::string shaderPath = AlterShaderPath("shaders_glsl/castRayMega.comp.spv");
  const VkSpecializationInfo* kspec = nullptr;
  castRayMegaDSLayout = CreatecastRayMegaDSLayout();
  if(m_megaKernelFlags.enablecastRayMega)
  {
    MakeComputePipelineAndLayout(shaderPath.c_str(), "main", kspec, castRayMegaDSLayout, &castRayMegaLayout, &castRayMegaPipeline);
  }
  else
  {
    castRayMegaLayout   = nullptr;
    castRayMegaPipeline = nullptr;
  }
}


void SparseDR_glsl::InitKernels(const char* a_filePath)
{
  InitKernel_castRayBorderGradMega(a_filePath);
  InitKernel_castRayBorderGradSVMMega(a_filePath);
  InitKernel_castRayGradMega(a_filePath);
  InitKernel_packXYMega(a_filePath);
  InitKernel_castRayMega(a_filePath);
}

void SparseDR_glsl::InitBuffers(size_t a_maxThreadsCount, bool a_tempBuffersOverlay)
{
  ReserveEmptyVectors();

  m_maxThreadCount = a_maxThreadsCount;
  std::vector<VkBuffer> allBuffers;
  allBuffers.reserve(64);

  struct BufferReqPair
  {
    BufferReqPair() {  }
    BufferReqPair(VkBuffer a_buff, VkDevice a_dev) : buf(a_buff) { vkGetBufferMemoryRequirements(a_dev, a_buff, &req); }
    VkBuffer             buf = VK_NULL_HANDLE;
    VkMemoryRequirements req = {};
  };

  struct LocalBuffers
  {
    std::vector<BufferReqPair> bufs;
    size_t                     size = 0;
    std::vector<VkBuffer>      bufsClean;
  };

  std::vector<LocalBuffers> groups;
  groups.reserve(16);


  size_t largestIndex = 0;
  size_t largestSize  = 0;
  for(size_t i=0;i<groups.size();i++)
  {
    if(groups[i].size > largestSize)
    {
      largestIndex = i;
      largestSize  = groups[i].size;
    }
    groups[i].bufsClean.resize(groups[i].bufs.size());
    for(size_t j=0;j<groups[i].bufsClean.size();j++)
      groups[i].bufsClean[j] = groups[i].bufs[j].buf;
  }
  auto& allBuffersRef = allBuffers;

  auto internalBuffersMem = AllocAndBind(allBuffersRef);
  if(a_tempBuffersOverlay)
  {
    for(size_t i=0;i<groups.size();i++)
      if(i != largestIndex)
        AssignBuffersToMemory(groups[i].bufsClean, internalBuffersMem.memObject);
  }
}

void SparseDR_glsl::ReserveEmptyVectors()
{
  if(all_references.capacity() == 0)
    all_references.reserve(4);
  if(m_SdfSBSData.capacity() == 0)
    m_SdfSBSData.reserve(4);
  if(m_SdfSBSDataF.capacity() == 0)
    m_SdfSBSDataF.reserve(4);
  if(m_SdfSBSHeaders.capacity() == 0)
    m_SdfSBSHeaders.reserve(4);
  if(m_SdfSBSNodes.capacity() == 0)
    m_SdfSBSNodes.reserve(4);
  if(m_SdfSBSRoots.capacity() == 0)
    m_SdfSBSRoots.reserve(4);
  if(m_abstractObjectPtrs.capacity() == 0)
    m_abstractObjectPtrs.reserve(4);
  if(m_border_pixels.capacity() == 0)
    m_border_pixels.reserve(4);
  if(m_dLossTmp.capacity() == 0)
    m_dLossTmp.reserve(4);
  if(m_geomData.capacity() == 0)
    m_geomData.reserve(4);
  if(m_geomStartEnd.capacity() == 0)
    m_geomStartEnd.reserve(4);
  if(m_image_debug.capacity() == 0)
    m_image_debug.reserve(4);
  if(m_image_ref.capacity() == 0)
    m_image_ref.reserve(4);
  if(m_image_res.capacity() == 0)
    m_image_res.reserve(4);
  if(m_instanceData.capacity() == 0)
    m_instanceData.reserve(4);
  if(m_lights.capacity() == 0)
    m_lights.reserve(4);
  if(m_loss.capacity() == 0)
    m_loss.reserve(4);
  if(m_matIdOffsets.capacity() == 0)
    m_matIdOffsets.reserve(4);
  if(m_matIdbyPrimId.capacity() == 0)
    m_matIdbyPrimId.reserve(4);
  if(m_materials.capacity() == 0)
    m_materials.reserve(4);
  if(m_nodePairsBLAS.capacity() == 0)
    m_nodePairsBLAS.reserve(4);
  if(m_nodesTLAS.capacity() == 0)
    m_nodesTLAS.reserve(4);
  if(m_packedXY.capacity() == 0)
    m_packedXY.reserve(4);
  if(m_primIdCount.capacity() == 0)
    m_primIdCount.reserve(4);
}
static size_t GetSizeByTag_AbstractObjectDR(uint32_t a_tag)
{
  switch(a_tag)
  {
    case AbstractObjectDR::TAG_SDF_BRICK: return sizeof(GeomDataSdfBrickDR);
    default : return sizeof(EmptyGeomDataDR);
  }
};

static size_t PackObject_AbstractObjectDR(std::vector<uint8_t>& buffer, const AbstractObjectDR* a_ptr) // todo: generate implementation via dynamic_cast or static_cast (can be used because we know the type)
{
  const size_t objSize  = GetSizeByTag_AbstractObjectDR(a_ptr->GetTag());
  const size_t currSize = buffer.size();
  const size_t nextSize = buffer.size() + objSize - sizeof(void*); // minus vptr size
  buffer.resize(nextSize);
  const char* objData = ((const char*)a_ptr) + sizeof(void*);      // do not account for vptr
  memcpy(buffer.data() + currSize, objData, objSize - sizeof(void*)); 
  return objSize;
}


void SparseDR_glsl::InitDeviceData()
{
  std::vector<VkBuffer> memberVectorsWithDevAddr;
  std::vector<VkBuffer> memberVectors;
  std::vector<VkImage>  memberTextures;
  m_classDataBuffer = vk_utils::createBuffer(m_device, sizeof(m_uboData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | GetAdditionalFlagsForUBO() | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_classDataBuffer);
  
  // Pack all objects of 'AbstractObjectDR'
  auto& bufferV = m_abstractObjectPtrs_dataV;
  auto& sorted  = m_abstractObjectPtrs_sorted;
  auto& vtable  = m_abstractObjectPtrs_vtable;
  vtable.resize(m_abstractObjectPtrs.size());
  sorted.clear();
  bufferV.resize(16*4); // (m_abstractObjectPtrs.size()*sizeof(m_abstractObjectPtrs)); actual reserve may not be needed due to implementation don't have vectors. TODO: you may cvheck this explicitly in kslicer
  for(size_t arrId=0;arrId<sorted.size(); arrId++) {
    sorted[arrId].reserve(m_abstractObjectPtrs.size()*sizeof(AbstractObjectDR));
    sorted[arrId].resize(0);
  }
    
  std::unordered_map<uint32_t, uint32_t> objCount;

  for(size_t i=0;i<m_abstractObjectPtrs.size();i++) 
  {
    const auto tag = m_abstractObjectPtrs.at(i)->GetTag(); 
    PackObject_AbstractObjectDR(sorted[tag], m_abstractObjectPtrs.at(i));

    auto p = objCount.find(tag);
    if(p == objCount.end())
      p = objCount.insert(std::make_pair(tag,0)).first;

    vtable[i] = LiteMath::uint2(tag, uint32_t(p->second));
    p->second++;
  }

  const size_t buffReferenceAlign = 16; // from EXT_buffer_reference spec: "If the layout qualifier is not specified, it defaults to 16 bytes"
  size_t objDataBufferSize = 0;
  m_abstractObjectPtrs_obj_storage_offsets.reserve(sorted.size());
  for(auto it = sorted.begin(); it != sorted.end(); ++it)
  {
    m_abstractObjectPtrs_obj_storage_offsets[it->first] = objDataBufferSize;
    objDataBufferSize += vk_utils::getPaddedSize(it->second.size(), buffReferenceAlign);
  }

  m_vdata.m_abstractObjectPtrs_dataSBuffer = vk_utils::createBuffer(m_device, objDataBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
  m_vdata.m_abstractObjectPtrs_dataVBuffer = vk_utils::createBuffer(m_device, bufferV.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  m_vdata.m_abstractObjectPtrs_dataSOffset = 0;
  m_vdata.m_abstractObjectPtrs_dataVOffset = 0;
  memberVectorsWithDevAddr.push_back(m_vdata.m_abstractObjectPtrs_dataSBuffer);
  memberVectors.push_back(m_vdata.m_abstractObjectPtrs_dataVBuffer);
  all_references.resize(1); // need just single element to store all references
  m_vdata.all_referencesBuffer = vk_utils::createBuffer(m_device, all_references.capacity()*sizeof(AllBufferReferences), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.all_referencesBuffer);
  m_vdata.m_SdfSBSDataBuffer = vk_utils::createBuffer(m_device, m_SdfSBSData.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_SdfSBSDataBuffer);
  m_vdata.m_SdfSBSDataFBuffer = vk_utils::createBuffer(m_device, m_SdfSBSDataF.capacity()*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_SdfSBSDataFBuffer);
  m_vdata.m_SdfSBSHeadersBuffer = vk_utils::createBuffer(m_device, m_SdfSBSHeaders.capacity()*sizeof(SdfSBSHeader), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_SdfSBSHeadersBuffer);
  m_vdata.m_SdfSBSNodesBuffer = vk_utils::createBuffer(m_device, m_SdfSBSNodes.capacity()*sizeof(SdfSBSNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_SdfSBSNodesBuffer);
  m_vdata.m_SdfSBSRootsBuffer = vk_utils::createBuffer(m_device, m_SdfSBSRoots.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_SdfSBSRootsBuffer);
  m_vdata.m_abstractObjectPtrsBuffer = vk_utils::createBuffer(m_device, m_abstractObjectPtrs.capacity()*sizeof(AbstractObjectDR), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_abstractObjectPtrsBuffer);
  m_vdata.m_border_pixelsBuffer = vk_utils::createBuffer(m_device, m_border_pixels.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_border_pixelsBuffer);
  m_vdata.m_dLossTmpBuffer = vk_utils::createBuffer(m_device, m_dLossTmp.capacity()*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_dLossTmpBuffer);
  m_vdata.m_geomDataBuffer = vk_utils::createBuffer(m_device, m_geomData.capacity()*sizeof(GeomData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_geomDataBuffer);
  m_vdata.m_geomStartEndBuffer = vk_utils::createBuffer(m_device, m_geomStartEnd.capacity()*sizeof(uint2), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_geomStartEndBuffer);
  m_vdata.m_image_debugBuffer = vk_utils::createBuffer(m_device, m_image_debug.capacity()*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_image_debugBuffer);
  m_vdata.m_image_refBuffer = vk_utils::createBuffer(m_device, m_image_ref.capacity()*sizeof(float4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_image_refBuffer);
  m_vdata.m_image_resBuffer = vk_utils::createBuffer(m_device, m_image_res.capacity()*sizeof(float4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_image_resBuffer);
  m_vdata.m_instanceDataBuffer = vk_utils::createBuffer(m_device, m_instanceData.capacity()*sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_instanceDataBuffer);
  m_vdata.m_lightsBuffer = vk_utils::createBuffer(m_device, m_lights.capacity()*sizeof(Light), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_lightsBuffer);
  m_vdata.m_lossBuffer = vk_utils::createBuffer(m_device, m_loss.capacity()*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_lossBuffer);
  m_vdata.m_matIdOffsetsBuffer = vk_utils::createBuffer(m_device, m_matIdOffsets.capacity()*sizeof(uint2), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_matIdOffsetsBuffer);
  m_vdata.m_matIdbyPrimIdBuffer = vk_utils::createBuffer(m_device, m_matIdbyPrimId.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_matIdbyPrimIdBuffer);
  m_vdata.m_materialsBuffer = vk_utils::createBuffer(m_device, m_materials.capacity()*sizeof(MultiRendererMaterial), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_materialsBuffer);
  m_vdata.m_nodePairsBLASBuffer = vk_utils::createBuffer(m_device, m_nodePairsBLAS.capacity()*sizeof(BVHNodePair), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_nodePairsBLASBuffer);
  m_vdata.m_nodesTLASBuffer = vk_utils::createBuffer(m_device, m_nodesTLAS.capacity()*sizeof(BVHNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_nodesTLASBuffer);
  m_vdata.m_packedXYBuffer = vk_utils::createBuffer(m_device, m_packedXY.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_packedXYBuffer);
  m_vdata.m_primIdCountBuffer = vk_utils::createBuffer(m_device, m_primIdCount.capacity()*sizeof(unsigned int), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  memberVectors.push_back(m_vdata.m_primIdCountBuffer);
  
  m_vdata.m_texturesArrayTexture.resize(0);
  m_vdata.m_texturesArrayView.resize(0);
  m_vdata.m_texturesArraySampler.resize(0);
  m_vdata.m_texturesArrayTexture.reserve(64);
  m_vdata.m_texturesArrayView.reserve(64);
  m_vdata.m_texturesArraySampler.reserve(64);
  for(auto imageObj : m_textures)
  {
    auto tex = CreateTexture2D(imageObj->width(), imageObj->height(), VkFormat(imageObj->format()), VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    auto sam = CreateSampler(imageObj->sampler());
    m_vdata.m_texturesArrayTexture.push_back(tex);
    m_vdata.m_texturesArrayView.push_back(VK_NULL_HANDLE);
    m_vdata.m_texturesArraySampler.push_back(sam);
    memberTextures.push_back(tex);
  }


  AllocMemoryForMemberBuffersAndImages(memberVectors, memberTextures);
  if(memberVectorsWithDevAddr.size() != 0)
    AllocAndBind(memberVectorsWithDevAddr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
  {
    all_references[0].GeomDataSdfBrickDRAddress = vk_rt_utils::getBufferDeviceAddress(m_device, m_vdata.m_abstractObjectPtrs_dataSBuffer) + m_abstractObjectPtrs_obj_storage_offsets[AbstractObjectDR::TAG_SDF_BRICK];
  }
}



VkImage SparseDR_glsl::CreateTexture2D(const int a_width, const int a_height, VkFormat a_format, VkImageUsageFlags a_usage)
{
  VkImage result = VK_NULL_HANDLE;
  VkImageCreateInfo imgCreateInfo = {};
  imgCreateInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  imgCreateInfo.pNext         = nullptr;
  imgCreateInfo.flags         = 0; // not sure about this ...
  imgCreateInfo.imageType     = VK_IMAGE_TYPE_2D;
  imgCreateInfo.format        = a_format;
  imgCreateInfo.extent        = VkExtent3D{uint32_t(a_width), uint32_t(a_height), 1};
  imgCreateInfo.mipLevels     = 1;
  imgCreateInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
  imgCreateInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
  imgCreateInfo.usage         = a_usage;
  imgCreateInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
  imgCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  imgCreateInfo.arrayLayers   = 1;
  VK_CHECK_RESULT(vkCreateImage(m_device, &imgCreateInfo, nullptr, &result));
  return result;
}

VkSampler SparseDR_glsl::CreateSampler(const Sampler& a_sampler) // TODO: implement this function correctly
{
  VkSampler result = VK_NULL_HANDLE;
  VkSamplerCreateInfo samplerInfo = {};
  samplerInfo.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samplerInfo.pNext        = nullptr;
  samplerInfo.flags        = 0;
  samplerInfo.magFilter    = VkFilter(int(a_sampler.filter));
  samplerInfo.minFilter    = VkFilter(int(a_sampler.filter));
  samplerInfo.mipmapMode   = (samplerInfo.magFilter == VK_FILTER_LINEAR ) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  samplerInfo.addressModeU = VkSamplerAddressMode(int(a_sampler.addressU));
  samplerInfo.addressModeV = VkSamplerAddressMode(int(a_sampler.addressV));
  samplerInfo.addressModeW = VkSamplerAddressMode(int(a_sampler.addressW));
  samplerInfo.mipLodBias   = a_sampler.mipLODBias;
  samplerInfo.compareOp    = VK_COMPARE_OP_NEVER;
  samplerInfo.minLod           = a_sampler.minLOD;
  samplerInfo.maxLod           = a_sampler.maxLOD;
  samplerInfo.maxAnisotropy    = a_sampler.maxAnisotropy;
  samplerInfo.anisotropyEnable = (a_sampler.maxAnisotropy > 1) ? VK_TRUE : VK_FALSE;
  samplerInfo.borderColor      = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  samplerInfo.unnormalizedCoordinates = VK_FALSE;
  VK_CHECK_RESULT(vkCreateSampler(m_device, &samplerInfo, nullptr, &result));
  return result;
}

VkImageView SparseDR_glsl::CreateView(VkFormat a_format, VkImage a_image)
{
  VkImageView result = VK_NULL_HANDLE;
  VkImageViewCreateInfo createInfo{};
  createInfo.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  createInfo.image    = a_image;
  createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
  createInfo.format   = a_format;

  if(a_format == VK_FORMAT_R32_SFLOAT || a_format == VK_FORMAT_R8_UNORM  || a_format == VK_FORMAT_R8_SNORM ||
     a_format == VK_FORMAT_R16_SFLOAT || a_format == VK_FORMAT_R16_UNORM || a_format == VK_FORMAT_R16_SNORM)
  {
    createInfo.components.r = VK_COMPONENT_SWIZZLE_R;
    createInfo.components.g = VK_COMPONENT_SWIZZLE_R;
    createInfo.components.b = VK_COMPONENT_SWIZZLE_R;
    createInfo.components.a = VK_COMPONENT_SWIZZLE_R;
  }
  else
  {
    createInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    createInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    createInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    createInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
  }

  createInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
  createInfo.subresourceRange.baseMipLevel   = 0;
  createInfo.subresourceRange.levelCount     = 1;
  createInfo.subresourceRange.baseArrayLayer = 0;
  createInfo.subresourceRange.layerCount     = 1;

  VK_CHECK_RESULT(vkCreateImageView(m_device, &createInfo, nullptr, &result));
  return result;
}




void SparseDR_glsl::AssignBuffersToMemory(const std::vector<VkBuffer>& a_buffers, VkDeviceMemory a_mem)
{
  if(a_buffers.size() == 0 || a_mem == VK_NULL_HANDLE)
    return;

  std::vector<VkMemoryRequirements> memInfos(a_buffers.size());
  for(size_t i=0;i<memInfos.size();i++)
  {
    if(a_buffers[i] != VK_NULL_HANDLE)
      vkGetBufferMemoryRequirements(m_device, a_buffers[i], &memInfos[i]);
    else
    {
      memInfos[i] = memInfos[0];
      memInfos[i].size = 0;
    }
  }

  for(size_t i=1;i<memInfos.size();i++)
  {
    if(memInfos[i].memoryTypeBits != memInfos[0].memoryTypeBits)
    {
      std::cout << "[SparseDR_glsl::AssignBuffersToMemory]: error, input buffers has different 'memReq.memoryTypeBits'" << std::endl;
      return;
    }
  }

  auto offsets = vk_utils::calculateMemOffsets(memInfos);
  for (size_t i = 0; i < memInfos.size(); i++)
  {
    if(a_buffers[i] != VK_NULL_HANDLE)
      vkBindBufferMemory(m_device, a_buffers[i], a_mem, offsets[i]);
  }
}

SparseDR_glsl::MemLoc SparseDR_glsl::AllocAndBind(const std::vector<VkBuffer>& a_buffers, VkMemoryAllocateFlags a_flags)
{
  MemLoc currLoc;
  if(a_buffers.size() > 0)
  {
    currLoc.memObject = vk_utils::allocateAndBindWithPadding(m_device, m_physicalDevice, a_buffers, a_flags);
    currLoc.allocId   = m_allMems.size();
    m_allMems.push_back(currLoc);
  }
  return currLoc;
}

SparseDR_glsl::MemLoc SparseDR_glsl::AllocAndBind(const std::vector<VkImage>& a_images, VkMemoryAllocateFlags a_flags)
{
  MemLoc currLoc;
  if(a_images.size() > 0)
  {
    std::vector<VkMemoryRequirements> reqs(a_images.size());
    for(size_t i=0; i<reqs.size(); i++)
      vkGetImageMemoryRequirements(m_device, a_images[i], &reqs[i]);

    for(size_t i=0; i<reqs.size(); i++)
    {
      if(reqs[i].memoryTypeBits != reqs[0].memoryTypeBits)
      {
        std::cout << "SparseDR_glsl::AllocAndBind(textures): memoryTypeBits warning, need to split mem allocation (override me)" << std::endl;
        break;
      }
    }

    auto offsets  = vk_utils::calculateMemOffsets(reqs);
    auto memTotal = offsets[offsets.size() - 1];

    VkMemoryAllocateInfo allocateInfo = {};
    allocateInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.pNext           = nullptr;
    allocateInfo.allocationSize  = memTotal;
    allocateInfo.memoryTypeIndex = vk_utils::findMemoryType(reqs[0].memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m_physicalDevice);
    VK_CHECK_RESULT(vkAllocateMemory(m_device, &allocateInfo, NULL, &currLoc.memObject));

    for(size_t i=0;i<a_images.size();i++) {
      VK_CHECK_RESULT(vkBindImageMemory(m_device, a_images[i], currLoc.memObject, offsets[i]));
    }

    currLoc.allocId = m_allMems.size();
    m_allMems.push_back(currLoc);
  }
  return currLoc;
}

void SparseDR_glsl::FreeAllAllocations(std::vector<MemLoc>& a_memLoc)
{
  // in general you may check 'mem.allocId' for unique to be sure you dont free mem twice
  // for default implementation this is not needed
  for(auto mem : a_memLoc)
    vkFreeMemory(m_device, mem.memObject, nullptr);
  a_memLoc.resize(0);
}

void SparseDR_glsl::AllocMemoryForMemberBuffersAndImages(const std::vector<VkBuffer>& a_buffers, const std::vector<VkImage>& a_images)
{
  std::vector<VkMemoryRequirements> bufMemReqs(a_buffers.size()); // we must check that all buffers have same memoryTypeBits;
  for(size_t i = 0; i < a_buffers.size(); ++i)                    // if not, split to multiple allocations
  {
    if(a_buffers[i] != VK_NULL_HANDLE)
      vkGetBufferMemoryRequirements(m_device, a_buffers[i], &bufMemReqs[i]);
    else
    {
      bufMemReqs[i] = bufMemReqs[0];
      bufMemReqs[i].size = 0;
    }
  }

  bool needSplit = false;
  for(size_t i = 1; i < bufMemReqs.size(); ++i)
  {
    if(bufMemReqs[i].memoryTypeBits != bufMemReqs[0].memoryTypeBits)
    {
      needSplit = true;
      break;
    }
  }

  if(needSplit)
  {
    std::unordered_map<uint32_t, std::vector<uint32_t> > bufferSets;
    for(uint32_t j = 0; j < uint32_t(bufMemReqs.size()); ++j)
    {
      uint32_t key = uint32_t(bufMemReqs[j].memoryTypeBits);
      bufferSets[key].push_back(j);
    }

    for(const auto& buffGroup : bufferSets)
    {
      std::vector<VkBuffer> currGroup;
      for(auto id : buffGroup.second)
        currGroup.push_back(a_buffers[id]);
      AllocAndBind(currGroup);
    }
  }
  else
    AllocAndBind(a_buffers);

  std::vector<VkFormat>             formats;  formats.reserve(0);
  std::vector<VkImageView*>         views;    views.reserve(0);
  std::vector<VkImage>              textures; textures.reserve(0);
  VkMemoryRequirements memoryRequirements;

  for(size_t i=0;i< m_vdata.m_texturesArrayTexture.size(); i++)
  {
    formats.push_back (VkFormat(m_textures[i]->format()));
    views.push_back   (&m_vdata.m_texturesArrayView[i]);
    textures.push_back(m_vdata.m_texturesArrayTexture[i]);
  }

  AllocAndBind(textures);
  for(size_t i=0;i<textures.size();i++)
  {
    VkImageViewCreateInfo imageViewInfo = {};
    imageViewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    imageViewInfo.flags                           = 0;
    imageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    imageViewInfo.format                          = formats[i];
    if(imageViewInfo.format == VK_FORMAT_R32_SFLOAT || imageViewInfo.format == VK_FORMAT_R8_UNORM  || imageViewInfo.format == VK_FORMAT_R8_SNORM ||
       imageViewInfo.format == VK_FORMAT_R16_SFLOAT || imageViewInfo.format == VK_FORMAT_R16_UNORM || imageViewInfo.format == VK_FORMAT_R16_SNORM)
      imageViewInfo.components                    = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R }; 
    else
      imageViewInfo.components                    = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A };
    imageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    imageViewInfo.subresourceRange.baseMipLevel   = 0;
    imageViewInfo.subresourceRange.baseArrayLayer = 0;
    imageViewInfo.subresourceRange.layerCount     = 1;
    imageViewInfo.subresourceRange.levelCount     = 1;
    imageViewInfo.image                           = textures[i];     // The view will be based on the texture's image
    VK_CHECK_RESULT(vkCreateImageView(m_device, &imageViewInfo, nullptr, views[i]));
  }
}

VkPhysicalDeviceFeatures2 SparseDR_glsl::ListRequiredDeviceFeatures(std::vector<const char*>& deviceExtensions)
{
  static VkPhysicalDeviceFeatures2 features2 = {};
  features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext = nullptr;
  features2.features.shaderInt64   = false;
  features2.features.shaderFloat64 = false;
  features2.features.shaderInt16   = false;
  
  void** ppNext = &features2.pNext;
  static VkPhysicalDeviceBufferDeviceAddressFeaturesKHR bufferDeviceAddressFeatures = {};
  bufferDeviceAddressFeatures.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR;
  bufferDeviceAddressFeatures.bufferDeviceAddress = VK_TRUE;
  (*ppNext) = &bufferDeviceAddressFeatures; ppNext = &bufferDeviceAddressFeatures.pNext;
  deviceExtensions.push_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);

  static VkPhysicalDeviceDescriptorIndexingFeatures indexingFeatures = {};
  indexingFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
  indexingFeatures.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
  indexingFeatures.runtimeDescriptorArray                    = VK_TRUE;
  (*ppNext) = &indexingFeatures; ppNext = &indexingFeatures.pNext;
  deviceExtensions.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);

  return features2;
}

SparseDR_glsl::MegaKernelIsEnabled SparseDR_glsl::m_megaKernelFlags;

