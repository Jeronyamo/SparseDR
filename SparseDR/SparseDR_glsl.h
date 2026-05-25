#pragma once

#include <vector>
#include <memory>
#include <string>
#include <unordered_map>
#include <array>

#include "vk_pipeline.h"
#include "vk_buffers.h"
#include "vk_utils.h"
#include "vk_copy.h"
#include "vk_context.h"
#include "Image2d.h"
using LiteImage::Image2D;
using LiteImage::Sampler;
using namespace LiteMath;
#define SparseDR_MEGAKERNEL 1

#include "SparseDR.h"


/////////////////////////////////////////////////////////////////////////////////////////// UBO

#include "LiteMath.h"
#ifndef CUDA_MATH
using   LiteMath::uint;
typedef LiteMath::float4x4 mat4;
typedef LiteMath::float2   vec2;
typedef LiteMath::float3   vec3;
typedef LiteMath::float4   vec4;
typedef LiteMath::int2     ivec2;
typedef LiteMath::int3     ivec3;
typedef LiteMath::int4     ivec4;
typedef LiteMath::uint2    uvec2;
typedef LiteMath::uint3    uvec3;
typedef LiteMath::uint4    uvec4;
#else
//typedef float4x4 mat4;
typedef float2   vec2;
typedef float3   vec3;
typedef float4   vec4;
typedef int2     ivec2;
typedef int3     ivec3;
typedef int4     ivec4;
typedef uint2    uvec2;
typedef uint3    uvec3;
typedef uint4    uvec4;
#endif

struct SparseDR_glsl_UBO_Data
{
  mat4 m_proj;
  mat4 m_proj_inv;
  mat4 m_world_view;
  mat4 m_world_view_inv;
  vec4 m_bg_color;
  SparseDRPreset m_preset_dr;
  MultiRenderPreset m_preset;
  uint m_height;
  uint m_packedXY_height;
  uint m_packedXY_width;
  uint m_ray_flags;
  uint m_seed;
  uint m_width;
  uint all_references_capacity;
  uint all_references_size;
  uint m_SdfSBSDataF_capacity;
  uint m_SdfSBSDataF_size;
  uint m_SdfSBSData_capacity;
  uint m_SdfSBSData_size;
  uint m_SdfSBSHeaders_capacity;
  uint m_SdfSBSHeaders_size;
  uint m_SdfSBSNodes_capacity;
  uint m_SdfSBSNodes_size;
  uint m_SdfSBSRoots_capacity;
  uint m_SdfSBSRoots_size;
  uint m_abstractObjectPtrs_capacity;
  uint m_abstractObjectPtrs_size;
  uint m_border_pixels_capacity;
  uint m_border_pixels_size;
  uint m_dLossTmp_capacity;
  uint m_dLossTmp_size;
  uint m_geomData_capacity;
  uint m_geomData_size;
  uint m_geomStartEnd_capacity;
  uint m_geomStartEnd_size;
  uint m_image_debug_capacity;
  uint m_image_debug_size;
  uint m_image_ref_capacity;
  uint m_image_ref_size;
  uint m_image_res_capacity;
  uint m_image_res_size;
  uint m_instanceData_capacity;
  uint m_instanceData_size;
  uint m_lights_capacity;
  uint m_lights_size;
  uint m_loss_capacity;
  uint m_loss_size;
  uint m_matIdOffsets_capacity;
  uint m_matIdOffsets_size;
  uint m_matIdbyPrimId_capacity;
  uint m_matIdbyPrimId_size;
  uint m_materials_capacity;
  uint m_materials_size;
  uint m_nodePairsBLAS_capacity;
  uint m_nodePairsBLAS_size;
  uint m_nodesTLAS_capacity;
  uint m_nodesTLAS_size;
  uint m_packedXY_capacity;
  uint m_packedXY_size;
  uint m_primIdCount_capacity;
  uint m_primIdCount_size;
  uint m_textures_capacity;
  uint m_textures_size;
  uint dummy_last;
};
/////////////////////////////////////////////////////////////////////////////////////////// UBO
class SparseDR_glsl : public SparseDR
{
public:

  SparseDR_glsl(const char * a_buildName, const char * a_layoutName) : SparseDR(a_buildName, a_layoutName)
  {
  }
  virtual void InitVulkanObjects(VkDevice a_device, VkPhysicalDevice a_physicalDevice, size_t a_maxThreadsCount);

  virtual void SetVulkanContext(vk_utils::VulkanContext a_ctx) { m_ctx = a_ctx; }
  virtual void SetVulkanInOutFor_castRayBorderGrad(
    uint32_t dummyArgument = 0)
  {
    UpdateAllGeneratedDescriptorSets_castRayBorderGrad();
  }

  virtual void SetVulkanInOutFor_castRayBorderGradSVM(
    uint32_t dummyArgument = 0)
  {
    UpdateAllGeneratedDescriptorSets_castRayBorderGradSVM();
  }

  virtual void SetVulkanInOutFor_castRayGrad(
    uint32_t dummyArgument = 0)
  {
    UpdateAllGeneratedDescriptorSets_castRayGrad();
  }

  virtual void SetVulkanInOutFor_packXY(
    uint32_t dummyArgument = 0)
  {
    UpdateAllGeneratedDescriptorSets_packXY();
  }

  virtual void SetVulkanInOutFor_castRay(
    VkBuffer out_colorBuffer,
    size_t   out_colorOffset,
    uint32_t dummyArgument = 0)
  {
    castRay_local.out_colorBuffer = out_colorBuffer;
    castRay_local.out_colorOffset = out_colorOffset;
    UpdateAllGeneratedDescriptorSets_castRay();
  }

  virtual ~SparseDR_glsl();


virtual void InitDeviceData() ;
virtual void UpdateDeviceData(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyEngine)   {
    UpdateVectorMembers(a_pCopyEngine);
    UpdateTextureMembers(a_pCopyEngine);
    UpdatePlainMembers(a_pCopyEngine);
  }

  std::shared_ptr<vk_utils::ICopyEngine> m_pLastCopyHelper = nullptr;
  virtual void DeleteDeviceData();
  virtual void CommitDeviceData(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyHelper) // you have to define this virtual function in the original imput class
  {
    ReserveEmptyVectors();
    DeleteDeviceData();
    InitDeviceData();
    UpdateDeviceData(a_pCopyHelper);
    m_pLastCopyHelper = a_pCopyHelper;
    m_commitCount++;
  }
  void CommitDeviceData() override { CommitDeviceData(m_ctx.pCopyHelper); }
  void GetExecutionTime(const char* a_funcName, float a_out[4]) override;
  void UpdateMembersPlainData() override { UpdatePlainMembers(m_ctx.pCopyHelper); }
  void UpdateMembersVectorData() override { UpdateVectorMembers(m_ctx.pCopyHelper); }
  
  virtual void ReserveEmptyVectors();
  virtual void UpdatePlainMembers(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyEngine);
  virtual void UpdateVectorMembers(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyEngine);
  virtual void UpdateTextureMembers(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyEngine);
  virtual void ReadPlainMembers(std::shared_ptr<vk_utils::ICopyEngine> a_pCopyEngine);
  static VkPhysicalDeviceFeatures2 ListRequiredDeviceFeatures(std::vector<const char*>& deviceExtensions);

  virtual void castRayBorderGradCmd(VkCommandBuffer a_commandBuffer, uint32_t tidX);
  virtual void castRayBorderGradSVMCmd(VkCommandBuffer a_commandBuffer, uint32_t tidX);
  virtual void castRayGradCmd(VkCommandBuffer a_commandBuffer, uint32_t tidX);
  virtual void packXYCmd(VkCommandBuffer a_commandBuffer, uint32_t tidX, uint32_t tidY);
  virtual void castRayCmd(VkCommandBuffer a_commandBuffer, uint32_t tidX, float4* out_color);

  void castRayBorderGradBlock(uint32_t tidX, uint32_t a_numPasses) override;
  void castRayBorderGradSVMBlock(uint32_t tidX, uint32_t a_numPasses) override;
  void castRayGradBlock(uint32_t tidX, uint32_t a_numPasses) override;
  void packXYBlock(uint32_t tidX, uint32_t tidY, uint32_t a_numPasses) override;
  void castRayBlock(uint32_t tidX, float4* out_color, uint32_t a_numPasses) override;

  inline vk_utils::ExecTime GetcastRayBorderGradExecutionTime() const { return m_exTimecastRayBorderGrad; }
  inline vk_utils::ExecTime GetcastRayBorderGradSVMExecutionTime() const { return m_exTimecastRayBorderGradSVM; }
  inline vk_utils::ExecTime GetcastRayGradExecutionTime() const { return m_exTimecastRayGrad; }
  inline vk_utils::ExecTime GetpackXYExecutionTime() const { return m_exTimepackXY; }
  inline vk_utils::ExecTime GetcastRayExecutionTime() const { return m_exTimecastRay; }

  vk_utils::ExecTime m_exTimecastRayBorderGrad;
  vk_utils::ExecTime m_exTimecastRayBorderGradSVM;
  vk_utils::ExecTime m_exTimecastRayGrad;
  vk_utils::ExecTime m_exTimepackXY;
  vk_utils::ExecTime m_exTimecastRay;

  virtual void copyKernelFloatCmd(uint32_t length);
  virtual void matMulTransposeCmd(uint32_t A_offset, uint32_t B_offset, uint32_t C_offset, uint32_t A_col_len, uint32_t B_col_len, uint32_t A_row_len);

  virtual void castRayBorderGradMegaCmd(uint32_t tidX);
  virtual void castRayBorderGradSVMMegaCmd(uint32_t tidX);
  virtual void castRayGradMegaCmd(uint32_t tidX);
  virtual void packXYMegaCmd(uint32_t tidX, uint32_t tidY);
  virtual void castRayMegaCmd(uint32_t tidX, float4* out_color);

  struct MemLoc
  {
    VkDeviceMemory memObject = VK_NULL_HANDLE;
    size_t         memOffset = 0;
    size_t         allocId   = 0;
  };

  virtual MemLoc AllocAndBind(const std::vector<VkBuffer>& a_buffers, VkMemoryAllocateFlags a_flags = 0); ///< replace this function to apply custom allocator
  virtual MemLoc AllocAndBind(const std::vector<VkImage>& a_image,    VkMemoryAllocateFlags a_flags = 0);    ///< replace this function to apply custom allocator
  virtual void   FreeAllAllocations(std::vector<MemLoc>& a_memLoc);    ///< replace this function to apply custom allocator

  virtual void buffersToGPU  (uint32_t dr_buffer_flags) override;
  virtual void buffersFromGPU(uint32_t dr_buffer_flags) override;

protected:

  VkPhysicalDevice           m_physicalDevice = VK_NULL_HANDLE;
  VkDevice                   m_device         = VK_NULL_HANDLE;
  vk_utils::VulkanContext    m_ctx          = {};
  VkCommandBuffer            m_currCmdBuffer   = VK_NULL_HANDLE;
  uint32_t                   m_currThreadFlags = 0;
  std::vector<MemLoc>        m_allMems;
  VkPhysicalDeviceProperties m_devProps;
  size_t                     m_commitCount = 0;

  VkBufferMemoryBarrier BarrierForClearFlags(VkBuffer a_buffer);
  VkBufferMemoryBarrier BarrierForSingleBuffer(VkBuffer a_buffer);
  void BarriersForSeveralBuffers(VkBuffer* a_inBuffers, VkBufferMemoryBarrier* a_outBarriers, uint32_t a_buffersNum);

  virtual void InitHelpers();
  virtual void InitBuffers(size_t a_maxThreadsCount, bool a_tempBuffersOverlay = true);
  virtual void InitKernels(const char* a_filePath);
  virtual void AllocateAllDescriptorSets();

  virtual void UpdateAllGeneratedDescriptorSets_castRayBorderGrad();
  virtual void UpdateAllGeneratedDescriptorSets_castRayBorderGradSVM();
  virtual void UpdateAllGeneratedDescriptorSets_castRayGrad();
  virtual void UpdateAllGeneratedDescriptorSets_packXY();
  virtual void UpdateAllGeneratedDescriptorSets_castRay();

  virtual void AssignBuffersToMemory(const std::vector<VkBuffer>& a_buffers, VkDeviceMemory a_mem);

  virtual void AllocMemoryForMemberBuffersAndImages(const std::vector<VkBuffer>& a_buffers, const std::vector<VkImage>& a_image);
  virtual std::string AlterShaderPath(const char* in_shaderPath) { return std::string("SparseDR/") + std::string(in_shaderPath); }
  
  

  struct castRayBorderGrad_Data
  {
    bool needToClearOutput = true;
  } castRayBorderGrad_local;

  struct castRayBorderGradSVM_Data
  {
    bool needToClearOutput = true;
  } castRayBorderGradSVM_local;

  struct castRayGrad_Data
  {
    bool needToClearOutput = true;
  } castRayGrad_local;

  struct packXY_Data
  {
    bool needToClearOutput = true;
  } packXY_local;

  struct castRay_Data
  {
    VkBuffer out_colorBuffer = VK_NULL_HANDLE;
    size_t   out_colorOffset = 0;
    bool needToClearOutput = true;
  } castRay_local;



  struct MembersDataGPU
  {
    VkBuffer all_referencesBuffer = VK_NULL_HANDLE;
    size_t   all_referencesOffset = 0;
    VkBuffer m_SdfSBSDataBuffer = VK_NULL_HANDLE;
    size_t   m_SdfSBSDataOffset = 0;
    VkBuffer m_SdfSBSDataFBuffer = VK_NULL_HANDLE;
    size_t   m_SdfSBSDataFOffset = 0;
    VkBuffer m_SdfSBSHeadersBuffer = VK_NULL_HANDLE;
    size_t   m_SdfSBSHeadersOffset = 0;
    VkBuffer m_SdfSBSNodesBuffer = VK_NULL_HANDLE;
    size_t   m_SdfSBSNodesOffset = 0;
    VkBuffer m_SdfSBSRootsBuffer = VK_NULL_HANDLE;
    size_t   m_SdfSBSRootsOffset = 0;
    VkBuffer m_abstractObjectPtrsBuffer = VK_NULL_HANDLE;
    size_t   m_abstractObjectPtrsOffset = 0;
    VkBuffer m_abstractObjectPtrs_dataSBuffer = VK_NULL_HANDLE;
    size_t   m_abstractObjectPtrs_dataSOffset = 0;
    VkBuffer m_abstractObjectPtrs_dataVBuffer = VK_NULL_HANDLE;
    size_t   m_abstractObjectPtrs_dataVOffset = 0;
    VkBuffer m_border_pixelsBuffer = VK_NULL_HANDLE;
    size_t   m_border_pixelsOffset = 0;
    VkBuffer m_dLossTmpBuffer = VK_NULL_HANDLE;
    size_t   m_dLossTmpOffset = 0;
    VkBuffer m_geomDataBuffer = VK_NULL_HANDLE;
    size_t   m_geomDataOffset = 0;
    VkBuffer m_geomStartEndBuffer = VK_NULL_HANDLE;
    size_t   m_geomStartEndOffset = 0;
    VkBuffer m_image_debugBuffer = VK_NULL_HANDLE;
    size_t   m_image_debugOffset = 0;
    VkBuffer m_image_refBuffer = VK_NULL_HANDLE;
    size_t   m_image_refOffset = 0;
    VkBuffer m_image_resBuffer = VK_NULL_HANDLE;
    size_t   m_image_resOffset = 0;
    VkBuffer m_instanceDataBuffer = VK_NULL_HANDLE;
    size_t   m_instanceDataOffset = 0;
    VkBuffer m_lightsBuffer = VK_NULL_HANDLE;
    size_t   m_lightsOffset = 0;
    VkBuffer m_lossBuffer = VK_NULL_HANDLE;
    size_t   m_lossOffset = 0;
    VkBuffer m_matIdOffsetsBuffer = VK_NULL_HANDLE;
    size_t   m_matIdOffsetsOffset = 0;
    VkBuffer m_matIdbyPrimIdBuffer = VK_NULL_HANDLE;
    size_t   m_matIdbyPrimIdOffset = 0;
    VkBuffer m_materialsBuffer = VK_NULL_HANDLE;
    size_t   m_materialsOffset = 0;
    VkBuffer m_nodePairsBLASBuffer = VK_NULL_HANDLE;
    size_t   m_nodePairsBLASOffset = 0;
    VkBuffer m_nodesTLASBuffer = VK_NULL_HANDLE;
    size_t   m_nodesTLASOffset = 0;
    VkBuffer m_packedXYBuffer = VK_NULL_HANDLE;
    size_t   m_packedXYOffset = 0;
    VkBuffer m_primIdCountBuffer = VK_NULL_HANDLE;
    size_t   m_primIdCountOffset = 0;
    std::vector<VkImage>     m_texturesArrayTexture;
    std::vector<VkImageView> m_texturesArrayView   ;
    std::vector<VkSampler>   m_texturesArraySampler; ///<! samplers for texture arrays are always used
    size_t                   m_texturesArrayMaxSize; ///<! used when texture array size is not known after constructor of base class is finished
  } m_vdata;
  std::vector<LiteMath::uint2> m_abstractObjectPtrs_vtable;
  std::vector<uint8_t>         m_abstractObjectPtrs_dataV;
  std::unordered_map<uint32_t, std::vector<uint8_t> > m_abstractObjectPtrs_sorted;
  std::unordered_map<uint32_t, size_t>                m_abstractObjectPtrs_obj_storage_offsets;
  struct AllBufferReferences 
  {
    VkDeviceAddress GeomDataSdfBrickDRAddress;
  };
  std::vector<AllBufferReferences> all_references;


  VkImage     CreateTexture2D(const int a_width, const int a_height, VkFormat a_format, VkImageUsageFlags a_usage);
  VkSampler   CreateSampler(const Sampler& a_sampler);
  VkImageView CreateView(VkFormat a_format, VkImage a_image);
  struct TexAccessPair
  {
    TexAccessPair() : image(VK_NULL_HANDLE), access(0) {}
    TexAccessPair(VkImage a_image, VkAccessFlags a_access) : image(a_image), access(a_access) {}
    VkImage image;
    VkAccessFlags access;
  };
  void TrackTextureAccess(const std::vector<TexAccessPair>& a_pairs, std::unordered_map<uint64_t, VkAccessFlags>& a_currImageFlags);
  VkBufferMemoryBarrier BarrierForObjCounters(VkBuffer a_buffer);
  size_t m_maxThreadCount = 0;
  VkBuffer m_classDataBuffer = VK_NULL_HANDLE;

  VkPipelineLayout      castRayBorderGradMegaLayout   = VK_NULL_HANDLE;
  VkPipeline            castRayBorderGradMegaPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout castRayBorderGradMegaDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatecastRayBorderGradMegaDSLayout();
  virtual void InitKernel_castRayBorderGradMega(const char* a_filePath);
  VkPipelineLayout      castRayBorderGradSVMMegaLayout   = VK_NULL_HANDLE;
  VkPipeline            castRayBorderGradSVMMegaPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout castRayBorderGradSVMMegaDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatecastRayBorderGradSVMMegaDSLayout();
  virtual void InitKernel_castRayBorderGradSVMMega(const char* a_filePath);
  VkPipelineLayout      castRayGradMegaLayout   = VK_NULL_HANDLE;
  VkPipeline            castRayGradMegaPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout castRayGradMegaDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatecastRayGradMegaDSLayout();
  virtual void InitKernel_castRayGradMega(const char* a_filePath);
  VkPipelineLayout      packXYMegaLayout   = VK_NULL_HANDLE;
  VkPipeline            packXYMegaPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout packXYMegaDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatepackXYMegaDSLayout();
  virtual void InitKernel_packXYMega(const char* a_filePath);
  VkPipelineLayout      castRayMegaLayout   = VK_NULL_HANDLE;
  VkPipeline            castRayMegaPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout castRayMegaDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatecastRayMegaDSLayout();
  virtual void InitKernel_castRayMega(const char* a_filePath);
  VkPipelineCache m_pipelineCache = VK_NULL_HANDLE; // if pipeline cache not enabled, will be VK_NULL_HANDLE 
  virtual VkBufferUsageFlags GetAdditionalFlagsForUBO() const;
  virtual uint32_t           GetDefaultMaxTextures() const;

  VkPipelineLayout      copyKernelFloatLayout   = VK_NULL_HANDLE;
  VkPipeline            copyKernelFloatPipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout copyKernelFloatDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatecopyKernelFloatDSLayout();

  VkPipelineLayout      matMulTransposeLayout   = VK_NULL_HANDLE;
  VkPipeline            matMulTransposePipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout matMulTransposeDSLayout = VK_NULL_HANDLE;
  VkDescriptorSetLayout CreatematMulTransposeDSLayout();

  VkDescriptorPool m_dsPool = VK_NULL_HANDLE;
  VkDescriptorSet  m_allGeneratedDS[5];

  SparseDR_glsl_UBO_Data m_uboData;

  constexpr static uint32_t MEMCPY_BLOCK_SIZE = 256;
  constexpr static uint32_t REDUCTION_BLOCK_SIZE = 256;

  virtual void MakeComputePipelineAndLayout(const char* a_shaderPath, const char* a_mainName, const VkSpecializationInfo *a_specInfo, const VkDescriptorSetLayout a_dsLayout,
                                            VkPipelineLayout* pPipelineLayout, VkPipeline* pPipeline);
  virtual void MakeComputePipelineOnly(const char* a_shaderPath, const char* a_mainName, const VkSpecializationInfo *a_specInfo, const VkDescriptorSetLayout a_dsLayout, VkPipelineLayout pipelineLayout,
                                       VkPipeline* pPipeline);

  std::vector<VkPipelineLayout> m_allCreatedPipelineLayouts; ///<! remenber them here to delete later
  std::vector<VkPipeline>       m_allCreatedPipelines;       ///<! remenber them here to delete later
public:

  struct MegaKernelIsEnabled
  {
    bool enablecastRayBorderGradMega = true;
    bool enablecastRayBorderGradSVMMega = true;
    bool enablecastRayGradMega = true;
    bool enablepackXYMega = true;
    bool enablecastRayMega = true;
    bool dummy = 0;
  };

  static MegaKernelIsEnabled  m_megaKernelFlags;
  static MegaKernelIsEnabled& EnabledPipelines() { return m_megaKernelFlags; }
  uint32_t m_subgroupSize = 1; 
};


