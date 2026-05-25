#include "SparseDR_glsl.h"


void SparseDR_glsl::buffersToGPU(uint32_t dr_buffer_flags)
{
  if (dr_buffer_flags & DR_BUFFER_IMAGE_REF)
  {
    if(m_image_ref.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_image_refBuffer, 0, m_image_ref.data(), m_image_ref.size()*sizeof(float4) );
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_RES)
  {
    if(m_image_res.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_image_resBuffer, 0, m_image_res.data(), m_image_res.size()*sizeof(float4) );
  }
  if (dr_buffer_flags & DR_BUFFER_LOSS)
  {
    if(m_loss.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_lossBuffer, 0, m_loss.data(), m_loss.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_DLOSS_SUM)
  {
    // Not used on GPU
  }
  if (dr_buffer_flags & DR_BUFFER_DLOSS_TMP)
  {
    if(m_dLossTmp.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_dLossTmpBuffer, 0, m_dLossTmp.data(), m_dLossTmp.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_DEPTH)
  {
    // Not used on GPU
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_DEBUG)
  {
    if(m_image_debug.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_image_debugBuffer, 0, m_image_debug.data(), m_image_debug.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_DATA_F)
  {
    if(m_SdfSBSDataF.size() > 0)
      m_ctx.pCopyHelper->UpdateBuffer(m_vdata.m_SdfSBSDataFBuffer, 0, m_SdfSBSDataF.data(), m_SdfSBSDataF.size()*sizeof(float) );
  }
}

void SparseDR_glsl::buffersFromGPU(uint32_t dr_buffer_flags)
{
  if (dr_buffer_flags & DR_BUFFER_IMAGE_REF)
  {
    if(m_image_ref.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_image_refBuffer, 0, m_image_ref.data(), m_image_ref.size()*sizeof(float4) );
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_RES)
  {
    if(m_image_res.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_image_resBuffer, 0, m_image_res.data(), m_image_res.size()*sizeof(float4) );
  }
  if (dr_buffer_flags & DR_BUFFER_LOSS)
  {
    if(m_loss.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_lossBuffer, 0, m_loss.data(), m_loss.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_DLOSS_SUM)
  {
    // Not used on GPU
  }
  if (dr_buffer_flags & DR_BUFFER_DLOSS_TMP)
  {
    if(m_dLossTmp.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_dLossTmpBuffer, 0, m_dLossTmp.data(), m_dLossTmp.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_DEPTH)
  {
    // Not used on GPU
  }
  if (dr_buffer_flags & DR_BUFFER_IMAGE_DEBUG)
  {
    if(m_image_debug.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_image_debugBuffer, 0, m_image_debug.data(), m_image_debug.size()*sizeof(float) );
  }
  if (dr_buffer_flags & DR_BUFFER_DATA_F)
  {
    if(m_SdfSBSDataF.size() > 0)
      m_ctx.pCopyHelper->ReadBuffer(m_vdata.m_SdfSBSDataFBuffer, 0, m_SdfSBSDataF.data(), m_SdfSBSDataF.size()*sizeof(float) );
  }
}