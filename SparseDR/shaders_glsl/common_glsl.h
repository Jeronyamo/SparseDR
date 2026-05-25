/////////////////////////////////////////////////////////////////////
/////////////  Required  Shader Features ////////////////////////////
/////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////
/////////////////// include files ///////////////////////////////////
/////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////
/////////////////// declarations in class ///////////////////////////
/////////////////////////////////////////////////////////////////////
#ifndef uint32_t
#define uint32_t uint
#endif
#define FLT_MAX 1e37f
#define FLT_MIN -1e37f
#define FLT_EPSILON 1e-6f
#define DEG_TO_RAD  0.017453293f
#define unmasked
#define half  float16_t
#define half2 f16vec2
#define half3 f16vec3
#define half4 f16vec4
bool  isfinite(float x)            { return !isinf(x); }
float copysign(float mag, float s) { return abs(mag)*sign(s); }

struct complex
{
  float re, im;
};

complex make_complex(float re, float im) { 
  complex res;
  res.re = re;
  res.im = im;
  return res;
}

complex to_complex(float re)              { return make_complex(re, 0.0f);}
complex complex_add(complex a, complex b) { return make_complex(a.re + b.re, a.im + b.im); }
complex complex_sub(complex a, complex b) { return make_complex(a.re - b.re, a.im - b.im); }
complex complex_mul(complex a, complex b) { return make_complex(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
complex complex_div(complex a, complex b) {
  const float scale = 1 / (b.re * b.re + b.im * b.im);
  return make_complex(scale * (a.re * b.re + a.im * b.im), scale * (a.im * b.re - a.re * b.im));
}

complex real_add_complex(float value, complex z) { return complex_add(to_complex(value),z); }
complex real_sub_complex(float value, complex z) { return complex_sub(to_complex(value),z); }
complex real_mul_complex(float value, complex z) { return complex_mul(to_complex(value),z); }
complex real_div_complex(float value, complex z) { return complex_div(to_complex(value),z); }

complex complex_add_real(complex z, float value) { return complex_add(z, to_complex(value)); }
complex complex_sub_real(complex z, float value) { return complex_sub(z, to_complex(value)); }
complex complex_mul_real(complex z, float value) { return complex_mul(z, to_complex(value)); }
complex complex_div_real(complex z, float value) { return complex_div(z, to_complex(value)); }

float real(complex z) { return z.re;}
float imag(complex z) { return z.im; }
float complex_norm(complex z) { return z.re * z.re + z.im * z.im; }
float complex_abs(complex z) { return sqrt(complex_norm(z)); }
complex complex_sqrt(complex z) 
{
  float n = complex_abs(z);
  float t1 = sqrt(0.5f * (n + abs(z.re)));
  float t2 = 0.5f * z.im / t1;
  if (n == 0.0f)
    return to_complex(0.0f);
  if (z.re >= 0.0f)
    return make_complex(t1, t2);
  else
    return make_complex(abs(t2), copysign(t1, z.im));
}

#define GradBufferT float
const uint TYPE_MESH_TRIANGLE = 0;
const uint TYPE_SDF_GRID = 1;
const uint TYPE_SDF_FRAME_OCTREE = 3;
const uint TYPE_SDF_SVS = 5;
const uint TYPE_SDF_SBS = 6;
const uint TYPE_SDF_FRAME_OCTREE_TEX = 8;
const uint TYPE_SDF_MULTI_OCTREE = 9;
const uint TYPE_SDF_SBS_TEX = 10;
const uint TYPE_SDF_SBS_COL = 11;
const uint TYPE_CSG_TREE = 13;
const uint TYPE_CSG_ANIM_TREE = 14;
const uint TYPE_CSG_OP_TREE = 13;
const uint TYPE_CSG_OP_TREE_ANIM = 14;
const uint TYPE_GRAPHICS_PRIM = 17;
const uint TYPE_COCTREE_V3 = 20;
const uint TYPE_OPENVDB_GRID = 23;
const uint TYPE_CSGDNF = 24;
const uint TYPE_SDF_DAG = 25;
const uint TYPE_SCOM2 = 26;
const uint TYPE_DENSITY_GRID = 27;
const uint TYPE_COLOR_DENSITY_GRID = 28;
const uint TYPE_SPARSE_VOXEL_OCTREE = 29;
const uint TYPE_UNDEFINED = 255;
const uint SH_TYPE = 24;
const uint GEOM_ID_MASK = 0x00FFFFFFu;
const uint DEVICE_CPU = 0;
const uint DEVICE_GPU = 1;
const uint DEVICE_GPU_COMP = 2;
const uint DEVICE_GPU_RQ = 3;
const uint AS_TYPE_COMMON = 0;
const uint SDF_OCTREE_NODE_INTERSECT_ST = 0;
const uint SDF_OCTREE_NODE_INTERSECT_ANALYTIC = 1;
const uint SDF_OCTREE_NODE_INTERSECT_NEWTON = 2;
const uint SDF_OCTREE_NODE_INTERSECT_BBOX = 3;
const uint SDF_OCTREE_NODE_INTERSECT_IT = 4;
const uint MULTI_RENDER_MODE_MASK = 0;
const uint MULTI_RENDER_MODE_LAMBERT_NO_TEX = 1;
const uint MULTI_RENDER_MODE_DEPTH = 2;
const uint MULTI_RENDER_MODE_LINEAR_DEPTH = 3;
const uint MULTI_RENDER_MODE_INVERSE_LINEAR_DEPTH = 4;
const uint MULTI_RENDER_MODE_PRIMITIVE = 5;
const uint MULTI_RENDER_MODE_TYPE = 6;
const uint MULTI_RENDER_MODE_GEOM = 7;
const uint MULTI_RENDER_MODE_NORMAL = 8;
const uint MULTI_RENDER_MODE_BARYCENTRIC = 9;
const uint MULTI_RENDER_MODE_ST_ITERATIONS = 10;
const uint MULTI_RENDER_MODE_PBR_NO_TEX = 11;
const uint MULTI_RENDER_MODE_PHONG_NO_TEX = 12;
const uint MULTI_RENDER_MODE_OUTLINE_PRIM = 13;
const uint MULTI_RENDER_MODE_OUTLINE_BORDER = 14;
const uint MULTI_RENDER_MODE_TEX_COORDS = 15;
const uint MULTI_RENDER_MODE_DIFFUSE = 16;
const uint MULTI_RENDER_MODE_LAMBERT = 17;
const uint MULTI_RENDER_MODE_PHONG = 18;
const uint MULTI_RENDER_MODE_HSV_DEPTH = 19;
const uint MULTI_RENDER_MODE_LOD = 20;
const uint MULTI_RENDER_MODE_PBR = 21;
const uint MULTI_RENDER_MODE_MATERIAL = 22;
const uint MULTI_RENDER_MODE_CHANNEL = 23;
const uint MULTI_RENDER_MODE_MO_VOXEL_COUNT = 24;
const uint MULTI_RENDER_MODE_MO_FLAGS = 25;
const uint MULTI_RENDER_MODE_INTERSECTION_COUNT = 26;
const uint MULTI_RENDER_MODE_CHANNEL_LAMBERT = 27;
const uint NORMAL_MODE_GEOMETRY = 0;
const uint NORMAL_MODE_VERTEX = 1;
const uint NORMAL_MODE_SDF_SMOOTHED = 2;
const uint RAY_GEN_MODE_REGULAR = 0;
const uint RAY_GEN_MODE_RANDOM = 1;
const uint RAY_GEN_MODE_HAMMERSLEY = 2;
const uint INTERPOLATION_MODE_TRILINEAR = 0;
const uint INTERPOLATION_MODE_TRICUBIC = 1;
const uint REPRESENTATION_MODE_SURFACE = 0;
const uint REPRESENTATION_MODE_VOLUME = 1;
const uint CHANNEL_RENDER_MODE_DIRECT = 0;
const uint CHANNEL_RENDER_MODE_NORMALIZED = 1;
const uint CHANNEL_RENDER_MODE_PALETTE = 2;
const uint CHANNEL_RENDER_MODE_CTF = 3;
const uint CHANNEL_RENDER_MODE_AS_RGB_COLOR = 4;
const uint CHANNEL_RENDER_MODE_AS_NORMAL = 5;
struct MultiRenderPreset
{
  uint render_mode;        //enum MultiRenderMode
  uint sdf_node_intersect; //enum SdfNodeIntersect
  uint normal_mode;        //enum NormalMode
  uint ray_gen_mode;       //enum RayGenMode
  uint interpolation_mode; //enum InterpolationMode
  uint representation_mode;//enum RepresentationMode

  uint spp;                //samples per pixel
  uint fixed_lod;          //0 or 1, use fixed level of detail or dynamic (based on distance)
  float level_of_detail;       //level of detail that you get on an object 1 meter away from you. It is inverted (worst LOD is 0!)
  float compact_sdf_eps;       //larger epsilon for intersection with compact SDFs, needed to prevent some visual artifacts
  float LOD_distance;          //distance at which original geometry is switched to LOD

  //used only when render_mode == MULTI_RENDER_MODE_CHANNEL
  uint channel_render_mode;//enum ChannelRenderMode
  uint channel_id;
  uint component_id;
  uint CTF_id;
};
const uint HIGHLIGHT_MODE_NONE = 0;
const uint HIGHLIGHT_MODE_PRIMITIVE = 1;
const uint HIGHLIGHT_MODE_GEOMETRY = 2;
const uint HIGHLIGHT_MODE_INSTANCE = 3;
struct HighlightPreset
{
  uint mode;   //enum HighlightMode
  uint prim_id;
  uint geom_id;
  uint inst_id;
};
const uint INVALID_INDEX = 0xFFFFFFFF;
const uint SBS_NODE_PROCESS = 1u<<31;
const uint MAX_PD_COUNT_DIST = 8;
const uint MAX_PD_COUNT_COLOR = 8;
struct PDColor
{
  uint index;
  float value;
};
struct PDDist
{
  vec3 dDiffuse;
  uint index;
  vec3 dNorm;
  float dDist;
};
struct PDFinalColor
{
  vec3 dFinalColor;
  uint index;
};
struct CRT_HitDR
{
  float    t;         ///< intersection distance from ray origin to object
  uint primId;
  uint instId;
  uint geomId;    ///< use 4 most significant bits for geometry type; thay are zero for triangles
  vec3   color;
  float    sdf;       //used only for missed_hit in RayDiffPayload, but we need padding here anyway
  vec3   normal;
  uint check_vox_border;
};
struct RayDiffPayload
{
  CRT_HitDR missed_hit;
  CRT_HitDR missed_hit_candidate;
  uint  missed_indices[8];
  float     missed_dSDF_dtheta[8];

#ifdef DEBUG_PAYLOAD_STORE_SDF
  std::vector<float> sdf_i;
#endif

  PDColor dDiffuse_dSc[MAX_PD_COUNT_COLOR]; //8 color points, PDs for diffuse (PDs for R,G,B are the same)
  PDDist  dDiffuseNormal_dSd[MAX_PD_COUNT_DIST]; //up to 64 distance points, PDs for diffuse and normal
};
const uint DR_LOSS_FUNCTION_MSE = 0;
const uint DR_LOSS_FUNCTION_MAE = 1;
const uint DR_RAYCASTING_MASK_OFF = 0;
const uint DR_RAYCASTING_MASK_ON = 1;
const uint DR_DEBUG_RENDER_MODE_NONE = 0;
const uint DR_DEBUG_RENDER_MODE_PRIMITIVE = 1;
const uint DR_DEBUG_RENDER_MODE_BORDER_INTEGRAL = 2;
const uint DR_DEBUG_RENDER_MODE_BORDER_DETECTION = 3;
const uint DR_DEBUG_RENDER_MODE_BORDER_FOUND = 4;
const uint DR_DEBUG_RENDER_MODE_AREA_INTEGRAL = 5;
const uint DR_DEBUG_RENDER_MODE_DEPTH_STAT = 6;
const uint DR_DEBUG_RENDER_MODE_DEPTH_DIFF = 7;
const uint DR_DEBUG_RENDER_MODE_BRICK_BORDER = 8;
const uint DR_DIFF_MODE_DEFAULT = 0;
const uint DR_DIFF_MODE_FINITE_DIFF = 1;
const uint DR_RECONSTRUCTION_FLAG_COLOR = 1 << 0;
const uint DR_RECONSTRUCTION_FLAG_GEOMETRY = 1 << 1;
const uint DR_INPUT_TYPE_COLOR = 0;
const uint DR_INPUT_TYPE_LINEAR_DEPTH = 1;
const uint DR_RAY_FLAG_NO_DIFF = 0;
const uint DR_RAY_FLAG_DDIFFUSE_DCOLOR = 1 << 0;
const uint DR_RAY_FLAG_DDIFFUSE_DPOS = 1 << 1;
const uint DR_RAY_FLAG_DNORM_DPOS = 1 << 2;
const uint DR_RAY_FLAG_BORDER = 1 << 3;
const uint DR_RAY_FLAG_DDIST_DPOS = 1 << 4;
const uint DR_BORDER_SAMPLING_RANDOM = 0;
const uint DR_BORDER_SAMPLING_SVM = 1;
const uint DR_REG_FUNC_NONE = 0;
const uint DR_REG_FUNC_LAPLACE_DENSE = 1;
const uint DR_REG_FUNC_LAPLACE_SPARSE = 2;
const uint DEBUG_PROGRESS_NONE = 1000;
const uint DEBUG_PROGRESS_RAW = 1001;
const uint DR_SCENE_SPHERE = 0;
const uint DR_SCENE_TWO_SPHERES = 1;
const uint DR_SCENE_TORUS = 2;
const uint DR_SCENE_BOX = 3;
const uint DR_REDISTANCING_TYPE_NONE = 0;
const uint DR_REDISTANCING_TYPE_DENSE = 1;
const uint DR_REDISTANCING_TYPE_SPARSE = 2;
const uint DR_REDISTANCING_TYPE_SPARSE_ACCEL = 3;
const uint DR_BUFFER_IMAGE_REF = 1 << 0;
const uint DR_BUFFER_IMAGE_RES = 1 << 1;
const uint DR_BUFFER_LOSS = 1 << 2;
const uint DR_BUFFER_DLOSS_SUM = 1 << 3;
const uint DR_BUFFER_DLOSS_TMP = 1 << 4;
const uint DR_BUFFER_IMAGE_DEPTH = 1 << 5;
const uint DR_BUFFER_IMAGE_DEBUG = 1 << 6;
const uint DR_BUFFER_DATA_F = 1 << 7;
struct SparseDRPreset
{
  //main settings, altering the behavior of the renderer
  uint dr_loss_function;        //enum DRLossFunction
  uint dr_render_mode;          //enum DRRenderMode
  uint dr_diff_mode;            //enum DRDiffMode
  uint dr_reconstruction_flags; //enum DRReconstructionFlag
  uint dr_input_type;           //enum DRInputType
  uint dr_border_sampling;      //enum DRBorderSampling
  uint dr_raycasting_mask;      //enum DRRayCastingMask
  uint dr_ray_gen_mode;         //enum RayGenMode
  uint dr_sdf_node_intersect;   //enum SdfNodeIntersect

  // main parameters
  uint spp;
  uint render_width;   // if 0, reference image width is used
  uint render_height;  // if 0, reference image width is used

  // border integral estimator parameters
  uint border_spp;
  float border_relax_eps;
  float border_integral_mult; //multiplier of border integral, it should be 1 in theory, but making it smaller apparently improves quality

  //optimization parameters (Adam optimizer)
  float opt_lr;
  float opt_beta_1;
  float opt_beta_2;
  float opt_eps;
  uint opt_iterations;
  uint image_batch_size;

  //regualrization settings and parameters
  uint reg_function; //enum DRRegFunction
  float reg_lambda;
  float reg_power;

  //redistancing settings and parameters
  uint redistancing_type; //enum DRRedistancingType

  //raycasting settings and parameters
  uint dr_raycasting_thickness;

  //debug settings
  uint debug_print;                //wether to print loss and ETA during optimization or not
  uint debug_print_interval;   //how often to print

  uint debug_progress_images;  //render mode to progress images,either DEBUG_PROGRESS_NONE, DEBUG_PROGRESS_RAW or any MultiRenderMode
  uint debug_progress_interval;//how often to save progress images
  uint debug_mega_image_pixel_size;
  uint debug_mega_image_view_id;

  uint debug_render_mode;      //enum DRDebugRenderMode
  float finite_diff_delta;         //for DR_DIFF_MODE_FINITE_DIFF
  float finite_diff_brightness;    //brightness of difference debug image

  uint debug_forced_border;    //disable border detection, force border integral estimation in every pixel

  //very heavy and specific debug modes. You probably shouldn't use them on a regular scene
  uint debug_pd_images;
  float debug_pd_brightness; //how bright the PD debug images should be

  uint debug_border_samples;
  uint debug_border_samples_mega_image;
  uint debug_border_save_normals;
};
struct Plane
{
  vec3 normal;
  uint is_active;
  vec3 pos;
  uint _pad;
};
const uint NONE = 0x00000000;
const uint BUILD_LOW = 0x00000001;
const uint BUILD_MEDIUM = 0x00000002;
const uint BUILD_HIGH = 0x00000004;
const uint BUILD_REFIT = 0x00000008;
const uint MOTION_BLUR = 0x00000010;
const uint BUILD_SKIP = 0x00000020;
const uint BUILD_OPTIONS_MAX_ENUM = 0x7FFFFFFF;
struct CRT_Hit 
{
  float    t;         ///< intersection distance from ray origin to object
  uint primId; 
  uint instId;
  uint geomId;    ///< use 4 most significant bits for geometry type; thay are zero for triangles 
  float    coords[4]; ///< custom intersection data; for triangles coords[0] and coords[1] stores baricentric coords (u,v)
};
const uint CRT_GEOM_MASK_AABB_BIT = 0x80000000;
const uint CRT_GEOM_MASK_AABB_BIT_RM = 0x7fffffff;
struct CRT_LeafInfo 
{
  uint aabbId; ///<! id of aabb/box  inside BLAS
  uint primId; ///<! id of primitive inside BLAS
  uint instId; ///<! instance id
  uint geomId; ///<! end-to-end index of custom geometry processerd with AABB
  uint rayxId; ///<! unique ray id (x coord on image)
  uint rayyId; ///<! unique ray id (y coord on image)
};
const uint LIGHT_TYPE_DIRECT = 0;
const uint LIGHT_TYPE_POINT = 1;
const uint LIGHT_TYPE_AMBIENT = 2;
const uint MULTI_RENDER_MATERIAL_TYPE_COLORED = 0;
const uint MULTI_RENDER_MATERIAL_TYPE_TEXTURED = 1;
const uint DEFAULT_MATERIAL = 0u;
const uint DEFAULT_TEXTURE = 0u;
const uint MULTI_RENDER_MAX_TEXTURES = 256;
const uint PACK_XY_BLOCK_SIZE = 8;
const uint HAS_NO_CHANNELS = 0xFFFFFFFF;
struct MultiRendererMaterial
{
  uint type;
  uint texId; // valid if type == MULTI_RENDER_MATERIAL_TYPE_TEXTURED 
  float metallic;
  float roughness;
  vec4 base_color; // valid if type == MULTI_RENDER_MATERIAL_TYPE_COLORED
};
struct HydraSceneProperties
{
  uint num_primitives;
};
const uint CHANNEL_DATA_TYPE_INT = 0;
const uint CHANNEL_DATA_TYPE_FLOAT = 1;
const uint CHANNEL_DATA_TYPE_FP8 = 2;
const uint CHANNEL_TYPE_VERTEX = 0;
const uint CHANNEL_TYPE_FACE = 1;
struct ChannelRenderInfo
{
  uint components;// number of components in the channel
  uint offset;    // offset in vector where the actual data for channel is stored
  uint type;      // enum ChannelType
  uint data_type; // enum ChannelDataType
  float min_val;
  float max_val;
};
struct ColorTranferFunctionInfo
{
  uint sample_points_offset;
  uint sample_points_count;
  uint sample_steps;
};
struct Light
{
  vec3 space; // position or direction
  uint type;// enum LightType
  vec3 color; // intensity included
  uint _pad;
};
const uint INVALID_IDX = 1u<<31u;
struct OTStackElement
{
  uint nodeId;
  uint info;
  uvec2 p_size;
};
struct ExtStackElement
{
  uint linksOff;
  uint info;
  uint transform;
  uvec2 p_size;
};
const uint SBS_IN_SIDE_X_NEG = 0u;
const uint SBS_IN_SIDE_X_POS = 1u;
const uint SBS_IN_SIDE_Y_NEG = 2u;
const uint SBS_IN_SIDE_Y_POS = 3u;
const uint SBS_IN_SIDE_Z_NEG = 4u;
const uint SBS_IN_SIDE_Z_POS = 5u;
const uint SDF_SBS_NODE_LAYOUT_UNDEFINED = 0 << 24u;
const uint SDF_SBS_NODE_LAYOUT_DX = 1 << 24u;
const uint SDF_SBS_NODE_LAYOUT_DX_UV16 = 2 << 24u;
const uint SDF_SBS_NODE_LAYOUT_DX_RGB8 = 3 << 24u;
const uint SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F = 4 << 24u;
const uint SDF_SBS_NODE_LAYOUT_ID32F_IRGB32F_IN = 5 << 24u;
const uint SDF_SBS_NODE_LAYOUT_MASK = 0xFF000000;
struct SdfFrameOctreeNode
{
  float values[8];
  uint offset; // offset for children (they are stored together). 0 offset means it's a leaf  
};
struct SdfSVSNode
{
  uint pos_xy; //position of voxel in it's LOD
  uint pos_z_lod_size; //size of it's LOD, (i.e. 2^LOD)
  uint values[2]; //compressed distance values, 1 byte per value
};
struct SdfSBSNode
{
  uint pos_xy; //position of start voxel of the block in it's LOD
  uint pos_z_lod_size; //size of it's LOD, (i.e. 2^LOD)
  uint data_offset; //offset in data vector for block with distance values, offset is in uint, not bytes 
  uint _pad;
};
struct SdfSBSHeader
{
  uint brick_size;      //number of voxels in each brick, 1 to 16
  uint brick_pad;       //how many additional voxels are stored on the borders, 0 is default, 1 is required for tricubic filtration
  uint bytes_per_value; //1, 2 or 4 bytes per value is allowed
  uint aux_data;        //SdfSBSNodeLayout
};
struct SdfFrameOctreeTexNode
{
  float tex_coords[16];
  float values[8];
  uint offset; // offset for children (they are stored together). 0 offset means it's a leaf  
  uint material_id;
};
const uint LEAF_NORMAL = 0xFFFFFFFF;
const uint LEAF_EMPTY = 0xFFFFFFFD;
const uint ESCAPE_ROOT = 0xFFFFFFFE;
struct BVHNode 
  {
    vec3 boxMin;
    uint   leftOffset; //!< please note that when LEAF_BIT (0x80000000) is set in leftOffset, this node is a leaf
    vec3 boxMax;
    uint   escapeIndex;
  };
struct BVHNodePair
  { 
    BVHNode left;
    BVHNode right;
  };
struct BoxHit
{
  uint id;
  float tHit;
};
const int LBVH_MAXHITS = 32;
const int STACK_SIZE = 80;
const uint START_MASK = 0x0FFFFFFF;
const uint END_MASK = 0xF0000000;
const uint SIZE_MASK = 0x70000000;
const uint LEAF_BIT = 0x80000000;
const uint EMPTY_NODE = 0x7FFFFFFF;
struct GeomData
{
  vec4 boxMin;
  vec4 boxMax;

  uint bvhOffset;
  uint type; // enum GeomType
  uvec2 offset;

  uint hasChannels;
  uint _pad[3];
};
struct InstanceData
{
  vec4 boxMin;
  vec4 boxMax;
  uint geomId;
  uint _pad[7];
  mat4 transform;
  mat4 transformInv;
  mat4 transformInvTransposed; //for normals
};
const uint GRAPH_PRIM_POINT = 0u;
const uint GRAPH_PRIM_LINE = 1u;
const uint GRAPH_PRIM_LINE_SEGMENT = 2u;
const uint GRAPH_PRIM_LINE_SEGMENT_DIR = 3u;
const uint GRAPH_PRIM_BOX = 4u;
const uint GRAPH_PRIM_POINT_COLOR = 5u;
const uint GRAPH_PRIM_LINE_COLOR = 6u;
const uint GRAPH_PRIM_LINE_SEGMENT_COLOR = 7u;
const uint GRAPH_PRIM_LINE_SEGMENT_DIR_COLOR = 8u;
const uint GRAPH_PRIM_BOX_COLOR = 9u;
struct GraphicsPrimHeader
{
    vec3 color; // used when prim_type isn't GRAPH_PRIM_*_COLOR
    uint prim_type; // enum GraphicsPrimType
};
struct CSGDNF
{
  int lol;
};
const uint MULTI_OCTREE_FLAG_SURFACE = 1;
struct SdfMultiOctreeNode
{
  uint data_offset;    // offset in data vector for all distance values, offset is in uint, not bytes 
  uint children_offset;// offset for children (they are stored together). 0 offset means it's a leaf
  uint voxel_count;    // number of voxels in this node, 0 mean it does not contain surface
  uint flags;          // enum SdfMultiOctreeFlags
};
const uint COCTREE_NODE_PACK_MODE_DEFAULT = 0;
const uint COCTREE_NODE_PACK_MODE_SIM_COMP_FULL = 1;
const uint COCTREE_NODE_PACK_MODE_SIM_COMP_SMALL = 2;
const uint COCTREE_LEAF_TYPE_NOT_A_LEAF = 0;
const uint COCTREE_LEAF_TYPE_GRID = 1;
const uint COCTREE_LEAF_TYPE_BIT_PACK = 2;
const uint COCTREE_LEAF_TYPE_SLICES = 3;
const uint COCTREE_LEAF_TYPE_BITS = 2;
const uint COCTREE_LEAF_TYPE_MASK = 0x3;
const uint COCTREE_LOD_LEAF_TYPE_SHIFT = 30;
const uint COCTREE_MAX_CHILD_INFO_SIZE = 2;
const uint COCTREE_USE_BEST_LEAF_TYPE = 1000;
struct COctreeV3Header
{
  uint brick_size;      //number of voxels in each brick, 1 to 16
  uint brick_pad;       //how many additional voxels are stored on the borders, 0 is default, 1 is for tricubic filtration or normals smoothing
  uint bits_per_value;  //6, 8, 10, 16, 32 bits per value is allowed
  uint uv_size;         //0 if COctreeV3 is not textured, 1 for default (16 for u and v) and 2 for more precision (32 for u and v, not supported)
  uint sim_compression; //0 or 1, indicates if similarity compression is used
  uint lods;            //0 or 1
  
  uint default_leaf_type; //enum COctreeLeafType
  uint fallback_leaf_type;//enum COctreeLeafType
  
  uint node_pack_mode;  
  // precomputed values for non-leaf nodes, fully determined by node_pack_mode
  uint uints_per_child_info;
  uint idx_mask;
  uint idx_sh;
  uint trans_off;
  uint rot_mask;
  uint add_mask;
};
const uint SCOM2_CHILD_EMPTY = 0;
const uint SCOM2_CHILD_LEAF_VOLUME = 1;
const uint SCOM2_CHILD_LEAF_SURFACE = 3;
const uint SCOM2_CHILD_NODE = 2;
const uint SCOM2_CHILD_TYPE_BITS = 2;
const uint SCOM2_CHILD_TYPE_MASK = (1 << SCOM2_CHILD_TYPE_BITS) - 1;
const uint SCOM2_MAGIC_NUMBER = 0xffffdefa;
const uint SCOM2_VERSION = 4;
struct SCom2Header
{
  uint brick_size;      // values brick size    (default = 1, i.e. 2x2x2 values)
  uint v_size;          // brick_size + 2*brick_pad + 1
  uint bits_per_value;
  uint values_per_uint;
  uint value_mask;
  uint bitmask_len;     // bitmask length in uints
  uint dimension;

  uint child_rot_shift;
  uint child_rot_mask;
  uint child_add_shift;
  uint child_add_mask;
  uint child_offset_mask;
  uint child_offset_off;
  uint node_offset_mask;
  uint uints_per_link;
  uint unique_brick_prefix;
  uint unique_brick_offset_mask;

  uint children_types_shift;
  uint children_types_mask;
  uint base_reference_shift;
  uint children_active_bits_shift;
  uint children_active_bits_mask;
  uint references_offset;
  uint reference_bits;
  uint reference_mask;
  uint references_per_uint;
  uint links_offset;
  uint max_surface_count;
  uint max_surface_count_per_leaf;

  uint bricks_step;
  uint bricks_arr_offset;
  uint nodes_arr_offset;
  uint root_node_off;

  uint has_channels;
  uint has_surfaces;
  uint has_multi_nodes;

  int tex_id_off;
  int mat_id_off;
  int all_float_tex_id_off;
  int all_int_mat_id_off;

  float max_val;
  uint max_depth;

  float user_params[7];

  //to allow further extensions without breaking binary compatibility
  uint _pad0;
  uint _pad1;
  uint _pad2;
  uint _pad3;
  uint _pad4;
};
struct SdfDAGDataEdge
{
  uint data_offset; // offset in distances vector
  uint rotation_id;
  uint type_id;     // SdfMultiOctreeFlags
  float    add;
};
struct SdfDAGChildEdge
{
  uint child_offset; // offset in nodes vector
  uint rotation_id;
};
struct SdfDAGNode
{
  uint children_edges_offset; // offset in vector of children edges, 0 offset means it's a leaf
  uint data_edges_offset;     // offset in vector of data edges, 0 offset means it has no surface
  SdfDAGChildEdge channels_edge;  // offset+rotation for channels (offset in num_components*component_size steps).
  uint voxel_count_flags;     // low 16 bits are number of voxels in this node, 0 mean it does not contain surface, 
                                  // high 16 bits are flags (SdfMultiOctreeFlags)
  uint _pad;
};
struct SdfDAGHeader
{
  uint brick_size;      // values brick size    (default = 1, i.e. 2x2x2 values)
  uint brick_pad;       // values brick padding (default = 0)
  uint node_grid_size;  // node grid size       (default = 2, i.e. 2x2x2 children, octree)
  uint dim;             // dimentionality of the DAG, 2 for quadtree, 3 for octree (default), 4 for ???-tree

  uint transform_subgroup; // enum class TransformSubgroup
  float user_params[7];        // some place to store user-defined params for specific types of DAGs, e.g. scene_extent for Radiance Fields

  int tex_id_off;
  int mat_id_off;
  int all_float_tex_id_off;
  int all_int_mat_id_off;
};
struct NodeHeadUnpacked
{
  uint base_type;
  uint children_types;
  uint base_links_end;
  uint children_active;
};
const uint TAG_TRIANGLE = 1;
const uint TAG_COCTREE_BRICKED = 2;
const uint TAG_SDF_NODE = 8;
const uint TAG_GRAPHICS_PRIM = 9;
const uint TAG_SDF_GRID = 11;
const uint TAG_OPENVDB_GRID = 14;
const uint TAG_SDF_OCTREE = 15;
const uint TAG_CSGDNF = 16;
const uint TAG_SDF_DAG = 18;
const uint TAG_SCOM2 = 19;
const uint ROT_COUNT = 48;
struct RedistElemInfo
{
  ivec4  pos3_val_index;
  uvec4 n_min;
  uvec4 n_max;
};
const uint palette_size = 20;
const uint m_palette[20] = {
    0xffe6194b, 0xff3cb44b, 0xffffe119, 0xff0082c8,
    0xfff58231, 0xff911eb4, 0xff46f0f0, 0xfff032e6,
    0xffd2f53c, 0xfffabebe, 0xff008080, 0xffe6beff,
    0xffaa6e28, 0xfffffac8, 0xff800000, 0xffaaffc3,
    0xff808000, 0xffffd8b1, 0xff000080, 0xff808080
  };
const uint m_lod_palette[20] = {
    0xff000000, 0xff000040, 0xff000080, 0xff0000c0,
    0xff0040ff, 0xff0080ff, 0xff00c0ff, 0xff00ffff,
    0xff00ffc0, 0xff00ff80, 0xff00ff40, 0xff00ff00,
    0xff00c000, 0xff008000, 0xff004000, 0xff000000,
    0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000,
  };
const float z_near = 0.1;
const float z_far = 10;
const uint INSIDE = 0;
const uint LEFT = 1;
const uint RIGHT = 2;
const uint BOTTOM = 4;
const uint TOP = 8;
const uint xmin = 0;
const uint xmax = 1;
const uint ymin = 0;
const uint ymax = 1;

#define M_PI          3.14159265358979323846f
#define M_TWOPI       6.28318530717958647692f
#define INV_PI        0.31830988618379067154f
#define INV_TWOPI     0.15915494309189533577f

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

/////////////////////////////////////////////////////////////////////
/////////////////// local functions /////////////////////////////////
/////////////////////////////////////////////////////////////////////

mat4 make_float4x4_from_cols(vec4 a, vec4 b, vec4 c, vec4 d) { return mat4(a, b, c, d); } // swaped rows/cols logic between LiteMath <=> GLSL
mat4 make_float4x4_from_rows(vec4 a, vec4 b, vec4 c, vec4 d)                              // swaped rows/cols logic between LiteMath <=> GLSL
{
  return mat4(
      a.x, b.x, c.x, d.x,
      a.y, b.y, c.y, d.y,
      a.z, b.z, c.z, d.z,
      a.w, b.w, c.w, d.w
  );
}

mat4 translate4x4(vec3 delta)
{
  return mat4(vec4(1.0, 0.0, 0.0, 0.0),
              vec4(0.0, 1.0, 0.0, 0.0),
              vec4(0.0, 0.0, 1.0, 0.0),
              vec4(delta, 1.0));
}

mat4 rotate4x4X(float phi)
{
  return mat4(vec4(1.0f, 0.0f,  0.0f,           0.0f),
              vec4(0.0f, +cos(phi),  +sin(phi), 0.0f),
              vec4(0.0f, -sin(phi),  +cos(phi), 0.0f),
              vec4(0.0f, 0.0f,       0.0f,      1.0f));
}

mat4 rotate4x4Y(float phi)
{
  return mat4(vec4(+cos(phi), 0.0f, -sin(phi), 0.0f),
              vec4(0.0f,      1.0f, 0.0f,      0.0f),
              vec4(+sin(phi), 0.0f, +cos(phi), 0.0f),
              vec4(0.0f,      0.0f, 0.0f,      1.0f));
}

mat4 rotate4x4Z(float phi)
{
  return mat4(vec4(+cos(phi), sin(phi), 0.0f, 0.0f),
              vec4(-sin(phi), cos(phi), 0.0f, 0.0f),
              vec4(0.0f,      0.0f,     1.0f, 0.0f),
              vec4(0.0f,      0.0f,     0.0f, 1.0f));
}

mat3 rotate3x3X(float phi)
{
  return mat3(vec3(1.0f, 0.0f, 0.0f),
              vec3(0.0f, +cos(phi),  +sin(phi)),
              vec3(0.0f, -sin(phi),  +cos(phi)));
}

mat3 rotate3x3Y(float phi)
{
  return mat3(vec3(+cos(phi), 0.0f, -sin(phi)),
              vec3(0.0f,      1.0f, 0.0f     ),
              vec3(+sin(phi), 0.0f, +cos(phi)));
}

mat3 rotate3x3Z(float phi)
{
  return mat3(vec3(+cos(phi), sin(phi), 0.0f),
              vec3(-sin(phi), cos(phi), 0.0f),
              vec3(0.0f,      0.0f,     1.0f));
}

mat4 inverse4x4(mat4 m)     { return inverse(m); }
vec3 mul4x3(mat4 m, vec3 v) { return (m*vec4(v, 1.0f)).xyz; }
vec3 mul3x3(mat4 m, vec3 v) { return (m*vec4(v, 0.0f)).xyz; }

mat3 make_vec3x3(vec3 a, vec3 b, vec3 c) { // different way than mat3(a,b,c)
  return mat3(a.x, b.x, c.x,
              a.y, b.y, c.y,
              a.z, b.z, c.z);
}

void set_row2f(inout mat2 m, int col, vec2 value) { m[0][col] = value.x; m[1][col] = value.y; }
void set_row3f(inout mat3 m, int col, vec3 value) { m[0][col] = value.x; m[1][col] = value.y; m[2][col] = value.z; }
void set_row4f(inout mat4 m, int col, vec4 value) { m[0][col] = value.x; m[1][col] = value.y; m[2][col] = value.z; m[3][col] = value.w; }

vec4 cross3(vec4 a, vec4 b) { return vec4(cross(a.xyz, b.xyz), 1.0f); }

struct Box4f 
{ 
  vec4 boxMin; 
  vec4 boxMax;
};  

#define KGEN_FLAG_RETURN            1
#define KGEN_FLAG_BREAK             2
#define KGEN_FLAG_DONT_SET_EXIT     4
#define KGEN_FLAG_SET_EXIT_NEGATIVE 8
#define KGEN_REDUCTION_LAST_STEP    16
#define IMAGE2D_H 
#define MAXFLOAT FLT_MAX
#define SPARSEDR_WARN "["SPARSEDR_COL_YSPARSE_DR_LOC" Warn"SPARSEDR_COL_0"] "SPARSEDR_WHERE" :: "SPARSEDR_WHAT"\n"
#define SPARSEDR_ERR "["SPARSEDR_COL_RSPARSE_DR_LOC" Err"SPARSEDR_COL_0"] "SPARSEDR_WHERE" :: "SPARSEDR_WHAT"\n"
#define SPARSEDR_COL_B "\33[38;5;12m"
#define SPARSEDR_COL_G "\33[38;5;10m"
#define SPARSEDR_INFO "["SPARSEDR_COL_CSPARSE_DR_LOC" Info"SPARSEDR_COL_0"] "SPARSEDR_WHERE" :: "SPARSEDR_WHAT"\n"
#define SPARSEDR_COL_0 "\33[0m"
#define SPARSEDR_COL_C "\33[38;5;14m"
#define SPARSE_DR_LOC "SparseDR"
#define SPARSEDR_COL_R "\33[38;5;9m"
#define SPARSEDR_COL_Y "\33[38;5;11m"

float compute_dP(vec3 o, float m0, float m1, float m2, float m3, vec3 d3, float t, float dk0, float dk1, float dk2, float dk3, float dk4, float dk5, float dk6, float dk7) ;
mat3 normalizeGrad(vec3 v) ;
void evalDistTrilinearDTheta(inout float dsdf_dtheta[8], vec3 dp) ;
mat3 evalDistTrilinearDdp(const float values[8], vec3 dp) ;
vec3 evalColorTrilinear(const vec3 values[8], vec3 dp) ;
void evalDistTrilinearDValues(const float values[8], vec3 dp, inout float out_mat[24]) ;
mat3 evalColorTrilinearDdp(const vec3 values[8], vec3 dp) ;
float tricubic_spline(float p0, float p1, float p2, float p3, float x) ;
uint EXTRACT_COUNT(uint a_leftOffset) ;
uint SBS_v_to_i(float i, float j, float k, uint v_size, uint pad) ;
vec2 RayBoxIntersection2(vec3 rayOrigin, vec3 rayDirInv, vec3 boxMin, vec3 boxMax) ;
float radicalInverse(uint bits) ;
uint EXTRACT_START(uint a_leftOffset) ;
vec3 SafeInverse(vec3 d) ;
float step(float edge0, float edge1, float x) ;
vec2 pcg2d(uint i, uint n) ;
float absToLinearDepth(float z) ;
vec3 mymul4x3(mat4 m, vec3 v) ;
vec2 hammersley2d(uint i, uint n) ;
vec2 regular2d(uint i, uint n_sqrt) ;
uint ComputeOutCode(vec2 p) ;
bool isLeafOrNotIntersect(uint flags) ;
bool notLeafAndIntersect(uint flags) ;
bool isLeafAndIntersect(uint flags) ;
vec3 matmul3x3(mat4 m, vec3 v) ;
vec3 matmul4x3(mat4 m, vec3 v) ;
uint SuperBlockIndex2DOpt(uint tidX, uint tidY, uint a_width) ;
vec3 EyeRayDirNormalized(float x, float y, mat4 a_mViewProjInv) ;
void transform_ray3f(mat4 a_mWorldViewInv, inout vec3 ray_pos, inout vec3 ray_dir) ;
vec2 raySampler(uint ray_gen_mode, uint i, uint n, uint n_sqrt) ;
vec4 CohenSutherlandLineClip(vec2 p0, vec2 p1) ;

float compute_dP(vec3 o, float m0, float m1, float m2, float m3, vec3 d3, float t, float dk0, float dk1, float dk2, float dk3, float dk4, float dk5, float dk6, float dk7) {
    float dm3 = dk5 * o.z  - dk1;
    float dm4 = dk6 * o.z  - dk2;
    float dm5 = dk7 * o.z  - dk3;

    float dc0 = (dk4*o.z - dk0) + o.x*dm3 + o.y*dm4 + m0*dm5;
    float dc1 = d3.x*dm3 + d3.y*dm4 + m2*dm5 + d3.z*(dk4 + dk5*o.x + dk6*o.y + dk7*m0);
    float dc2 = m1*dm5 + d3.z*(dk5*d3.x + dk6*d3.y + dk7*m2);
    float dc3 = dk7 * m1 * d3.z;

    return dc0 + dc1*t + dc2*t*t + dc3*t*t*t;
}

mat3 normalizeGrad(vec3 v) {
  vec3 n = v/sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
  float a = dot(v, v);
  float b = 1.0/(a*sqrt(a));

  vec3 dx_dv = b*vec3(v.y*v.y + v.z*v.z,-v.x*v.y,-v.x*v.z);
  vec3 dy_dv = b*vec3(-v.x*v.y,v.x*v.x + v.z*v.z,-v.y*v.z);
  vec3 dz_dv = b*vec3(-v.x*v.z,-v.y*v.z,v.x*v.x + v.y*v.y);

  return mat3(dx_dv, dy_dv, dz_dv);
}

void evalDistTrilinearDTheta(inout float dsdf_dtheta[8], vec3 dp) {
  dsdf_dtheta[0] = (1-dp.x)*(1-dp.y)*(1-dp.z);
  dsdf_dtheta[1] = (1-dp.x)*(1-dp.y)*(  dp.z);
  dsdf_dtheta[2] = (1-dp.x)*(  dp.y)*(1-dp.z);
  dsdf_dtheta[3] = (1-dp.x)*(  dp.y)*(  dp.z);
  dsdf_dtheta[4] = (  dp.x)*(1-dp.y)*(1-dp.z);
  dsdf_dtheta[5] = (  dp.x)*(1-dp.y)*(  dp.z);
  dsdf_dtheta[6] = (  dp.x)*(  dp.y)*(1-dp.z);
  dsdf_dtheta[7] = (  dp.x)*(  dp.y)*(  dp.z);
}

mat3 evalDistTrilinearDdp(const float values[8], vec3 dp) {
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

  return mat3(vec3(ddist_dxdx,ddist_dydx,ddist_dzdx), vec3(ddist_dxdy,ddist_dydy,ddist_dzdy), vec3(ddist_dxdz,ddist_dydz,ddist_dzdz));
}

vec3 evalColorTrilinear(const vec3 values[8], vec3 dp) {
  return (1-dp.x)*(1-dp.y)*(1-dp.z)*values[0] +
         (1-dp.x)*(1-dp.y)*(  dp.z)*values[1] +
         (1-dp.x)*(  dp.y)*(1-dp.z)*values[2] +
         (1-dp.x)*(  dp.y)*(  dp.z)*values[3] +
         (  dp.x)*(1-dp.y)*(1-dp.z)*values[4] +
         (  dp.x)*(1-dp.y)*(  dp.z)*values[5] +
         (  dp.x)*(  dp.y)*(1-dp.z)*values[6] +
         (  dp.x)*(  dp.y)*(  dp.z)*values[7];
}

void evalDistTrilinearDValues(const float values[8], vec3 dp, inout float out_mat[24]) {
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

mat3 evalColorTrilinearDdp(const vec3 values[8], vec3 dp) {
  vec3 dcolor_dx = -(1-dp.y)*(1-dp.z)*values[0] +
                     -(1-dp.y)*(  dp.z)*values[1] +
                     -(  dp.y)*(1-dp.z)*values[2] +
                     -(  dp.y)*(  dp.z)*values[3] +
                      (1-dp.y)*(1-dp.z)*values[4] +
                      (1-dp.y)*(  dp.z)*values[5] +
                      (  dp.y)*(1-dp.z)*values[6] +
                      (  dp.y)*(  dp.z)*values[7];

  vec3 dcolor_dy = -(1-dp.x)*(1-dp.z)*values[0] +
                     -(1-dp.x)*(  dp.z)*values[1] +
                      (1-dp.x)*(1-dp.z)*values[2] +
                      (1-dp.x)*(  dp.z)*values[3] +
                     -(  dp.x)*(1-dp.z)*values[4] +
                     -(  dp.x)*(  dp.z)*values[5] +
                      (  dp.x)*(1-dp.z)*values[6] +
                      (  dp.x)*(  dp.z)*values[7];

  vec3 dcolor_dz = -(1-dp.x)*(1-dp.y)*values[0] +
                      (1-dp.x)*(1-dp.y)*values[1] +
                     -(1-dp.x)*(  dp.y)*values[2] +
                      (1-dp.x)*(  dp.y)*values[3] +
                     -(  dp.x)*(1-dp.y)*values[4] +
                      (  dp.x)*(1-dp.y)*values[5] +
                     -(  dp.x)*(  dp.y)*values[6] +
                      (  dp.x)*(  dp.y)*values[7];

  return mat3(dcolor_dx, dcolor_dy, dcolor_dz);
}

float tricubic_spline(float p0, float p1, float p2, float p3, float x) {
  return p1 + 0.5f * x * (p2 - p0 + x * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 + x * (3.0f * (p1 - p2) + p3 - p0)));
}

uint EXTRACT_COUNT(uint a_leftOffset) { return (a_leftOffset & SIZE_MASK) >> 28; }

uint SBS_v_to_i(float i, float j, float k, uint v_size, uint pad) {
  return (uint(i)+pad)*v_size*v_size + (uint(j)+pad)*v_size + (uint(k)+pad);
}

vec2 RayBoxIntersection2(vec3 rayOrigin, vec3 rayDirInv, vec3 boxMin, vec3 boxMax) {
  const float lo  = rayDirInv.x * (boxMin.x - rayOrigin.x);
  const float hi  = rayDirInv.x * (boxMax.x - rayOrigin.x);
  const float lo1 = rayDirInv.y * (boxMin.y - rayOrigin.y);
  const float hi1 = rayDirInv.y * (boxMax.y - rayOrigin.y);
  const float lo2 = rayDirInv.z * (boxMin.z - rayOrigin.z);
  const float hi2 = rayDirInv.z * (boxMax.z - rayOrigin.z);

  const float tmin = max(min(lo, hi), min(lo1, hi1));
  const float tmax = min(max(lo, hi), max(lo1, hi1));

  return vec2(max(tmin, min(lo2, hi2)),min(tmax, max(lo2, hi2)));
}

float radicalInverse(uint bits) {
  bits =  (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.32830643653869629e-10f; // / 0x100000000
}

uint EXTRACT_START(uint a_leftOffset) { return  a_leftOffset & START_MASK; }

vec3 SafeInverse(vec3 d) {
  const float ooeps = 1.0e-36f; // Avoid div by zero.
  vec3 res;
  res.x = 1.0f / (abs(d.x) > ooeps ? d.x : abs(ooeps)*sign(d.x));
  res.y = 1.0f / (abs(d.y) > ooeps ? d.y : abs(ooeps)*sign(d.y));
  res.z = 1.0f / (abs(d.z) > ooeps ? d.z : abs(ooeps)*sign(d.z));
  return res;
}

float step(float edge0, float edge1, float x) {
  float t = clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
  return t;
}

vec2 pcg2d(uint i, uint n) {
  uvec2 v = uvec2(i,n) * 1664525u + 1013904223u;

  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v.x = v.x ^ (v.x >> 16u);
  v.y = v.y ^ (v.y >> 16u);

  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v.x = v.x ^ (v.x >> 16u);
  v.y = v.y ^ (v.y >> 16u);

  return vec2(v) * 2.32830643653869629e-10f;
}

float absToLinearDepth(float z) { return (z - z_near) / (z_far - z_near); }

vec3 mymul4x3(mat4 m, vec3 v) {
  return (m*vec4(v, 1.0f)).xyz;
}

vec2 hammersley2d(uint i, uint n) {
  return vec2(float(i) / float(n),radicalInverse(i));
}

vec2 regular2d(uint i, uint n_sqrt) {
  return (vec2(i / n_sqrt,i % n_sqrt) + 0.5f) / float(n_sqrt);
}

uint ComputeOutCode(vec2 p) {
  const uint INSIDE = 0;
  const uint LEFT = 1;
  const uint RIGHT = 2;
  const uint BOTTOM = 4;
  const uint TOP = 8;
  const uint xmin = 0;
  const uint xmax = 1;
  const uint ymin = 0;
  const uint ymax = 1;

  uint code = INSIDE; // initialised as being inside of clip window

  if (p.x < float(xmin)) // to the left of clip window
    code |= LEFT;
  else if (p.x > float(xmax)) // to the right of clip window
    code |= RIGHT;
  if (p.y < float(ymin)) // below the clip window
    code |= BOTTOM;
  else if (p.y > float(ymax)) // above the clip window
    code |= TOP;

  return code;
}

bool isLeafOrNotIntersect(uint flags) { return (flags & LEAF_BIT) !=0 || (flags & 0x1) == 0; }

bool notLeafAndIntersect(uint flags) { return (flags != (LEAF_BIT | 0x1)); }

bool isLeafAndIntersect(uint flags) { return (flags == (LEAF_BIT | 0x1 )); }

vec3 matmul3x3(mat4 m, vec3 v) { 
  return (m*vec4(v, 0.0f)).xyz;
}

vec3 matmul4x3(mat4 m, vec3 v) {
  return (m*vec4(v, 1.0f)).xyz;
}

uint SuperBlockIndex2DOpt(uint tidX, uint tidY, uint a_width) {
  const uint inBlockIdX = tidX & 0x00000003; // 4x4 blocks
  const uint inBlockIdY = tidY & 0x00000003; // 4x4 blocks
  const uint localIndex = inBlockIdY*4 + inBlockIdX;
  const uint wBlocks = a_width >> 2;
  const uint blockX = tidX    >> 2;
  const uint blockY = tidY    >> 2;

  const uint inHBlockIdX = blockX & 0x00000001; // 2x2 SuperBlocks
  const uint inHBlockIdY = blockY & 0x00000001; // 2x2 SuperBlocks
  const uint localIndexH = inHBlockIdY*2 + inHBlockIdX;
  const uint wBlocksH = wBlocks >> 1;
  const uint blockHX = blockX  >> 1;
  const uint blockHY = blockY  >> 1;

  return (blockHX + blockHY*wBlocksH)*64 + localIndexH*16 + localIndex;
}

vec3 EyeRayDirNormalized(float x, float y, mat4 a_mViewProjInv) {
  vec4 pos = vec4(2.0f*x - 1.0f,-2.0f*y + 1.0f,1.0f,1.0f);
  pos = a_mViewProjInv * pos;
  pos /= pos.w;
  return normalize(pos.xyz);
}

void transform_ray3f(mat4 a_mWorldViewInv, inout vec3 ray_pos, inout vec3 ray_dir) {
  vec3 pos = mymul4x3(a_mWorldViewInv, (ray_pos));
  vec3 pos2 = mymul4x3(a_mWorldViewInv, ((ray_pos) + 100.0f*(ray_dir)));

  vec3 diff = pos2 - pos;

  (ray_pos)  = pos;
  (ray_dir)  = normalize(diff);
}

vec2 raySampler(uint ray_gen_mode, uint i, uint n, uint n_sqrt) {
  switch (ray_gen_mode) {
    case RAY_GEN_MODE_REGULAR:
      return    regular2d(i, n_sqrt);
    case RAY_GEN_MODE_RANDOM:
      return        pcg2d(i, n);
    case RAY_GEN_MODE_HAMMERSLEY:
      return hammersley2d(i, n);
  }
  return vec2(0.f);
}

vec4 CohenSutherlandLineClip(vec2 p0, vec2 p1) {
  const uint INSIDE = 0;
  const uint LEFT = 1;
  const uint RIGHT = 2;
  const uint BOTTOM = 4;
  const uint TOP = 8;
  const uint xmin = 0;
  const uint xmax = 1;
  const uint ymin = 0;
  const uint ymax = 1;

  // compute outcodes for P0, P1, and whatever point lies outside the clip rectangle
  uint outcode0 = ComputeOutCode(p0);
  uint outcode1 = ComputeOutCode(p1);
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
      uint outcodeOut = outcode1 > outcode0 ? outcode1 : outcode0;

      // Now find the intersection point;
      // use formulas:
      //   slope = (y1 - y0) / (x1 - x0)
      //   x = x0 + (1 / slope) * (ym - y0), where ym is ymin or ymax
      //   y = y0 + slope * (xm - x0), where xm is xmin or xmax
      // No need to worry about divide-by-zero because, in each case, the
      // outcode bit being tested guarantees the denominator is non-zero
      if ((outcodeOut & TOP) != 0)
      { // point is above the clip window
        x = p0.x + (p1.x - p0.x) * (float(ymax) - p0.y) / (p1.y - p0.y);
        y = float(ymax);
      }
      else if ((outcodeOut & BOTTOM) != 0)
      { // point is below the clip window
        x = p0.x + (p1.x - p0.x) * (float(ymin) - p0.y) / (p1.y - p0.y);
        y = float(ymin);
      }
      else if ((outcodeOut & RIGHT) != 0)
      { // point is to the right of clip window
        y = p0.y + (p1.y - p0.y) * (float(xmax) - p0.x) / (p1.x - p0.x);
        x = float(xmax);
      }
      else if ((outcodeOut & LEFT) != 0)
      { // point is to the left of clip window
        y = p0.y + (p1.y - p0.y) * (float(xmin) - p0.x) / (p1.x - p0.x);
        x = float(xmin);
      }

      // Now we move outside point to intersection point to clip
      // and get ready for next pass.
      if (outcodeOut == outcode0)
      {
        p0 = vec2(x,y);
        outcode0 = ComputeOutCode(p0);
      }
      else
      {
        p1 = vec2(x,y);
        outcode1 = ComputeOutCode(p1);
      }
    }
  }
  if (!accept)
  {
    p0 = vec2(-1);
    p1 = vec2(-1);
  }
  return vec4(p0.x,p0.y,p1.x,p1.y);
}

uint fakeOffset(uint x, uint y, uint pitch) { return y*pitch + x; }  // RTV pattern, for 2D threading


