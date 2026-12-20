//! Compute on the GPU (Adreno) through Vulkan: device setup, buffers and
//! compute kernels (`--features vulkan`; IMPLEMENTATION.md L.3).
//!
//! The pieces, in the order a run needs them:
//!
//! - [`Gpu`]: the Vulkan instance, the physical device (the GPU), a logical
//!   device with one compute queue, and a command pool.
//! - [`Buffer`]: GPU memory the CPU can also see. Phone GPUs share the
//!   phone's RAM with the CPU (unified memory), so a buffer is one
//!   allocation, mapped into our address space for its whole life: no
//!   copies between "host" and "device" memory.
//! - [`Kernel`]: one compute shader (SPIR-V, compiled from `shaders/*.comp`
//!   by `build.rs`), with its storage-buffer bindings and push constants.
//! - [`Gpu::run`]: records `reps` dispatches of a kernel into a command
//!   buffer with timestamps around them, submits, waits, and returns the GPU
//!   time the dispatches took.
//!
//! Every Vulkan call is `unsafe` (raw handles, lifetimes the API cannot
//! check); the types here own their handles and free them in `Drop`.

use crate::quant::{self, BlockQ4_0};
use crate::weight::Weight;
use ash::vk;
use std::ffi::CStr;

/// The SPIR-V of `shaders/NAME.comp`, compiled by `build.rs`.
#[macro_export]
macro_rules! spirv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

/// The SPIR-V of `shaders/read.comp` and `shaders/copy.comp`, for the
/// bandwidth benchmark: `spirv!` expands `env!("OUT_DIR")` in the crate that
/// calls it, and only this crate has a build script that defines it.
pub fn bandwidth_spirv() -> (&'static [u8], &'static [u8]) {
    (include_bytes!(concat!(env!("OUT_DIR"), "/read.spv")), include_bytes!(concat!(env!("OUT_DIR"), "/copy.spv")))
}

pub type Result<T> = std::result::Result<T, String>;

/// Descriptor sets the pool behind [`Kernel::bind`] holds (and eight times as
/// many buffer descriptors).
const MAX_SETS: u32 = 4096;

fn desc_type(texel: &[usize], binding: usize) -> vk::DescriptorType {
    if texel.contains(&binding) { vk::DescriptorType::UNIFORM_TEXEL_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER }
}

fn vkr(what: &str) -> impl FnOnce(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e}")
}

/// What the device says about itself (the parts that matter for compute).
#[derive(Debug, Clone)]
pub struct Info {
    pub name: String,
    pub api_version: (u32, u32, u32),
    pub driver_version: u32,
    /// PCI vendor id (0x8086 Intel, 0x5143 Qualcomm).
    pub vendor_id: u32,
    /// Invocations that run in lockstep (a "wave"); 64 or 128 on Adreno.
    pub subgroup_size: u32,
    /// The subgroup size every pipeline asks for, on devices that may
    /// otherwise pick fewer than 32 lanes for a shader (Intel compiles
    /// compute shaders for 8, 16 or 32 lanes as it sees fit). The shaders
    /// assume 32-lane groups stay inside one subgroup. None elsewhere
    /// (Adreno: 64 or 128, never fewer than 32).
    pub required_subgroup_size: Option<u32>,
    /// Which subgroup operations shaders may use (arithmetic, clustered, …).
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    pub max_workgroup_invocations: u32,
    pub max_storage_buffer_range: u32,
    /// Texels a texel buffer view may span (`maxTexelBufferElements`).
    pub max_texel_elements: u32,
    pub max_shared_memory: u32,
    /// Byte offsets of buffer views ([`Kernel::bind_at`]) are multiples of this.
    pub storage_offset_align: u64,
    /// The device's extensions (e.g. VK_KHR_shader_float16_int8,
    /// VK_KHR_cooperative_matrix).
    pub extensions: Vec<String>,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f32,
    /// fp16 arithmetic and 16-bit storage in shaders are on
    /// (`shaderFloat16` and `storageBuffer16BitAccess`), as the f16
    /// prefill shader needs ([`Gpu::q4_0_gemm_h`]).
    pub fp16: bool,
    /// Shaders may use int8 dot products (`shaderIntegerDotProduct`,
    /// VK_KHR_shader_integer_dot_product), and whether the device says the
    /// signed 4 × int8 packed form is accelerated (faster than the same
    /// done with ordinary integer instructions).
    pub int_dot: bool,
    pub int_dot_accelerated: bool,
    /// (size in bytes, flags) per memory heap, and (heap, flags) per type.
    pub heaps: Vec<(u64, vk::MemoryHeapFlags)>,
    pub types: Vec<(u32, vk::MemoryPropertyFlags)>,
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    phys: vk::PhysicalDevice,
    pub device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    /// Descriptor sets for [`Kernel::bind`] (a model binds a few hundred).
    sets: vk::DescriptorPool,
    /// The buffer views of [`Kernel::bind_at`]'s texel bindings, freed with the device.
    views: std::sync::Mutex<Vec<vk::BufferView>>,
    pub info: Info,
}

impl Gpu {
    /// Opens the first GPU that has a compute queue.
    pub fn new() -> Result<Gpu> {
        // SAFETY: loading libvulkan.so runs its initialisers; it is the
        // system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load libvulkan: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"aether").api_version(vk::API_VERSION_1_1);
        // SAFETY: valid create info; no layers or extensions.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.map_err(vkr("create instance"))?;
        // SAFETY: `instance` is live for every call below.
        unsafe {
            let devices = instance.enumerate_physical_devices().map_err(vkr("enumerate devices"))?;
            let (phys, family) = devices
                .iter()
                .find_map(|&d| {
                    let fams = instance.get_physical_device_queue_family_properties(d);
                    fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)).map(|i| (d, i as u32))
                })
                .ok_or("no GPU with a compute queue")?;
            let props = instance.get_physical_device_properties(phys);
            let extensions: Vec<String> = instance
                .enumerate_device_extension_properties(phys)
                .map_err(vkr("device extensions"))?
                .iter()
                .map(|e| CStr::from_ptr(e.extension_name.as_ptr()).to_string_lossy().into_owned())
                .collect();
            let size_control = extensions.iter().any(|e| e == "VK_EXT_subgroup_size_control");
            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sizes = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
            if size_control {
                p2 = p2.push_next(&mut sizes);
            }
            instance.get_physical_device_properties2(phys, &mut p2);
            let required_subgroup_size = (size_control
                && sizes.min_subgroup_size < 32
                && sizes.max_subgroup_size >= 32
                && sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE))
            .then_some(32);
            // fp16 arithmetic (VK_KHR_shader_float16_int8) and f16 values in
            // storage buffers (16-bit storage, core in Vulkan 1.1).
            let f16_ext = extensions.iter().any(|e| e == "VK_KHR_shader_float16_int8");
            let mut f16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut s16_feat = vk::PhysicalDevice16BitStorageFeatures::default();
            if f16_ext {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16_feat).push_next(&mut s16_feat);
                instance.get_physical_device_features2(phys, &mut f2);
            }
            let fp16 = f16_ext && f16_feat.shader_float16 == vk::TRUE && s16_feat.storage_buffer16_bit_access == vk::TRUE;
            let dot_ext = extensions.iter().any(|e| e == "VK_KHR_shader_integer_dot_product");
            let mut dot_feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut dot_props = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
            if dot_ext {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut dot_feat);
                instance.get_physical_device_features2(phys, &mut f2);
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dot_props);
                instance.get_physical_device_properties2(phys, &mut p2);
            }
            let int_dot = dot_ext && dot_feat.shader_integer_dot_product == vk::TRUE;
            let int_dot_accelerated = int_dot && dot_props.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE;
            let mem = instance.get_physical_device_memory_properties(phys);
            let heaps: Vec<_> = mem.memory_heaps[..mem.memory_heap_count as usize].iter().map(|h| (h.size, h.flags)).collect();
            let types: Vec<_> = mem.memory_types[..mem.memory_type_count as usize].iter().map(|t| (t.heap_index, t.property_flags)).collect();
            let v = props.api_version;
            let info = Info {
                name: CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned(),
                api_version: (vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v)),
                driver_version: props.driver_version,
                vendor_id: props.vendor_id,
                subgroup_size: required_subgroup_size.unwrap_or(sub.subgroup_size),
                required_subgroup_size,
                subgroup_ops: sub.supported_operations,
                max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
                max_storage_buffer_range: props.limits.max_storage_buffer_range,
                max_texel_elements: props.limits.max_texel_buffer_elements,
                max_shared_memory: props.limits.max_compute_shared_memory_size,
                storage_offset_align: props.limits.min_storage_buffer_offset_alignment,
                extensions,
                timestamp_period: props.limits.timestamp_period,
                fp16,
                int_dot,
                int_dot_accelerated,
                heaps,
                types,
            };
            let prio = [1.0f32];
            let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
            let mut ext_names = Vec::new();
            let mut size_feature = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default().subgroup_size_control(true);
            let mut f16_on = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            let mut s16_on = vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
            let mut dot_on = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default().shader_integer_dot_product(true);
            let mut dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo);
            if required_subgroup_size.is_some() {
                ext_names.push(c"VK_EXT_subgroup_size_control".as_ptr());
                dinfo = dinfo.push_next(&mut size_feature);
            }
            if fp16 {
                ext_names.push(c"VK_KHR_shader_float16_int8".as_ptr());
                dinfo = dinfo.push_next(&mut f16_on).push_next(&mut s16_on);
            }
            if int_dot {
                ext_names.push(c"VK_KHR_shader_integer_dot_product".as_ptr());
                dinfo = dinfo.push_next(&mut dot_on);
            }
            dinfo = dinfo.enabled_extension_names(&ext_names);
            let device = instance.create_device(phys, &dinfo, None).map_err(vkr("create device"))?;
            let queue = device.get_device_queue(family, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vkr("create command pool"))?;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 8 * MAX_SETS },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: MAX_SETS },
            ];
            let sets = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(MAX_SETS).pool_sizes(&sizes), None)
                .map_err(vkr("descriptor pool"))?;
            Ok(Gpu { _entry: entry, instance, phys, device, queue, pool, sets, views: Default::default(), info })
        }
    }

    /// A storage buffer of `size` bytes, mapped for the CPU, in memory that
    /// is device-local, host-visible and coherent (unified memory: the GPU's
    /// fast memory is also the CPU's; coherent: no flushes needed).
    pub fn buffer(&self, size: usize) -> Result<Buffer> {
        use vk::MemoryPropertyFlags as M;
        self.buffer_with(size, M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT)
    }

    /// [`Gpu::buffer`] from the first memory type that has all of `flags`
    /// (which must include HOST_VISIBLE). Adreno also offers HOST_CACHED
    /// types: the CPU reads them through its caches, which the GPU then has
    /// to keep coherent with (snooping).
    pub fn buffer_with(&self, size: usize, flags: vk::MemoryPropertyFlags) -> Result<Buffer> {
        assert!(flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE), "buffers are mapped for the CPU");
        let d = &self.device;
        // SAFETY: `d` is live; the buffer is bound to its own allocation
        // before it is mapped, and both are freed together in Drop (or here,
        // on an error).
        unsafe {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size as u64)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(vkr("create buffer"))?;
            let req = d.get_buffer_memory_requirements(buf);
            let Some(mem_type) = self.info.types.iter().enumerate().position(|(i, &(_, t))| req.memory_type_bits & (1 << i) != 0 && t.contains(flags)) else {
                d.destroy_buffer(buf, None);
                return Err(format!("no memory type with {flags:?} for this buffer"));
            };
            let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type as u32), None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    return Err(format!("allocate {size} bytes: {e}"));
                }
            };
            let mapped = d.bind_buffer_memory(buf, mem, 0).and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            match mapped {
                Ok(ptr) => {
                    Ok(Buffer { device: d.clone(), buf, mem, ptr: ptr as *mut u8, size, mem_type: mem_type as u32, allowed_types: req.memory_type_bits })
                }
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    d.free_memory(mem, None);
                    Err(format!("bind and map memory: {e}"))
                }
            }
        }
    }

    /// Runs `kernel` on `buffers` (binding i = buffers[i]) with push
    /// constants `push`, as `groups` workgroups, `reps` times back to back
    /// (a barrier between runs, so each sees the previous one's writes).
    /// Returns the GPU time of all `reps` in seconds, from timestamps.
    pub fn run(&self, kernel: &Kernel, buffers: &[&Buffer], push: &[u8], groups: [u32; 3], reps: u32) -> Result<f64> {
        assert_eq!(buffers.len(), kernel.bindings, "one buffer per binding");
        assert!(kernel.texel.is_empty(), "texel bindings are bound with Kernel::bind");
        let d = &self.device;
        // SAFETY: every handle is live; the descriptor set is not in use
        // (the previous run was waited for); the command buffer, query pool
        // and fence are freed before returning.
        unsafe {
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                buffers.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: vk::WHOLE_SIZE }]).collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(kernel.set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);

            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
                .map_err(vkr("allocate command buffer"))?[0];
            let qp = d
                .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
                .map_err(vkr("create query pool"))?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vkr("create fence"))?;
            let result = (|| {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkr("begin"))?;
                d.cmd_reset_query_pool(cb, qp, 0, 2);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, kernel.layout, 0, &[kernel.set], &[]);
                if !push.is_empty() {
                    d.cmd_push_constants(cb, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for r in 0..reps {
                    if r > 0 {
                        d.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                    }
                    d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                // Make the shader's writes visible to the CPU's reads.
                let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &host, &[], &[]);
                d.end_command_buffer(cb).map_err(vkr("end"))?;
                let cbs = [cb];
                d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(vkr("submit"))?;
                d.wait_for_fences(&[fence], true, u64::MAX).map_err(vkr("wait"))?;
                let mut ts = [0u64; 2];
                d.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(vkr("timestamps"))?;
                Ok(ts[1].wrapping_sub(ts[0]) as f64 * self.info.timestamp_period as f64 * 1e-9)
            })();
            d.destroy_fence(fence, None);
            d.destroy_query_pool(qp, None);
            d.free_command_buffers(self.pool, &[cb]);
            result
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing runs on the device any more (every run waits for
        // its fence); buffers and kernels hold clones of `device` and must
        // be dropped first, which owning them after the Gpu ensures.
        unsafe {
            for v in self.views.get_mut().unwrap().drain(..) {
                self.device.destroy_buffer_view(v, None);
            }
            self.device.destroy_descriptor_pool(self.sets, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
        let _ = self.phys;
    }
}

/// GPU memory, mapped for the CPU (see the module docs).
pub struct Buffer {
    device: ash::Device,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    pub size: usize,
    /// Index into [`Info::types`], and the bit mask of the types this
    /// buffer could have used.
    pub mem_type: u32,
    pub allowed_types: u32,
}

impl Buffer {
    /// The buffer as `T`s for the CPU to read or fill. Only call it while no
    /// GPU run uses the buffer ([`Gpu::run`] waits for its runs to finish).
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        // SAFETY: the mapping covers `size` bytes and lives as long as the
        // buffer; Vulkan maps at an alignment of at least 64 bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size / size_of::<T>()) }
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        // SAFETY: as in `as_mut_slice`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.size / size_of::<T>()) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: no run uses the buffer once it is dropped.
        unsafe {
            self.device.unmap_memory(self.mem);
            self.device.destroy_buffer(self.buf, None);
            self.device.free_memory(self.mem, None);
        }
    }
}

/// A compute shader with `bindings` storage buffers (bindings 0, 1, …),
/// `push_bytes` of push constants, and u32 specialization constants
/// (`constant_id` 0, 1, … = `spec[0]`, `spec[1]`, …: fixed when the pipeline
/// is built, so the driver compiles them in as constants).
pub struct Kernel {
    device: ash::Device,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    bindings: usize,
    /// Bindings that are uniform texel buffers (`samplerBuffer`, f16 × 4 texels).
    texel: Vec<usize>,
    pub spec: Vec<u32>,
}

impl Kernel {
    pub fn new(gpu: &Gpu, spirv: &[u8], bindings: usize, push_bytes: u32) -> Result<Kernel> {
        Kernel::with_spec(gpu, spirv, bindings, push_bytes, &[])
    }

    pub fn with_spec(gpu: &Gpu, spirv: &[u8], bindings: usize, push_bytes: u32, spec: &[u32]) -> Result<Kernel> {
        Kernel::with_texel(gpu, spirv, bindings, push_bytes, spec, &[])
    }

    /// [`Kernel::with_spec`] where the bindings in `texel` are uniform texel
    /// buffers, read with `texelFetch` as 4 × f16 texels
    /// (R16G16B16A16_SFLOAT), the way an image would be.
    pub fn with_texel(gpu: &Gpu, spirv: &[u8], bindings: usize, push_bytes: u32, spec: &[u32], texel: &[usize]) -> Result<Kernel> {
        let d = &gpu.device;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv)).map_err(|e| format!("SPIR-V: {e}"))?;
        // SAFETY: `d` is live; the objects are freed in Drop, in reverse.
        unsafe {
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(vkr("create shader module"))?;
            let binds: Vec<_> = (0..bindings as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(desc_type(texel, i as usize))
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(vkr("set layout"))?;
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push_bytes }];
            let sets = [set_layout];
            let mut li = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            if push_bytes > 0 {
                li = li.push_constant_ranges(&ranges);
            }
            let layout = d.create_pipeline_layout(&li, None).map_err(vkr("pipeline layout"))?;
            let entries: Vec<vk::SpecializationMapEntry> =
                (0..spec.len() as u32).map(|i| vk::SpecializationMapEntry { constant_id: i, offset: 4 * i, size: 4 }).collect();
            let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            let mut stage =
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&si);
            let mut required =
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT::default().required_subgroup_size(gpu.info.required_subgroup_size.unwrap_or(0));
            if gpu.info.required_subgroup_size.is_some() {
                stage = stage.push_next(&mut required);
            }
            let pipeline = d
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|(_, e)| format!("create pipeline: {e}"))?[0];
            let mut sizes = vec![vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: (bindings - texel.len()).max(1) as u32 }];
            if !texel.is_empty() {
                sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: texel.len() as u32 });
            }
            let desc_pool =
                d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(vkr("descriptor pool"))?;
            let set = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&sets))
                .map_err(vkr("descriptor set"))?[0];
            Ok(Kernel { device: d.clone(), module, set_layout, layout, pipeline, desc_pool, set, bindings, texel: texel.to_vec(), spec: spec.to_vec() })
        }
    }
}

impl Kernel {
    /// A descriptor set binding `buffers` (binding i = buffers[i]) for this
    /// kernel, to use in recorded commands ([`Gpu::record`]). Sets come from
    /// the GPU's pool and live as long as the [`Gpu`].
    pub fn bind(&self, gpu: &Gpu, buffers: &[&Buffer]) -> Result<Bound> {
        let at: Vec<(&Buffer, usize)> = buffers.iter().map(|&b| (b, 0)).collect();
        self.bind_at(gpu, &at)
    }

    /// [`Kernel::bind`] where binding i starts `at[i].1` bytes into its
    /// buffer (a multiple of `Info::storage_offset_align`): one buffer can
    /// hold several outputs, e.g. q, k and v of one fused matrix product.
    pub fn bind_at(&self, gpu: &Gpu, at: &[(&Buffer, usize)]) -> Result<Bound> {
        assert_eq!(at.len(), self.bindings, "one buffer per binding");
        let align = gpu.info.storage_offset_align as usize;
        assert!(at.iter().all(|&(b, o)| o.is_multiple_of(align) && o < b.size), "view offsets must be aligned to {align} and inside the buffer");
        let d = &gpu.device;
        let layouts = [self.set_layout];
        // SAFETY: live device, pool and layout; the set is written before
        // any command buffer uses it.
        unsafe {
            let set = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(gpu.sets).set_layouts(&layouts))
                .map_err(vkr("descriptor set"))?[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                at.iter().map(|&(b, o)| [vk::DescriptorBufferInfo { buffer: b.buf, offset: o as u64, range: vk::WHOLE_SIZE }]).collect();
            let mut views = Vec::new();
            for &i in &self.texel {
                let (b, o) = at[i];
                let range = ((b.size - o) / 8 * 8) as u64;
                if range / 8 > gpu.info.max_texel_elements as u64 {
                    return Err(format!("{range} bytes are more than a texel buffer view spans ({} texels)", gpu.info.max_texel_elements));
                }
                let info = vk::BufferViewCreateInfo::default().buffer(b.buf).format(vk::Format::R16G16B16A16_SFLOAT).offset(o as u64).range(range);
                views.push([d.create_buffer_view(&info, None).map_err(vkr("create buffer view"))?]);
            }
            gpu.views.lock().unwrap().extend(views.iter().map(|v| v[0]));
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| match self.texel.iter().position(|&t| t == i) {
                    Some(v) => vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&views[v]),
                    None => vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info),
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            Ok(Bound { pipeline: self.pipeline, layout: self.layout, set })
        }
    }
}

/// A kernel with its buffers bound ([`Kernel::bind`]).
#[derive(Clone, Copy)]
pub struct Bound {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

/// Commands being recorded by [`Gpu::record`].
pub struct Recorder<'a> {
    device: &'a ash::Device,
    cb: vk::CommandBuffer,
    /// With [`Gpu::record_timed`]: the query pool and how many stamps.
    queries: Option<(vk::QueryPool, u32)>,
}

impl Recorder<'_> {
    /// One dispatch of `k` as `groups` workgroups, with push constants.
    pub fn dispatch(&mut self, k: &Bound, push: &[u8], groups: [u32; 3]) {
        // SAFETY: recording into a live command buffer; the handles in `k`
        // live as long as the Gpu and its kernels.
        unsafe {
            let d = self.device;
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(self.cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[k.set], &[]);
            if !push.is_empty() {
                d.cmd_push_constants(self.cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }
    }

    /// [`Recorder::dispatch`] of `with`'s pipeline on `k`'s buffers: `k`
    /// must be bound for a kernel with the same bindings and push range
    /// (compatible pipeline layouts, so `k`'s set binds under `with`'s).
    pub fn dispatch_as(&mut self, k: &Bound, with: &Kernel, push: &[u8], groups: [u32; 3]) {
        // SAFETY: as `dispatch`; the layouts are identically defined.
        unsafe {
            let d = self.device;
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, with.pipeline);
            d.cmd_bind_descriptor_sets(self.cb, vk::PipelineBindPoint::COMPUTE, with.layout, 0, &[k.set], &[]);
            if !push.is_empty() {
                d.cmd_push_constants(self.cb, with.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }
    }

    /// A GPU timestamp once everything before it has finished (only in
    /// [`Gpu::record_timed`] commands; otherwise nothing). Returns its index.
    pub fn stamp(&mut self) -> usize {
        let Some((qp, n)) = &mut self.queries else { return 0 };
        assert!(*n < MAX_STAMPS, "more than {MAX_STAMPS} stamps");
        // SAFETY: recording into a live command buffer; the query is reset
        // at the start of the buffer.
        unsafe { self.device.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, *n) };
        *n += 1;
        *n as usize - 1
    }

    /// Everything dispatched so far finishes, and its writes are visible,
    /// before anything dispatched later starts.
    pub fn barrier(&mut self) {
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: recording into a live command buffer.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            )
        };
    }
}

/// A recorded command buffer that can be submitted any number of times
/// ([`Gpu::submit`]): a model's whole decode step, recorded once.
pub struct Commands {
    device: ash::Device,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    queries: Option<(vk::QueryPool, u32)>,
}

/// Timestamps one [`Gpu::record_timed`] command buffer may hold.
const MAX_STAMPS: u32 = 1024;

impl Drop for Commands {
    fn drop(&mut self) {
        // SAFETY: every submit waited for its fence, so nothing is running.
        unsafe {
            if let Some((qp, _)) = self.queries {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.free_command_buffers(self.pool, &[self.cb]);
        }
    }
}

impl Gpu {
    /// Records commands with `f` into a command buffer to submit later.
    /// The host's writes to mapped buffers before a submit are visible to
    /// the commands, and the commands' writes are visible to the host after
    /// the submit returns.
    pub fn record(&self, f: impl FnOnce(&mut Recorder)) -> Result<Commands> {
        self.record_with(false, f)
    }

    /// [`Gpu::record`] where [`Recorder::stamp`] writes GPU timestamps, read
    /// after a submit with [`Gpu::stamps`]. A stamp is written at the start
    /// too, so stamp i's time since the start is `stamps()[i + 1]`.
    pub fn record_timed(&self, f: impl FnOnce(&mut Recorder)) -> Result<Commands> {
        self.record_with(true, f)
    }

    /// [`Gpu::record_timed`] when `timed`, else [`Gpu::record`].
    pub fn record_with_stamps(&self, timed: bool, f: impl FnOnce(&mut Recorder)) -> Result<Commands> {
        self.record_with(timed, f)
    }

    /// Seconds from the start of the last submit of `c` to each stamp
    /// (the first entry is the start itself, 0).
    pub fn stamps(&self, c: &Commands) -> Result<Vec<f64>> {
        let Some((qp, n)) = c.queries else { return Ok(Vec::new()) };
        let mut ts = vec![0u64; n as usize];
        // SAFETY: the last submit was waited for, so all n queries are written.
        unsafe { self.device.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(vkr("timestamps"))?;
        Ok(ts.iter().map(|&t| t.wrapping_sub(ts[0]) as f64 * self.info.timestamp_period as f64 * 1e-9).collect())
    }

    fn record_with(&self, timed: bool, f: impl FnOnce(&mut Recorder)) -> Result<Commands> {
        let d = &self.device;
        // SAFETY: live device and pool; the buffer is recorded completely
        // before it is returned.
        unsafe {
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
                .map_err(vkr("allocate command buffer"))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vkr("create fence"))?;
            let qp = if timed {
                Some(
                    d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MAX_STAMPS), None)
                        .map_err(vkr("create query pool"))?,
                )
            } else {
                None
            };
            let mut cmds = Commands { device: d.clone(), pool: self.pool, cb, fence, queries: qp.map(|q| (q, 0)) };
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(vkr("begin"))?;
            if let Some(q) = qp {
                d.cmd_reset_query_pool(cb, q, 0, MAX_STAMPS);
            }
            let host_in = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &host_in, &[], &[]);
            let mut rec = Recorder { device: d, cb, queries: qp.map(|q| (q, 0)) };
            rec.stamp();
            f(&mut rec);
            cmds.queries = rec.queries;
            // Writes are made visible to later submissions too: a barrier's
            // scopes reach commands earlier and later in submission order on
            // the queue, across command buffers.
            let next = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &next,
                &[],
                &[],
            );
            let host_out = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &host_out, &[], &[]);
            d.end_command_buffer(cb).map_err(vkr("end"))?;
            Ok(cmds)
        }
    }

    /// Runs recorded commands and waits until they are done. With `spin`,
    /// the CPU polls the fence (for up to 100 ms, then sleeps on it) instead
    /// of sleeping until the driver wakes it: the next step starts sooner.
    /// `AETHER_GPU_SPIN=1` turns it on for every submission (an experiment:
    /// whether a CPU kept busy through the wait keeps its clocks for the CPU
    /// work after it, plans/lfm3-duplex.md 4l).
    pub fn submit(&self, c: &Commands, spin: bool) -> Result<()> {
        static SPIN_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let spin = spin || *SPIN_ALL.get_or_init(|| std::env::var("AETHER_GPU_SPIN").is_ok_and(|v| v == "1"));
        let d = &self.device;
        let cbs = [c.cb];
        // SAFETY: the command buffer is fully recorded and not running (the
        // previous submit waited); the fence is reset before reuse.
        unsafe {
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], c.fence).map_err(vkr("submit"))?;
            let t = std::time::Instant::now();
            while spin && t.elapsed().as_millis() < 100 && !d.get_fence_status(c.fence).map_err(vkr("fence status"))? {
                std::hint::spin_loop();
            }
            d.wait_for_fences(&[c.fence], true, u64::MAX).map_err(vkr("wait"))?;
            d.reset_fences(&[c.fence]).map_err(vkr("reset fence"))
        }
    }

    /// Queues recorded commands without waiting, so the CPU records the next
    /// submission while this one runs; [`Gpu::wait`] must be called before
    /// any of its writes are read or its buffers are rewritten. Each buffer's
    /// closing barrier orders it before the next submission, but the PC's
    /// i915 driver times out a submission left waiting behind long ones and
    /// runs it early ("Fence expiration time out"), so the prompt pass keeps
    /// one submission in flight there and four elsewhere
    /// (`GemmaGpu::forward_batch`).
    pub fn submit_async(&self, c: &Commands) -> Result<()> {
        let cbs = [c.cb];
        // SAFETY: the command buffer is fully recorded and not running (its
        // fence is reset by `wait` after each submit).
        unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], c.fence).map_err(vkr("submit")) }
    }

    /// Waits for a [`Gpu::submit_async`] and resets its fence.
    pub fn wait(&self, c: &Commands) -> Result<()> {
        // SAFETY: `c` was submitted and its fence is live.
        unsafe {
            self.device.wait_for_fences(&[c.fence], true, u64::MAX).map_err(vkr("wait"))?;
            self.device.reset_fences(&[c.fence]).map_err(vkr("reset fence"))
        }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: no run uses the kernel once it is dropped.
        unsafe {
            let d = &self.device;
            d.destroy_descriptor_pool(self.desc_pool, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

/// A Q4_0 matrix in GPU memory, in the layout `shaders/q4_0_gemv.comp`
/// reads: the nibble bytes of all blocks, then the f16 scales.
pub struct MatQ4_0 {
    pub qs: Buffer,
    pub d: Buffer,
    pub rows: usize,
    /// Blocks per row (columns / 32).
    pub nb: usize,
}

impl MatQ4_0 {
    /// Uploads `blocks` (row-major, `rows` rows).
    pub fn new(gpu: &Gpu, blocks: &[BlockQ4_0], rows: usize) -> Result<MatQ4_0> {
        assert!(rows > 0 && blocks.len().is_multiple_of(rows));
        let mut qs = gpu.buffer(blocks.len() * 16)?;
        // Scales two per u32: round up to a whole one.
        let mut d = gpu.buffer(blocks.len().div_ceil(2) * 4)?;
        for (dst, b) in qs.as_mut_slice::<[u8; 16]>().iter_mut().zip(blocks) {
            *dst = b.qs;
        }
        for (dst, b) in d.as_mut_slice::<u16>().iter_mut().zip(blocks) {
            *dst = b.d;
        }
        Ok(MatQ4_0 { qs, d, rows, nb: blocks.len() / rows })
    }
}

/// A matrix in any of the formats of a llama.cpp Q4_K_M file (Q4_0, Q5_0,
/// Q8_0, Q4_K, Q6_K) or Q1_0, in the layout `shaders/qx_gemv.comp` reads:
/// every 32-value piece as 16 bytes of nibble pairs (32 int8s for Q8_0),
/// then the Q5_0 fifth bits or Q6_K high bits, and the scales in `sc`.
/// Q1_0 keeps its file bytes: a piece is the block's four-byte bit word, and
/// `sc` holds one f16 scale per 128-value block.
pub struct MatQ {
    /// ggml's type id (the shader's FMT).
    pub ty: u32,
    pub qs: Buffer,
    pub sc: Buffer,
    pub rows: usize,
    /// 32-value pieces per row (columns / 32).
    pub nb: usize,
}

/// 32 values 0..15 as 16 bytes, byte k = value k | value k + 16 << 4.
fn nibble_pairs(v: &[u8]) -> [u8; 16] {
    std::array::from_fn(|k| v[k] | v[k + 16] << 4)
}

impl MatQ {
    /// Uploads `w` (`rows` rows, row-major blocks).
    pub fn new(gpu: &Gpu, w: &Weight, rows: usize) -> Result<MatQ> {
        let (ty, pieces) = match w {
            Weight::Q4_0(b) => (2, b.len()),
            Weight::Q5_0(b) => (6, b.len()),
            Weight::Q8_0(b) => (8, b.len()),
            Weight::Q4_K(b) => (12, 8 * b.len()),
            Weight::Q6_K(b) => (14, 8 * b.len()),
            Weight::Q1_0(b) => (41, 4 * b.len()),
            _ => return Err(format!("{} matrices are not supported on the GPU", w.format_name())),
        };
        assert!(rows > 0 && pieces.is_multiple_of(rows));
        let qs_bytes = match ty {
            6 => pieces * 20,
            8 => pieces * 32,
            14 => pieces * 24,
            41 => pieces * 4,
            _ => pieces * 16,
        };
        let sc_words = if ty == 41 {
            pieces.div_ceil(8)
        } else if ty >= 12 {
            5 * pieces / 8
        } else {
            pieces.div_ceil(2)
        };
        let (mut qs, mut sc) = (gpu.buffer(qs_bytes)?, gpu.buffer(sc_words * 4)?);
        let (q, s) = (qs.as_mut_slice::<u8>(), sc.as_mut_slice::<u32>());
        // The f16 scales of the 32-value formats, two per u32 (a new
        // buffer is not zeroed).
        let mut halves = |ds: &mut dyn Iterator<Item = u16>| {
            s.fill(0);
            for (i, d) in ds.enumerate() {
                s[i / 2] |= (d as u32) << (16 * (i % 2));
            }
        };
        match w {
            Weight::Q4_0(b) => {
                b.iter().zip(q.as_chunks_mut::<16>().0).for_each(|(b, q)| *q = b.qs);
                halves(&mut b.iter().map(|b| b.d));
            }
            Weight::Q5_0(b) => {
                let (nib, high) = q.split_at_mut(16 * pieces);
                b.iter().zip(nib.as_chunks_mut::<16>().0).for_each(|(b, q)| *q = b.qs);
                b.iter().zip(high.as_chunks_mut::<4>().0).for_each(|(b, h)| *h = b.qh);
                halves(&mut b.iter().map(|b| b.d));
            }
            Weight::Q8_0(b) => {
                b.iter().zip(q.as_chunks_mut::<32>().0).for_each(|(b, q)| *q = b.qs.map(|v| v as u8));
                halves(&mut b.iter().map(|b| b.d));
            }
            Weight::Q4_K(b) => {
                for (k, (b, q)) in b.iter().zip(q.as_chunks_mut::<128>().0).enumerate() {
                    let v = quant::q4_k_values(b);
                    for (j, p) in q.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        *p = nibble_pairs(&v[32 * j..]);
                    }
                    let (scales, mins) = quant::q4_k_scales_mins(&b.scales);
                    let word = |a: &[u8]| u32::from_le_bytes(a.try_into().unwrap());
                    s[5 * k..5 * k + 5].copy_from_slice(&[
                        b.d as u32 | (b.dmin as u32) << 16,
                        word(&scales[..4]),
                        word(&scales[4..]),
                        word(&mins[..4]),
                        word(&mins[4..]),
                    ]);
                }
            }
            Weight::Q1_0(b) => {
                // The file's 16 bit bytes a block, and two f16 scales a word.
                s.fill(0);
                for (k, blk) in b.iter().enumerate() {
                    q[16 * k..16 * k + 16].copy_from_slice(&blk.qs);
                    s[k / 2] |= (blk.d as u32) << (16 * (k % 2));
                }
            }
            Weight::Q6_K(b) => {
                let (nib, high) = q.split_at_mut(16 * pieces);
                let high = high.as_chunks_mut::<4>().0;
                for (k, b) in b.iter().enumerate() {
                    // 0..63: four low bits, two high.
                    let v = quant::q6_k_values(b).map(|v| (v + 32) as u8);
                    for j in 0..8 {
                        let (i, p) = (8 * k + j, &v[32 * j..32 * j + 32]);
                        let low: Vec<u8> = p.iter().map(|v| v & 15).collect();
                        nib[16 * i..16 * i + 16].copy_from_slice(&nibble_pairs(&low));
                        for half in 0..2 {
                            let h = (0..16).fold(0u32, |h, l| h | ((p[16 * half + l] >> 4) as u32) << (2 * l));
                            high[2 * i + half] = h.to_le_bytes();
                        }
                    }
                    let sb = b.scales.map(|v| v as u8);
                    s[5 * k] = b.d as u32;
                    for (n, c) in sb.as_chunks::<4>().0.iter().enumerate() {
                        s[5 * k + 1 + n] = u32::from_le_bytes(*c);
                    }
                }
            }
            _ => unreachable!(),
        }
        Ok(MatQ { ty, qs, sc, rows, nb: pieces / rows })
    }
}

/// Workgroups for `n` items in groups of `per` (rows per workgroup), split
/// over x and y because one dimension allows at most 65535.
pub fn groups_for(n: usize, per: usize) -> [u32; 3] {
    let g = n.div_ceil(per);
    let x = g.min(65535);
    [x as u32, g.div_ceil(x) as u32, 1]
}

impl Gpu {
    /// `out[r] = W[r] · x` for a Q4_0 matrix on the GPU, `reps` times;
    /// `kernel` is `q4_0_gemv` (see [`Gpu::q4_0_gemv_kernel`]). Returns the
    /// GPU time of all reps in seconds.
    pub fn q4_0_gemv(&self, kernel: &Kernel, w: &MatQ4_0, x: &Buffer, out: &Buffer, reps: u32) -> Result<f64> {
        assert!(x.size >= w.nb * 32 * 4 && out.size >= w.rows * 4);
        let push: Vec<u8> = [w.rows as u32, w.nb as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        // 128 lanes = 4 groups of 32, each R = 4 · spec[0] rows.
        // Binding 4 (the norm's weights) is unused without NORM.
        self.run(kernel, &[&w.qs, &w.d, x, out, x], &push, groups_for(w.rows, 16 * kernel.spec[0] as usize), reps)
    }

    /// The shader for `rows_per_32` rows per 32 lanes, a multiple of 4 (see
    /// the shader; 8 is fastest for big matrices, 4 for small ones). It
    /// adds partial sums across 32 subgroup lanes by shuffles.
    pub fn q4_0_gemv_kernel(&self, rows_per_32: u32) -> Result<Kernel> {
        self.q4_0_gemv_kernel_fused(rows_per_32, false, false, false)
    }

    /// [`Gpu::q4_0_gemv_kernel`] that, with `accum`, adds the product to
    /// `out` (`out += W x`: the residual add fused in) and, with `glu`,
    /// reads x as gate then up (twice the columns) and multiplies by
    /// silu(gate) · up (the SwiGLU fused in), and with `norm`, RMS-normalizes
    /// x first with the weights in binding 4 and the epsilon pushed after
    /// rows and nb (the RMS norm fused in).
    pub fn q4_0_gemv_kernel_fused(&self, rows_per_32: u32, accum: bool, glu: bool, norm: bool) -> Result<Kernel> {
        assert!(!(glu && norm), "a GLU input is not normalized");
        assert!(rows_per_32 > 0 && rows_per_32.is_multiple_of(4));
        if self.info.subgroup_size < 32 || !self.info.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return Err(format!(
                "q4_0_gemv needs subgroup shuffles and subgroups of at least 32 lanes ({} lanes, {:?})",
                self.info.subgroup_size, self.info.subgroup_ops
            ));
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemv"), 5, 12, &[rows_per_32 / 4, accum.into(), glu.into(), norm.into()])
    }

    /// Tokens a one-pass Gemma workgroup covers: `256 / (hs / 16)` pairs of
    /// (token, query head), split across `g = n_heads / n_kv` heads.
    pub fn flash_tq(hs: usize, g: usize) -> usize {
        256 / (hs / 16) / g
    }

    /// Gemma 4's prompt attention in one pass
    /// (`shaders/attention_flash_gemma.comp`): 256 threads over pairs of
    /// (token, query head), five bindings, and pushes n_heads, n_kv, hs,
    /// layer_off, qstride, ntok, window and the score scale (32 bytes). The
    /// score reduction spans `hs / 16` lanes, so the caller must keep that at
    /// most the device's subgroup size ([`GemmaGpu`] refuses the layer
    /// otherwise); the kernel itself needs subgroup shuffles.
    /// `sub`: positions a shared-memory tile (4 or 8; 0 is 4).
    pub fn attention_flash_gemma_kernel(&self, sub: u32) -> Result<Kernel> {
        self.attention_flash_gemma_kv_kernel(sub, false)
    }

    /// [`Gpu::attention_flash_gemma_kernel`] reading an f16 KV cache when
    /// `kv16` (`attention_flash_gemma_kv16.spv`).
    pub fn attention_flash_gemma_kv_kernel(&self, sub: u32, kv16: bool) -> Result<Kernel> {
        if !self.info.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return Err(format!("Gemma's flash attention needs subgroup shuffles ({:?})", self.info.subgroup_ops));
        }
        let sub = if sub == 0 { 4 } else { sub };
        if sub != 4 && sub != 8 {
            return Err(format!("flash attention tiles of {sub} positions: 4 or 8"));
        }
        let spv: &[u8] = if kv16 { crate::spirv!("attention_flash_gemma_kv16") } else { crate::spirv!("attention_flash_gemma") };
        Kernel::with_spec(self, spv, 5, 32, &[sub])
    }

    /// `attention_gqa.comp` (decode attention, one workgroup per K/V head
    /// and chunk for the whole query group) for groups of `g` query heads.
    /// `hs`: the largest head size it runs (the shared query buffer's size).
    pub fn attention_gqa_kernel(&self, g: u32, hs: u32) -> Result<Kernel> {
        self.attention_gqa_n_kernel(g, hs, 1, false)
    }

    /// [`Gpu::attention_gqa_kernel`] taking `nt` tokens a workgroup (a
    /// few-row pass's rows, each chunk of keys and values read once for all
    /// of them): dispatch [n_kv, chunks, tokens / nt], the same bindings and
    /// push. `kv16`: the cache in f16 (`attention_gqa_kv16.spv`).
    pub fn attention_gqa_n_kernel(&self, g: u32, hs: u32, nt: u32, kv16: bool) -> Result<Kernel> {
        assert!(nt * g * hs <= 4096 && nt * g <= 64);
        let spv: &[u8] = if kv16 { crate::spirv!("attention_gqa_kv16") } else { crate::spirv!("attention_gqa") };
        // AETHER_ATTN_TILED: the first version's shared-memory slices.
        let direct = u32::from(std::env::var("AETHER_ATTN_TILED").is_err());
        Kernel::with_spec(self, spv, 5, 28, &[g, nt * g * hs / 4, nt, direct])
    }

    /// Whether `attention_gqa.comp` takes this shape: head size a multiple
    /// of 32, at most 8 query heads a K/V head, the group's queries in 16 KB.
    pub fn attention_gqa_fits(n_heads: usize, n_kv: usize, hs: usize) -> bool {
        n_kv > 0 && n_heads.is_multiple_of(n_kv) && hs.is_multiple_of(32) && n_heads / n_kv <= 8 && n_heads / n_kv * hs <= 4096
    }

    /// The 64-position chunks a decode attention dispatch needs out of the
    /// `chunks` the cache holds: for a sliding `window`, those that `nt`
    /// consecutive tokens' windows can touch wherever they start (the
    /// shaders count from the first token's window).
    pub fn window_chunks(window: usize, nt: usize, chunks: usize) -> usize {
        if window == 0 { chunks } else { chunks.min((window + nt - 1).div_ceil(64) + 1) }
    }

    /// The prompt's attention as plain products (a prototype beside
    /// [`Gpu::attention_flash_gemma_kernel`]): the f16 operands' gather
    /// (`shaders/attn_stage.comp`, two bindings, nine words pushed:
    /// R, K, ldo, ibase, rg, irs1, irs0, iks, mul); `tiled`: 32 × 32 tiles
    /// through shared memory (the transposes), else 256 threads along r;
    /// `kv16`: from a cache in f16.
    pub fn attn_stage_kernel(&self, tiled: bool, kv16: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("the attention products need fp16 arithmetic and 16-bit storage buffers".into());
        }
        let spv: &[u8] = if kv16 { crate::spirv!("attn_stage_kv16") } else { crate::spirv!("attn_stage") };
        Kernel::with_spec(self, spv, 2, 36, &[tiled.into()])
    }

    /// `shaders/attn_mm.comp`: the scores (`mode` 0) or the output (1) as
    /// one f16 product, three bindings and ten words pushed (rows, kdim,
    /// cols, npad, ldo, rq, pos, jlo, window, g); workgroup (i, j) is rows
    /// 256i.. and columns 8j... `acc32`: every product added in f32, else
    /// f16 sums of 16.
    pub fn attn_mm_kernel(&self, mode: u32, acc32: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("the attention products need fp16 arithmetic and 16-bit storage buffers".into());
        }
        Kernel::with_spec(self, crate::spirv!("attn_mm"), 3, 40, &[mode, acc32.into()])
    }

    /// `shaders/attn_softmax.comp`: the masked softmax between the two
    /// products, two bindings and seven words pushed (cols, lds, npad, pos,
    /// jlo, window, g); a workgroup per 8 columns.
    pub fn attn_softmax_kernel(&self) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("the attention products need fp16 arithmetic and 16-bit storage buffers".into());
        }
        Kernel::new(self, crate::spirv!("attn_softmax"), 2, 28)
    }

    /// Records one layer's prompt attention as plain products for one K/V
    /// head serving all `g` query heads (`n_kv` = 1): the f16 operands
    /// (q · scale, the keys transposed, the values), the scores `S = K · Q`
    /// for the positions the batch sees, the masked softmax into P, and
    /// `O = P · V` into `att` (`[token][head][hs]`). `end` closes each of the
    /// four steps (a barrier, and a timestamp when profiling).
    pub fn record_attn_gemm(r: &mut Recorder, b: &AttnGemmBinds, s: &AttnGemmShape, end: &mut dyn FnMut(&mut Recorder, &'static str)) {
        let (cols, hs) = (s.ntok * s.g, s.hs);
        let npad = cols.next_multiple_of(8);
        let jlo = if s.window > 0 { (s.pos + 1).saturating_sub(s.window) } else { 0 };
        let n = s.pos + s.ntok - jlo;
        let ldk = n.next_multiple_of(4);
        let stage = |r: &mut Recorder, k: &Bound, u: [usize; 8], mul: f32, groups: [u32; 3]| {
            let mut p = push_u32(&u.map(|v| v as u32));
            p.extend(mul.to_le_bytes());
            r.dispatch(k, &p, groups);
        };
        let base = s.cache_off + jlo * s.kv_dim;
        // q and the keys are transposes (32 × 32 tiles); the values keep
        // their order.
        let tiles = |r: usize, k: usize| [r.div_ceil(32) as u32, k.div_ceil(32) as u32, 1];
        stage(r, &b.stage_q, [cols, hs, npad, 0, s.g, s.qstride, hs, 1], s.scale, tiles(npad, hs));
        stage(r, &b.stage_k, [n, hs, ldk, base, 1, s.kv_dim, 0, 1], 1.0, tiles(ldk, hs));
        stage(r, &b.stage_v, [hs, n, hs, base, 1, 1, 0, s.kv_dim], 1.0, [hs.div_ceil(256) as u32, n as u32, 1]);
        end(r, "attention stage");
        let (pos, win, g) = (s.pos as u32, s.window as u32, s.g as u32);
        let cgroups = cols.div_ceil(8) as u32;
        r.dispatch(
            &b.scores,
            &push_u32(&[n as u32, hs as u32, cols as u32, npad as u32, ldk as u32, (ldk / 4) as u32, pos, jlo as u32, win, g]),
            [n.div_ceil(256) as u32, cgroups, 1],
        );
        end(r, "attention scores");
        r.dispatch(&b.softmax, &push_u32(&[cols as u32, ldk as u32, npad as u32, pos, jlo as u32, win, g]), [cgroups, 1, 1]);
        end(r, "attention softmax");
        r.dispatch(
            &b.out,
            &push_u32(&[hs as u32, n as u32, cols as u32, npad as u32, hs as u32, (hs / 4) as u32, pos, jlo as u32, win, g]),
            [hs.div_ceil(256) as u32, cgroups, 1],
        );
        end(r, "attention values");
    }

    /// Bytes of the five buffers [`Gpu::record_attn_gemm`] needs for a
    /// batch of `ntok` tokens, `g` query heads, head size up to `hs` and
    /// positions up to `seq_len`: (q, keys, values, scores, P).
    pub fn attn_gemm_sizes(ntok: usize, g: usize, hs: usize, seq_len: usize) -> [usize; 5] {
        let npad = (ntok * g).next_multiple_of(8);
        let ldk = seq_len.next_multiple_of(4);
        [hs * npad * 2, hs * ldk * 2, ldk * hs * 2, npad * ldk * 4, ldk * npad * 2]
    }
}

/// The bindings of [`Gpu::record_attn_gemm`]: the three gathers (q/k/v row
/// buffer → q, key cache → keys, value cache → values), the scores
/// (keys, q → scores), the softmax (scores → P) and the output (values, P →
/// att).
pub struct AttnGemmBinds {
    pub stage_q: Bound,
    pub stage_k: Bound,
    pub stage_v: Bound,
    pub scores: Bound,
    pub softmax: Bound,
    pub out: Bound,
}

/// One layer's shape for [`Gpu::record_attn_gemm`] (floats for offsets
/// and strides): `qstride` the q/k/v row, `cache_off` the layer's first
/// cache float, `kv_dim` a cache row, `scale` multiplied into q.
pub struct AttnGemmShape {
    pub hs: usize,
    pub g: usize,
    pub qstride: usize,
    pub kv_dim: usize,
    pub cache_off: usize,
    pub pos: usize,
    pub ntok: usize,
    pub window: usize,
    pub scale: f32,
}

impl Gpu {
    /// Binds [`Gpu::record_attn_gemm`]'s kernels (`[q stage, key stage,
    /// value stage, scores, softmax, out]`) to the q/k/v rows, the caches, the five
    /// buffers of [`Gpu::attn_gemm_sizes`] and the output.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_attn_gemm(&self, k: &[Kernel; 6], qkv: &Buffer, kc: &Buffer, vc: &Buffer, bufs: &[Buffer; 5], att: &Buffer) -> Result<AttnGemmBinds> {
        let [qt, kt, vs, s, pt] = bufs;
        Ok(AttnGemmBinds {
            stage_q: k[0].bind(self, &[qkv, qt])?,
            stage_k: k[1].bind(self, &[kc, kt])?,
            stage_v: k[2].bind(self, &[vc, vs])?,
            scores: k[3].bind(self, &[kt, qt, s])?,
            softmax: k[4].bind(self, &[s, pt])?,
            out: k[5].bind(self, &[vs, pt, att])?,
        })
    }

    /// The six kernels of [`Gpu::bind_attn_gemm`] (`kv16`: the cache in
    /// f16): the scores summed in
    /// f32 (f16 sums of 16 were no faster on the Adreno 830 at 2048 tokens,
    /// 1112 against 1100 ms, and less accurate), the output in f16 sums of
    /// 16 (P ≤ 1).
    pub fn attn_gemm_kernels(&self, kv16: bool) -> Result<[Kernel; 6]> {
        Ok([
            self.attn_stage_kernel(true, false)?,
            self.attn_stage_kernel(true, kv16)?,
            self.attn_stage_kernel(false, kv16)?,
            self.attn_mm_kernel(0, true)?,
            self.attn_softmax_kernel()?,
            self.attn_mm_kernel(1, false)?,
        ])
    }

    /// The decode product for a Q4_0 matrix in [`MatQ4_0T`]'s layout
    /// (`shaders/q4_0_gemv_t.comp`): `out = W x` with x in f32, 64 rows a
    /// workgroup, each split `ks` ways along the blocks (64 · ks threads);
    /// rows, nb and an unused word pushed.
    pub fn q4_0_gemv_t_kernel(&self, ks: u32) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("q4_0_gemv_t"), 4, 12, &[ks])
    }

    /// [`Gpu::q4_0_gemv_t_kernel`] for `nt` tokens at once (each weight word
    /// read once): x holds `nt` rows of nb · 32 values, and the third push
    /// word is the output's row stride. Its bindings and push range are the
    /// one-token kernel's, so it runs on that kernel's bound sets
    /// ([`Recorder::dispatch_as`]).
    pub fn q4_0_gemv_t_n_kernel(&self, ks: u32, nt: u32) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("q4_0_gemv_t"), 4, 12, &[ks, nt])
    }

    /// The split [`Gpu::q4_0_gemv_t_kernel`] takes for a matrix of `rows`:
    /// enough threads for a matrix with few rows to keep the GPU's memory
    /// busy (Adreno 830, plans/next-six.md T5).
    pub fn q4_0_gemv_t_split(rows: usize) -> u32 {
        match rows {
            0..1024 => 8,
            1024..4096 => 4,
            4096..8192 => 2,
            _ => 1,
        }
    }

    /// Gemma 4's per-layer inputs after the projection
    /// (`shaders/ple_finish.comp`): four bindings and `n`, `eps`, `cs` and
    /// `s` pushed.
    pub fn ple_finish_kernel(&self) -> Result<Kernel> {
        Kernel::new(self, crate::spirv!("ple_finish"), 4, 16)
    }
}

impl Gpu {
    /// `out[r] = W[r] · x` for a [`MatQ`] of any format, `reps` times;
    /// `kernel` from [`Gpu::qx_gemv_kernel`] for that format. Returns the
    /// GPU time of all reps in seconds.
    pub fn qx_gemv(&self, kernel: &Kernel, w: &MatQ, x: &Buffer, out: &Buffer, reps: u32) -> Result<f64> {
        assert!(x.size >= w.nb * 32 * 4 && out.size >= w.rows * 4);
        assert_eq!(kernel.spec[4], w.ty, "a kernel for another format");
        let push: Vec<u8> = [w.rows as u32, w.nb as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.run(kernel, &[&w.qs, &w.sc, x, out, x], &push, groups_for(w.rows, 16 * kernel.spec[0] as usize), reps)
    }

    /// The decode shader for matrices of ggml type `ty` (see [`MatQ`]),
    /// with the options of [`Gpu::q4_0_gemv_kernel_fused`].
    pub fn qx_gemv_kernel(&self, ty: u32, rows_per_32: u32, accum: bool, glu: bool, norm: bool) -> Result<Kernel> {
        assert!(!(glu && norm), "a GLU input is not normalized");
        assert!(rows_per_32 > 0 && rows_per_32.is_multiple_of(4));
        assert!([2, 6, 8, 12, 14].contains(&ty), "ggml type {ty} has no GPU kernel");
        if self.info.subgroup_size < 32 || !self.info.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return Err(format!(
                "qx_gemv needs subgroup shuffles and subgroups of at least 32 lanes ({} lanes, {:?})",
                self.info.subgroup_size, self.info.subgroup_ops
            ));
        }
        Kernel::with_spec(self, crate::spirv!("qx_gemv"), 5, 20, &[rows_per_32 / 4, accum.into(), glu.into(), norm.into(), ty, 1])
    }

    /// The decode shader for up to `max_tokens` tokens per dispatch (4 rows
    /// per 32 lanes): each weight is read once for all of them. Pushes
    /// rows, nb, eps (unused), tokens and the output row length (0: rows);
    /// with `glu` each token's x is gate then up. No norm.
    pub fn qx_gemv_n_kernel(&self, ty: u32, accum: bool, glu: bool, max_tokens: u32) -> Result<Kernel> {
        assert!((2..=8).contains(&max_tokens), "2 to 8 tokens");
        assert!([2, 6, 8, 12, 14].contains(&ty), "ggml type {ty} has no GPU kernel");
        if self.info.subgroup_size < 32 || !self.info.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return Err(format!(
                "qx_gemv needs subgroup shuffles and subgroups of at least 32 lanes ({} lanes, {:?})",
                self.info.subgroup_size, self.info.subgroup_ops
            ));
        }
        Kernel::with_spec(self, crate::spirv!("qx_gemv"), 5, 20, &[1, accum.into(), glu.into(), 0, ty, max_tokens])
    }

    /// `out[t][r] = W[r] · x[t]` for `tokens` (at most the kernel's)
    /// activations of a [`MatQ`], with [`Gpu::qx_gemv_n_kernel`], `reps`
    /// times. Returns the GPU time of all reps in seconds.
    pub fn qx_gemv_n(&self, kernel: &Kernel, w: &MatQ, x: &Buffer, tokens: usize, out: &Buffer, reps: u32) -> Result<f64> {
        assert!(tokens >= 1 && tokens <= kernel.spec[5] as usize && x.size >= tokens * w.nb * 32 * 4 && out.size >= tokens * w.rows * 4);
        let push: Vec<u8> = [w.rows as u32, w.nb as u32, 0, tokens as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.run(kernel, &[&w.qs, &w.sc, x, out, x], &push, groups_for(w.rows, 16), reps)
    }

    /// `norm_add_quant.comp`: a post-norm and residual add, the next RMS norm
    /// (`norm`) and the result's 8 bits for an int8 product, in one pass over
    /// rows of `n` values. Bindings x, the product, its gain, the next gain
    /// (bound but unread without `norm`) and xq; `n`, eps and the add's scale
    /// pushed; one workgroup a token.
    pub fn norm_add_quant_kernel(&self, n: usize, norm: bool) -> Result<Kernel> {
        assert!(n.is_multiple_of(32) && n <= 8192, "rows of {n} values");
        Kernel::with_spec(self, crate::spirv!("norm_add_quant"), 5, 12, &[n as u32, norm.into()])
    }

    /// `geglu_quant.comp`: gelu(a) · b (`silu`: silu(a) · b) in 8 bits.
    /// Bindings a, b and xq; n, the strides of a and b, and the tokens
    /// pushed; [`groups_for`] (tokens · n / 32, 64) workgroups.
    pub fn geglu_quant_kernel(&self, silu: bool) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("geglu_quant"), 3, 16, &[silu.into()])
    }

    /// `quant_x.comp`: each token's x (with `glu`, silu(gate) · up) to 8
    /// bits per 32 values, for [`Gpu::qx_gemv_q8_kernel`]. Pushes nb and
    /// tokens.
    pub fn quant_x_kernel(&self, glu: bool) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("quant_x"), 2, 8, &[glu.into()])
    }

    /// [`Gpu::quant_x_kernel`] storing the codes in the order of
    /// [`Gpu::q4_0_gemm_q8_kernel`] (`PAIRS` in `quant_x.comp`).
    pub fn quant_xp_kernel(&self, glu: bool) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("quant_x"), 2, 8, &[glu.into(), 1])
    }

    /// Quantizes `tokens` rows of `nb` 32-value pieces of `x` into `xq`
    /// (48 bytes a piece), `reps` times. Returns the GPU time.
    pub fn quant_x(&self, kernel: &Kernel, x: &Buffer, nb: usize, tokens: usize, xq: &Buffer, reps: u32) -> Result<f64> {
        let glu = kernel.spec[0] != 0;
        assert!(x.size >= tokens * nb * 32 * 4 * if glu { 2 } else { 1 } && xq.size >= tokens * nb * 48);
        let push: Vec<u8> = [nb as u32, tokens as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.run(kernel, &[x, xq], &push, groups_for(tokens * nb, 64), reps)
    }

    /// `qx_gemv_q8.comp`: the few-token product of [`Gpu::qx_gemv_n_kernel`]
    /// with x quantized by [`Gpu::quant_x`] and int8 dot products, for up
    /// to `max_tokens` tokens (1 to 12: the depth decoder's 12 slots). Needs
    /// [`Info::int_dot`]. Pushes rows, nb, tokens and the output row length
    /// (0: rows).
    pub fn qx_gemv_q8_kernel(&self, ty: u32, accum: bool, max_tokens: u32) -> Result<Kernel> {
        self.qx_gemv_q8_lanes_kernel(ty, accum, max_tokens, 32)
    }

    /// The lanes [`Gpu::qx_gemv_q8_lanes_kernel`] should give a row of `nb`
    /// pieces: 16 where 32 would leave half of them idle in the last round.
    pub fn qx_gemv_q8_lanes(nb: usize) -> u32 {
        if (1..=16).contains(&(nb % 32)) { 16 } else { 32 }
    }

    /// [`Gpu::qx_gemv_q8_kernel`] with `lanes` (16 or 32) lanes to 4 rows; a
    /// workgroup is 512 / `lanes` rows.
    pub fn qx_gemv_q8_lanes_kernel(&self, ty: u32, accum: bool, max_tokens: u32, lanes: u32) -> Result<Kernel> {
        assert!(lanes == 16 || lanes == 32);
        assert!((1..=12).contains(&max_tokens), "1 to 12 tokens");
        assert!([2, 6, 8, 12, 14, 41].contains(&ty), "ggml type {ty} has no GPU kernel");
        if !self.info.int_dot {
            return Err("qx_gemv_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        if self.info.subgroup_size < 32 || !self.info.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return Err(format!(
                "qx_gemv_q8 needs subgroup shuffles and subgroups of at least 32 lanes ({} lanes, {:?})",
                self.info.subgroup_size, self.info.subgroup_ops
            ));
        }
        Kernel::with_spec(self, crate::spirv!("qx_gemv_q8"), 4, 16, &[accum.into(), ty, max_tokens, lanes])
    }

    /// `out[t][r] = W[r] · x[t]` for `tokens` quantized activations `xq`
    /// of a [`MatQ`], `reps` times. Returns the GPU time.
    pub fn qx_gemv_q8(&self, kernel: &Kernel, w: &MatQ, xq: &Buffer, tokens: usize, out: &Buffer, reps: u32) -> Result<f64> {
        assert!(tokens >= 1 && tokens <= kernel.spec[2] as usize && xq.size >= tokens * w.nb * 48 && out.size >= tokens * w.rows * 4);
        assert_eq!(kernel.spec[1], w.ty, "a kernel for another format");
        let push: Vec<u8> = [w.rows as u32, w.nb as u32, tokens as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.run(kernel, &[&w.qs, &w.sc, xq, out], &push, groups_for(w.rows, 512 / kernel.spec[3] as usize), reps)
    }
}

impl Gpu {
    /// `out[t][r] = W[r] · x[t]` for a [`MatQ`] of any format and `tokens`
    /// activations, `reps` times; `kernel` from [`Gpu::qx_gemm_kernel`].
    /// Each token's row of `out` is `ostride` floats long (0: the matrix's
    /// rows). Returns the GPU time of all reps.
    pub fn qx_gemm(&self, kernel: &Kernel, w: &MatQ, x: &Buffer, tokens: usize, out: &Buffer, ostride: usize, reps: u32) -> Result<f64> {
        assert!(x.size >= tokens * w.nb * 32 * 4 && out.size >= tokens * ostride.max(w.rows) * 4);
        assert_eq!(kernel.spec[2], w.ty, "a kernel for another format");
        let push: Vec<u8> = [w.rows as u32, w.nb as u32, tokens as u32, ostride as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let [gx, gy] = [w.rows.div_ceil(64) as u32, tokens.div_ceil(64) as u32];
        assert!(gx <= 65535 && gy <= 65535, "too many rows or tokens for one dispatch");
        self.run(kernel, &[&w.qs, &w.sc, x, out], &push, [gx, gy, 1], reps)
    }

    /// The prefill shader for matrices of ggml type `ty` (see [`MatQ`]),
    /// with `accum` and `glu` as in [`Gpu::q4_0_gemm_kernel_fused`].
    pub fn qx_gemm_kernel(&self, ty: u32, accum: bool, glu: bool) -> Result<Kernel> {
        assert!([2, 6, 8, 12, 14].contains(&ty), "ggml type {ty} has no GPU kernel");
        Kernel::with_spec(self, crate::spirv!("qx_gemm"), 4, 16, &[accum.into(), glu.into(), ty])
    }
}

impl Gpu {
    /// `out[t][r] = W[r] · x[t]` for `tokens` activations (row-major in
    /// `x`, `out` is tokens × rows), `reps` times; `kernel` from
    /// [`Gpu::q4_0_gemm_kernel`]. Returns the GPU time of all reps.
    pub fn q4_0_gemm(&self, kernel: &Kernel, w: &MatQ4_0, x: &Buffer, tokens: usize, out: &Buffer, reps: u32) -> Result<f64> {
        assert!(x.size >= tokens * w.nb * 32 * 4 && out.size >= tokens * w.rows * 4);
        let push: Vec<u8> = [w.rows as u32, w.nb as u32, tokens as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        // Tiles of 64 rows × 64 tokens.
        let [gx, gy] = [w.rows.div_ceil(64) as u32, tokens.div_ceil(64) as u32];
        assert!(gx <= 65535 && gy <= 65535, "too many rows or tokens for one dispatch");
        self.run(kernel, &[&w.qs, &w.d, x, out], &push, [gx, gy, 1], reps)
    }

    /// The prefill shader (tiles in shared memory; see the shader).
    pub fn q4_0_gemm_kernel(&self) -> Result<Kernel> {
        self.q4_0_gemm_kernel_fused(false, false)
    }

    /// [`Gpu::q4_0_gemm_kernel`] with `accum` (`out += X Wᵀ`) and `glu`
    /// (X's rows are gate then up, multiplied as silu(gate) · up), as for
    /// [`Gpu::q4_0_gemv_kernel_fused`].
    pub fn q4_0_gemm_kernel_fused(&self, accum: bool, glu: bool) -> Result<Kernel> {
        Kernel::with_spec(self, crate::spirv!("q4_0_gemm"), 4, 12, &[accum.into(), glu.into()])
    }
}

/// A Q4_0 matrix in the layout `shaders/q4_0_gemm_h.comp` reads: rows
/// rounded up to a multiple of 4 (`rows4`, zero weights past `rows`);
/// word h of block b of row r (8 inputs, one nibble each, input 8h + j in
/// bits 4j..) at u32 `(4b + h) · rows4 + r`, the f16 scales at
/// `b · rows4 + r`. Neighbouring rows are neighbouring words, so the
/// threads of a workgroup read memory in one sweep.
pub struct MatQ4_0T {
    pub q: Buffer,
    pub d: Buffer,
    pub rows: usize,
    pub nb: usize,
}

impl MatQ4_0T {
    /// Uploads `blocks` (row-major, `rows` rows).
    pub fn new(gpu: &Gpu, blocks: &[BlockQ4_0], rows: usize) -> Result<MatQ4_0T> {
        assert!(rows > 0 && blocks.len().is_multiple_of(rows));
        let nb = blocks.len() / rows;
        let rows4 = rows.div_ceil(4) * 4;
        let mut q = gpu.buffer(nb * 4 * rows4 * 4)?;
        let mut d = gpu.buffer(nb * rows4 * 2)?;
        let (qv, dv) = (q.as_mut_slice::<u32>(), d.as_mut_slice::<u16>());
        qv.fill(0);
        dv.fill(0);
        for r in 0..rows {
            for b in 0..nb {
                let blk = &blocks[r * nb + b];
                dv[b * rows4 + r] = blk.d;
                // Input i of the block: byte i's low nibble for i < 16,
                // byte i - 16's high nibble after.
                let nib = |i: usize| if i < 16 { blk.qs[i] & 15 } else { blk.qs[i - 16] >> 4 } as u32;
                for h in 0..4 {
                    qv[(4 * b + h) * rows4 + r] = (0..8).map(|j| nib(8 * h + j) << (4 * j)).sum();
                }
            }
        }
        Ok(MatQ4_0T { q, d, rows, nb })
    }
}

impl Gpu {
    /// The f16 prefill shader (`shaders/q4_0_gemm_h.comp`); with `accum`
    /// it adds to `out`. Needs [`Info::fp16`].
    pub fn q4_0_gemm_h_kernel(&self, accum: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("q4_0_gemm_h needs fp16 arithmetic and 16-bit storage buffers".into());
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemm_h"), 4, 16, &[accum.into()])
    }

    /// [`Gpu::q4_0_gemm_h_kernel`] with the activations (binding 2) as a
    /// texel buffer (`shaders/q4_0_gemm_ht.comp`): the texture path, as
    /// llama.cpp's Adreno kernel reads them.
    pub fn q4_0_gemm_ht_kernel(&self, accum: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("q4_0_gemm_ht needs fp16 arithmetic and 16-bit storage buffers".into());
        }
        Kernel::with_texel(self, crate::spirv!("q4_0_gemm_ht"), 4, 16, &[accum.into()], &[2])
    }

    /// `q4_0_gemm_q8.comp`: the prefill product of [`Gpu::q4_0_gemm_h_kernel`]
    /// with the activations quantized to 8 bits by [`Gpu::quant_xp_kernel`]
    /// and int8 dot products. Same buffers, same pushes. Needs
    /// [`Info::int_dot`].
    pub fn q4_0_gemm_q8_kernel(&self, accum: bool) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("q4_0_gemm_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemm_q8"), 4, 16, &[accum.into()])
    }

    /// `q4_0_gemm_q8_t.comp`: [`Gpu::q4_0_gemm_q8_kernel`]'s product (its
    /// buffers and pushes, no accumulation) with the weights unpacked a
    /// word at a time (`stream`) and/or 16 tokens a thread (`nt`, else 8);
    /// dispatch [`Gpu::gemm_q8_groups`].
    pub fn q4_0_gemm_q8_t_kernel(&self, stream: bool, nt: u32) -> Result<Kernel> {
        assert!(nt == 8 || nt == 16, "{nt} tokens a thread");
        if !self.info.int_dot {
            return Err("q4_0_gemm_q8_t needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemm_q8_t"), 4, 16, &[stream.into(), nt])
    }

    /// The workgroups of `q4_0_gemm_q8.comp` (`nt` 8) or
    /// `q4_0_gemm_q8_t.comp` at `nt` tokens a thread: 64 threads of
    /// 32 / nt rows.
    pub fn gemm_q8_groups(rows: usize, tokens: usize, nt: usize) -> [u32; 3] {
        [rows.div_ceil(64 * (32 / nt)) as u32, tokens.div_ceil(nt) as u32, 1]
    }

    /// The few-row product in int8 (`shaders/q4_0_gemv_t_q8.comp`): `nt`
    /// tokens of x quantized with PAIRS against a [`MatQT`] Q4_0 matrix, a
    /// thread a row split `ks` ways; [`Gpu::q4_0_gemm_q8_kernel`]'s bindings
    /// and push range, so it runs on that kernel's bound sets
    /// ([`Recorder::dispatch_as`]). Push: rows, nb, the output's row stride,
    /// an unused word.
    pub fn q4_0_gemv_t_q8_kernel(&self, ks: u32, nt: u32) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("q4_0_gemv_t_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemv_t_q8"), 4, 16, &[ks, nt])
    }

    /// The few-row Q8_0 product on the transposed layout (`shaders/q8_0_gemv_t_q8.comp`): `nt` tokens of x
    /// quantized to 8 bits (`quant_x.comp`'s plain order) against a [`MatQT`] Q8_0 matrix, a thread a row, `wg` rows
    /// and `ks` splits a workgroup, `bc` pieces of x staged together; with `accum` it adds to `out`. Push: rows, nb,
    /// tokens (at most `nt`) and the output's row stride (0: rows). Dispatch ceil(rows / `wg`). Needs
    /// [`Info::int_dot`].
    pub fn q8_0_gemv_t_q8_kernel(&self, accum: bool, ks: u32, nt: u32, bc: u32, wg: u32) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("q8_0_gemv_t_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        assert!((1..=12).contains(&nt), "1 to 12 tokens");
        assert!((1..=32).contains(&bc), "1 to 32 pieces staged");
        assert!((16..=256).contains(&wg) && wg.is_power_of_two(), "16 to 256 rows a workgroup, a power of two");
        assert!(wg * ks <= 1024, "at most 1024 threads a workgroup");
        Kernel::with_spec(self, crate::spirv!("q8_0_gemv_t_q8"), 4, 16, &[ks, nt, accum.into(), bc, wg])
    }

    /// [`Gpu::q4_0_gemv_t_q8_kernel`] with a thread taking 4 rows
    /// (`shaders/q4_0_gemv_t4_q8.comp`: 16-byte weight loads, 256 rows a
    /// workgroup; dispatch ceil(rows / 256)): faster for tall matrices,
    /// slower where 256-row workgroups leave the GPU too few (Adreno 830,
    /// LFM3-Duplex: gate/up 8.9 → 7.8 ms, down 4.8 → 8.4). Same bindings
    /// and push.
    pub fn q4_0_gemv_t4_q8_kernel(&self, ks: u32, nt: u32) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("q4_0_gemv_t4_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        Kernel::with_spec(self, crate::spirv!("q4_0_gemv_t4_q8"), 4, 16, &[ks, nt])
    }

    /// Records the quantization of `tokens` rows of `cols` activations
    /// (`quant_x.comp`), the int8 counterpart of [`Gpu::record_f16t`].
    pub fn record_quant_x(r: &mut Recorder, t: &Bound, cols: usize, tokens: usize) {
        r.dispatch(t, &push_u32(&[(cols / 32) as u32, tokens as u32]), groups_for(tokens * (cols / 32), 64));
    }

    /// Its activations' transpose to f16 (`shaders/to_f16t.comp`); with
    /// `glu`, from gate and up rows as silu(gate) · up.
    pub fn to_f16t_kernel(&self, glu: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("to_f16t needs fp16 arithmetic and 16-bit storage buffers".into());
        }
        Kernel::with_spec(self, crate::spirv!("to_f16t"), 2, 12, &[glu.into()])
    }

    /// Tokens per row of the transposed activations: a multiple of 8.
    pub fn f16t_pad(tokens: usize) -> usize {
        tokens.div_ceil(8) * 8
    }

    /// Records `out[t][r] = W[r] · x[t]` for `tokens` rows of `x`
    /// (f32, `w.nb` · 32 each): the transpose into `xt` (at least
    /// `w.nb · 32 · f16t_pad(tokens) · 2` bytes), a barrier, the product.
    pub fn record_q4_0_gemm_h(r: &mut Recorder, t: &Bound, mm: &Bound, w: &MatQ4_0T, tokens: usize) {
        Gpu::record_f16t(r, t, w.nb * 32, tokens);
        r.barrier();
        Gpu::record_q4_0_gemm_h_mm(r, mm, w, tokens);
    }

    /// Records the transpose of `tokens` rows of `cols` activations to f16
    /// (`to_f16t.comp`).
    pub fn record_f16t(r: &mut Recorder, t: &Bound, cols: usize, tokens: usize) {
        let npad = Gpu::f16t_pad(tokens);
        r.dispatch(t, &push_u32(&[cols as u32, tokens as u32, npad as u32]), [cols as u32, npad.div_ceil(64) as u32, 1]);
    }

    /// Records the product alone, from activations already transposed.
    pub fn record_q4_0_gemm_h_mm(r: &mut Recorder, mm: &Bound, w: &MatQ4_0T, tokens: usize) {
        let npad = Gpu::f16t_pad(tokens);
        r.dispatch(mm, &push_u32(&[w.rows as u32, w.nb as u32, tokens as u32, npad as u32]), [w.rows.div_ceil(256) as u32, (npad / 8) as u32, 1]);
    }

    /// [`Gpu::record_q4_0_gemm_h`] run once on its own, plus the product
    /// `reps` more times; returns the GPU time of one product (the
    /// median of those reps' stamps, or of the one if `reps` is 0).
    pub fn q4_0_gemm_h(&self, t: &Kernel, mm: &Kernel, w: &MatQ4_0T, x: &Buffer, xt: &Buffer, tokens: usize, out: &Buffer, reps: u32) -> Result<f64> {
        let npad = Gpu::f16t_pad(tokens);
        assert!(x.size >= tokens * w.nb * 32 * 4 && xt.size >= w.nb * 32 * npad * 2 && out.size >= tokens * w.rows * 4);
        let (tb, mb) = (t.bind(self, &[x, xt])?, mm.bind(self, &[&w.q, &w.d, xt, out])?);
        let cmds = self.record_timed(|r| {
            Gpu::record_q4_0_gemm_h(r, &tb, &mb, w, tokens);
            r.barrier();
            r.stamp();
            let push: Vec<u8> = [w.rows as u32, w.nb as u32, tokens as u32, npad as u32].iter().flat_map(|x| x.to_le_bytes()).collect();
            for _ in 0..reps {
                r.dispatch(&mb, &push, [w.rows.div_ceil(256) as u32, (npad / 8) as u32, 1]);
                r.barrier();
                r.stamp();
            }
        })?;
        self.submit(&cmds, false)?;
        let st = self.stamps(&cmds)?;
        let mut each: Vec<f64> = st.windows(2).skip(1).map(|w| w[1] - w[0]).collect();
        if each.is_empty() {
            return Ok(st[1]);
        }
        each.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(each[each.len() / 2])
    }
}

fn push_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A matrix in any format of a llama.cpp Q4_K_M file in the layout
/// `shaders/qx_gemm_h.comp` reads (see there): per 32-value piece of a
/// row, [`MatQT::words`] u32 words and f16 scales, row-interleaved as in
/// [`MatQ4_0T`]. The K-quants' scales are multiplied out per piece (a
/// Q4_K piece's d · scale and dmin · min, a Q6_K piece's two d · scale),
/// so its scales take 1 bit a weight against the file's 0.19.
pub struct MatQT {
    /// ggml's type id (the shader's FMT).
    pub ty: u32,
    pub q: Buffer,
    pub s: Buffer,
    pub rows: usize,
    /// 32-value pieces per row.
    pub nb: usize,
}

impl MatQT {
    /// Words and f16 scales per piece of format `ty`.
    pub fn words(ty: u32) -> (usize, usize) {
        match ty {
            2 => (4, 1),
            6 => (5, 1),
            8 => (8, 1),
            12 => (4, 2),
            14 => (6, 2),
            _ => panic!("ggml type {ty} has no GPU kernel"),
        }
    }

    /// Uploads `w` (`rows` rows, row-major blocks).
    pub fn new(gpu: &Gpu, w: &Weight, rows: usize) -> Result<MatQT> {
        MatQT::build(gpu, w, rows, false)
    }

    /// [`MatQT::new`] for `qx_gemm_q8.comp`: the high bits of Q5_0 and Q6_K
    /// and the bytes of Q8_0 in the order of the pairs of 8 values
    /// `quant_x.comp` (PAIRS) stores, as that shader's header says.
    pub fn new_paired(gpu: &Gpu, w: &Weight, rows: usize) -> Result<MatQT> {
        MatQT::build(gpu, w, rows, true)
    }

    fn build(gpu: &Gpu, w: &Weight, rows: usize, paired: bool) -> Result<MatQT> {
        let (ty, pieces) = match w {
            Weight::Q4_0(b) => (2, b.len()),
            Weight::Q5_0(b) => (6, b.len()),
            Weight::Q8_0(b) => (8, b.len()),
            Weight::Q4_K(b) => (12, 8 * b.len()),
            Weight::Q6_K(b) => (14, 8 * b.len()),
            _ => return Err(format!("{} matrices are not supported on the GPU", w.format_name())),
        };
        assert!(rows > 0 && pieces.is_multiple_of(rows));
        let nb = pieces / rows;
        let rows4 = rows.div_ceil(4) * 4;
        let (nw, ns) = MatQT::words(ty);
        let (mut q, mut s) = (gpu.buffer(nb * nw * rows4 * 4)?, gpu.buffer(nb * ns * rows4 * 2)?);
        let (qv, sv) = (q.as_mut_slice::<u32>(), s.as_mut_slice::<u16>());
        qv.fill(0);
        sv.fill(0);
        // Piece i (= row · nb + piece of the row): its words and scales.
        let mut put = |i: usize, words: &[u32], scales: &[u16]| {
            let (r, b) = (i / nb, i % nb);
            words.iter().enumerate().for_each(|(h, &v)| qv[(nw * b + h) * rows4 + r] = v);
            scales.iter().enumerate().for_each(|(k, &v)| sv[(ns * b + k) * rows4 + r] = v);
        };
        // The low 4 bits of 32 values as 4 words, value 8h + j in bits 4j
        // of word h.
        let nib = |v: &dyn Fn(usize) -> u8| -> [u32; 4] { std::array::from_fn(|h| (0..8).map(|j| ((v(8 * h + j) & 15) as u32) << (4 * j)).sum()) };
        // Value k of a Q4_0 / Q5_0 block's nibbles: byte k's low nibble,
        // then byte k − 16's high one.
        let lo_hi = |qs: &[u8; 16], k: usize| if k < 16 { qs[k] & 15 } else { qs[k - 16] >> 4 };
        let half = quant::f32_to_f16;
        match w {
            Weight::Q4_0(b) => b.iter().enumerate().for_each(|(i, b)| put(i, &nib(&|k| lo_hi(&b.qs, k)), &[b.d])),
            Weight::Q5_0(b) => b.iter().enumerate().for_each(|(i, b)| {
                let n = nib(&|k| lo_hi(&b.qs, k));
                let qh = u32::from_le_bytes(b.qh);
                // Paired: nibble 2h the fifth bits of values 8h + 0, 2, 4, 6
                // (bit i: value 8h + 2i), nibble 2h + 1 of 8h + 1, 3, 5, 7.
                let qh = if paired { (0..32).fold(0u32, |a, v| a | (qh >> v & 1) << (8 * (v / 8) + 4 * (v % 2) + (v % 8) / 2)) } else { qh };
                put(i, &[n[0], n[1], n[2], n[3], qh], &[b.d]);
            }),
            Weight::Q8_0(b) => b.iter().enumerate().for_each(|(i, b)| {
                // Paired: word 2g the values 8g + 0, 2, 4, 6, word 2g + 1 the odd ones.
                let at = |h: usize, j: usize| if paired { 8 * (h / 2) + 2 * j + h % 2 } else { 4 * h + j };
                let words: [u32; 8] = std::array::from_fn(|h| u32::from_le_bytes(std::array::from_fn(|j| b.qs[at(h, j)] as u8)));
                put(i, &words, &[b.d]);
            }),
            Weight::Q4_K(b) => b.iter().enumerate().for_each(|(k, b)| {
                let (v, d, dmin) = (quant::q4_k_values(b), quant::f16_to_f32(b.d), quant::f16_to_f32(b.dmin));
                for j in 0..8 {
                    let (sc, m) = quant::q4_k_scale_min(&b.scales, j);
                    put(8 * k + j, &nib(&|e| v[32 * j + e]), &[half(d * sc as f32), half(dmin * m as f32)]);
                }
            }),
            Weight::Q6_K(b) => b.iter().enumerate().for_each(|(k, b)| {
                // 0..63: four low bits, two high.
                let (v, d) = (quant::q6_k_values(b).map(|v| (v + 32) as u8), quant::f16_to_f32(b.d));
                for j in 0..8 {
                    let p = &v[32 * j..32 * j + 32];
                    let n = nib(&|e| p[e]);
                    let high = |g: usize| (0..16).fold(0u32, |h, l| h | ((p[16 * g + l] >> 4) as u32) << (2 * l));
                    // Paired: byte 2h the high bits of values 8h + 0, 2, 4, 6
                    // (value 8h + 2i in bits 2i), byte 2h + 1 of the odd ones.
                    let paired_high = |w: usize| {
                        (0..2).flat_map(|hh| [0, 1].map(|o| (hh, o))).fold(0u32, |a, (hh, o)| {
                            let h = 2 * w + hh;
                            let byte = (0..4).fold(0u32, |x, i| x | ((p[8 * h + 2 * i + o] >> 4) as u32) << (2 * i));
                            a | byte << (8 * (2 * hh + o))
                        })
                    };
                    let (h0, h1) = if paired { (paired_high(0), paired_high(1)) } else { (high(0), high(1)) };
                    put(8 * k + j, &[n[0], n[1], n[2], n[3], h0, h1], &[half(d * b.scales[2 * j] as f32), half(d * b.scales[2 * j + 1] as f32)]);
                }
            }),
            _ => unreachable!(),
        }
        Ok(MatQT { ty, q, s, rows, nb })
    }
}

impl Gpu {
    /// `qx_gemm_q8.comp`: the prefill product for matrices of ggml type `ty`
    /// (a [`MatQT::new_paired`]) with the activations quantized to 8 bits by
    /// [`Gpu::quant_xp_kernel`] and int8 dot products; the buffers and
    /// pushes of [`Gpu::qx_gemm_h_kernel`]. Needs [`Info::int_dot`].
    pub fn qx_gemm_q8_kernel(&self, ty: u32, accum: bool) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("qx_gemm_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        MatQT::words(ty);
        Kernel::with_spec(self, crate::spirv!("qx_gemm_q8"), 4, 20, &[accum.into(), ty])
    }

    /// `qx_gemv_t_q8.comp`: the decode product of a [`MatQT::new_paired`] of
    /// ggml type `ty` with x quantized by [`Gpu::quant_xp_kernel`], a thread
    /// 4 rows, `wg` × `ks` threads a workgroup (each row's pieces split `ks`
    /// ways). [`Gpu::qx_gemm_q8_kernel`]'s bindings and push range, so it
    /// runs on that kernel's bound sets ([`Recorder::dispatch_as`]). Needs
    /// [`Info::int_dot`].
    pub fn qx_gemv_t_q8_kernel(&self, ty: u32, (wg, ks): (u32, u32)) -> Result<Kernel> {
        if !self.info.int_dot {
            return Err("qx_gemv_t_q8 needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        assert!(wg > 0 && ks > 0 && wg * ks <= 1024, "at most 1024 threads a workgroup");
        MatQT::words(ty);
        Kernel::with_spec(self, crate::spirv!("qx_gemv_t_q8"), 4, 20, &[ty, ks, wg])
    }

    /// The `(wg, ks)` [`Gpu::qx_gemv_t_q8_kernel`] takes for a matrix of
    /// `rows`: the threads a matrix gets stay near
    /// [`Gpu::q4_0_gemv_t_split`]'s, with 4 rows a thread.
    pub fn qx_gemv_t_split(rows: usize) -> (u32, u32) {
        match rows {
            0..1024 => (8, 16),
            1024..4096 => (16, 16),
            4096..8192 => (32, 4),
            _ => (64, 1),
        }
    }

    /// The push constants and workgroups of [`Gpu::qx_gemv_t_q8_kernel`] for
    /// `w`, `wg` as the kernel was made with.
    pub fn qx_gemv_t_dispatch(rows: usize, nb: usize, wg: u32) -> (Vec<u8>, [u32; 3]) {
        (push_u32(&[rows as u32, nb as u32, 1, 1, 0]), [rows.div_ceil(4 * wg as usize) as u32, 1, 1])
    }

    /// The f16 prefill shader for matrices of ggml type `ty`
    /// (`shaders/qx_gemm_h.comp`, a [`MatQT`]); with `accum` it adds to
    /// `out`. Its input is transposed by [`Gpu::to_f16t_kernel`]. Needs
    /// [`Info::fp16`].
    pub fn qx_gemm_h_kernel(&self, ty: u32, accum: bool) -> Result<Kernel> {
        if !self.info.fp16 {
            return Err("qx_gemm_h needs fp16 arithmetic and 16-bit storage buffers".into());
        }
        MatQT::words(ty);
        Kernel::with_spec(self, crate::spirv!("qx_gemm_h"), 4, 20, &[accum.into(), ty])
    }

    /// Records the product from activations already transposed by
    /// [`Gpu::record_f16t`]; each token's row of `out` is `ostride` floats
    /// long (0: the matrix's rows).
    pub fn record_qx_gemm_h(r: &mut Recorder, mm: &Bound, w: &MatQT, tokens: usize, ostride: usize) {
        let npad = Gpu::f16t_pad(tokens);
        r.dispatch(
            mm,
            &push_u32(&[w.rows as u32, w.nb as u32, tokens as u32, npad as u32, ostride as u32]),
            [w.rows.div_ceil(256) as u32, (npad / 8) as u32, 1],
        );
    }

    /// The transpose and the product once, then the product `reps` more
    /// times; returns the GPU time of one product as
    /// [`Gpu::q4_0_gemm_h`] does.
    pub fn qx_gemm_h(&self, t: &Kernel, mm: &Kernel, w: &MatQT, x: &Buffer, xt: &Buffer, tokens: usize, out: &Buffer, reps: u32) -> Result<f64> {
        let npad = Gpu::f16t_pad(tokens);
        assert!(x.size >= tokens * w.nb * 32 * 4 && xt.size >= w.nb * 32 * npad * 2 && out.size >= tokens * w.rows * 4);
        assert_eq!(mm.spec[1], w.ty, "a kernel for another format");
        let (tb, mb) = (t.bind(self, &[x, xt])?, mm.bind(self, &[&w.q, &w.s, xt, out])?);
        let cmds = self.record_timed(|r| {
            Gpu::record_f16t(r, &tb, w.nb * 32, tokens);
            r.barrier();
            Gpu::record_qx_gemm_h(r, &mb, w, tokens, 0);
            r.barrier();
            r.stamp();
            for _ in 0..reps {
                Gpu::record_qx_gemm_h(r, &mb, w, tokens, 0);
                r.barrier();
                r.stamp();
            }
        })?;
        self.submit(&cmds, false)?;
        let st = self.stamps(&cmds)?;
        let mut each: Vec<f64> = st.windows(2).skip(1).map(|w| w[1] - w[0]).collect();
        if each.is_empty() {
            return Ok(st[1]);
        }
        each.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(each[each.len() / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's Q4_0 blocks as written by tools/gen_quant.py: 18 bytes
    /// each, f16 scale first.
    fn read_q4_0(path: &std::path::Path) -> Vec<BlockQ4_0> {
        let bytes = std::fs::read(path).unwrap();
        bytes.as_chunks::<18>().0.iter().map(|c| BlockQ4_0 { d: u16::from_le_bytes([c[0], c[1]]), qs: c[2..].try_into().unwrap() }).collect()
    }

    /// The copy shader copies (a buffer round trip through the GPU: setup,
    /// mapping, bindings, push constants and barriers all have to work).
    /// Skipped where there is no Vulkan GPU (e.g. a PC without drivers).
    #[test]
    fn copy_shader_copies() {
        let Ok(gpu) = Gpu::new() else { return };
        let k = Kernel::new(&gpu, crate::spirv!("copy"), 2, 4).unwrap();
        let n = 1000 * 4 + 3; // not a multiple of the workgroup
        let mut a = gpu.buffer(n * 4).unwrap();
        let mut b = gpu.buffer(n * 4).unwrap();
        a.as_mut_slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = i as f32 * 0.5);
        b.as_mut_slice::<f32>().fill(-1.0);
        gpu.run(&k, &[&a, &b], &((n / 4) as u32).to_le_bytes(), [3, 1, 1], 2).unwrap();
        let (a, b) = (a.as_slice::<f32>(), b.as_slice::<f32>());
        assert_eq!(&b[..n / 4 * 4], &a[..n / 4 * 4]);
        assert_eq!(&b[n / 4 * 4..], &[-1.0; 3], "past n4 vec4s nothing is written");
    }

    /// The Q4_0 GEMV shader on llama.cpp's own Q4_0 bytes (`w_q4_0.bin`)
    /// against dequant(W) @ x in float64 (`out_q4_0_a`, tools/gen_quant.py).
    #[test]
    fn q4_0_gemv_matches_reference() {
        let Some(root) = crate::testutil::golden("quant") else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let ks: Vec<Kernel> = [4, 8, 12].map(|r| gpu.q4_0_gemv_kernel(r).unwrap()).into();
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            cases += 1;
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (_, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out_q4_0_a.npy"));
            let blocks = read_q4_0(&dir.join("w_q4_0.bin"));
            let w = MatQ4_0::new(&gpu, &blocks, ws[0]).unwrap();
            let mut x = gpu.buffer(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>().copy_from_slice(&xv);
            let mut out = gpu.buffer(ws[0] * 4).unwrap();
            for k in &ks {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                gpu.q4_0_gemv(k, &w, &x, &out, 1).unwrap();
                let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..ws[0]], &want);
                assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{} R={}: rel {rel:.2e}", dir.display(), 4 * k.spec[0]);
            }
        }
        assert!(cases >= 12, "only {cases} golden cases");
    }

    /// The multi-format decode shader on llama.cpp's bytes against
    /// X @ dequant(W)ᵀ in float64: Q4_0, Q5_0, Q8_0 from llama.cpp's
    /// quantizers (`quant/`), Q4_K and Q6_K random blocks dequantized by
    /// the gguf package (`quant_k/`), every token of x in turn.
    #[test]
    fn qx_gemv_matches_reference() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let mut cases = 0;
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_a.npy")));
            let cols = *xs.last().unwrap();
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            let mut x = gpu.buffer(cols * 4).unwrap();
            let mut out = gpu.buffer(rows * 4).unwrap();
            for r in [4, 8] {
                let k = gpu.qx_gemv_kernel(m.ty, r, false, false, false).unwrap();
                // quant/ has x as one vector and out as [rows]; quant_k/ has
                // tokens × cols and tokens × rows.
                for (t, x_t) in xv.chunks_exact(cols).enumerate() {
                    x.as_mut_slice::<f32>().copy_from_slice(x_t);
                    out.as_mut_slice::<f32>().fill(f32::NAN);
                    gpu.qx_gemv(&k, &m, &x, &out, 1).unwrap();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..rows], &want[t * rows..(t + 1) * rows]);
                    assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name} R={r} token {t}: rel {rel:.2e}", dir.display());
                }
            }
            // The transposed layout's decode GEMV (`q4_0_gemv_t.comp`).
            if let Weight::Q4_0(blocks) = &w {
                let mt = MatQ4_0T::new(&gpu, blocks, rows).unwrap();
                let push: Vec<u8> = [rows as u32, (cols / 32) as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
                let groups = [rows.div_ceil(64) as u32, 1, 1];
                for ks in [1, 2, 4, 8] {
                    let k = gpu.q4_0_gemv_t_kernel(ks).unwrap();
                    for (t, x_t) in xv.chunks_exact(cols).enumerate() {
                        x.as_mut_slice::<f32>().copy_from_slice(x_t);
                        out.as_mut_slice::<f32>().fill(f32::NAN);
                        gpu.run(&k, &[&mt.q, &mt.d, &x, &out], &push, groups, 1).unwrap();
                        let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..rows], &want[t * rows..(t + 1) * rows]);
                        assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name} transposed gemv KS={ks} token {t}: rel {rel:.2e}", dir.display());
                    }
                }
            }
        };
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        assert!(cases >= 21, "only {cases} golden cases");
    }

    /// The decode shader for several tokens at once (`qx_gemv_n_kernel`,
    /// up to 8 per dispatch) on the batch goldens, as the prefill shaders:
    /// each run of up to 8 tokens against X @ dequant(W)ᵀ in float64.
    /// (`MatQ4_0` holds the same bytes as `MatQ`'s Q4_0, so the model binds
    /// either.)
    #[test]
    fn qx_gemv_n_matches_reference() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let mut cases = 0;
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_a.npy")));
            let (tokens, cols) = (xs[0], xs[1]);
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            for nt in [2, 3, 8] {
                let k = gpu.qx_gemv_n_kernel(m.ty, false, false, nt).unwrap();
                for t0 in (0..tokens).step_by(nt as usize) {
                    let n = (tokens - t0).min(nt as usize);
                    let mut x = gpu.buffer(n * cols * 4).unwrap();
                    x.as_mut_slice::<f32>().copy_from_slice(&xv[t0 * cols..(t0 + n) * cols]);
                    let out = gpu.buffer(n * rows * 4).unwrap();
                    gpu.qx_gemv_n(&k, &m, &x, n, &out, 1).unwrap();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..n * rows], &want[t0 * rows..(t0 + n) * rows]);
                    assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name}, {nt} a dispatch, tokens {t0}..{}: rel {rel:.2e}", dir.display(), t0 + n);
                }
            }
        };
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// The int8 products on any target (the phone included; the test below
    /// needs Python): x's Q8_0 blocks as gguf-py wrote them (`x_q8_0.bin`)
    /// are laid out as `quant_x.comp` would, plain for `qx_gemv_q8.comp`
    /// (all five formats, 1, 3 and 8 tokens a dispatch) and in nibble-pair
    /// order for `q4_0_gemm_q8.comp` (plain and accumulating), and the
    /// products are compared with the goldens' `out_*_b.npy`
    /// (dequant(X_q8_0) @ dequant(W)ᵀ); `quant_x.comp`'s own codes are
    /// compared with gguf-py's.
    #[test]
    fn int8_products_match_goldens() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        if !gpu.info.int_dot {
            return;
        }
        // x_q8_0.bin as 48-byte pieces: the 32 codes (value order, or for
        // `paired` the even/odd words of each group of 8), d as f32, and
        // the sums of the codes of values 0–15 and 16–31.
        let pieces = |dir: &std::path::Path, tokens: usize, nb: usize, paired: bool| -> Buffer {
            let raw = std::fs::read(dir.join("x_q8_0.bin")).expect("x_q8_0.bin: regenerate with tools/gen_quant.py");
            assert_eq!(raw.len(), tokens * nb * 34);
            let mut buf = gpu.buffer(Gpu::f16t_pad(tokens) * nb * 48).unwrap();
            let out = buf.as_mut_slice::<u8>();
            out.fill(0);
            for p in 0..tokens * nb {
                let blk = &raw[34 * p..34 * p + 34];
                let d = crate::format::safetensors::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let codes = &blk[2..];
                let o = &mut out[48 * p..48 * p + 48];
                for g in 0..4 {
                    for j in 0..4 {
                        let (even, odd) = (codes[8 * g + 2 * j], codes[8 * g + 2 * j + 1]);
                        if paired {
                            o[8 * g + j] = even;
                            o[8 * g + 4 + j] = odd;
                        } else {
                            o[8 * g + 2 * j] = even;
                            o[8 * g + 2 * j + 1] = odd;
                        }
                    }
                }
                o[32..36].copy_from_slice(&d.to_le_bytes());
                let sum = |r: std::ops::Range<usize>| codes[r].iter().map(|&c| c as i8 as i32).sum::<i32>();
                o[36..40].copy_from_slice(&sum(0..16).to_le_bytes());
                o[40..44].copy_from_slice(&sum(16..32).to_le_bytes());
            }
            buf
        };
        let mut cases = 0;
        // The decode kernels by (shader, format, spec constants): a pipeline
        // takes longer to make than a case to run.
        type Key = (u32, u32, u32, u32);
        let made: std::cell::RefCell<std::collections::HashMap<Key, std::rc::Rc<Kernel>>> = Default::default();
        let kernel = |key: Key, make: &dyn Fn() -> Result<Kernel>| -> std::rc::Rc<Kernel> {
            made.borrow_mut().entry(key).or_insert_with(|| std::rc::Rc::new(make().unwrap())).clone()
        };
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_b.npy")));
            let (tokens, cols) = (xs[0], xs[1]);
            let nb = cols / 32;
            let tol = 1e-6 * (cols as f32).sqrt().max(4.0);
            // quant_x.comp's codes against gguf-py's, plain and paired.
            let mut xb = gpu.buffer(xv.len() * 4).unwrap();
            xb.as_mut_slice::<f32>().copy_from_slice(&xv);
            for paired in [false, true] {
                let want_x = pieces(dir, tokens, nb, paired);
                let got_x = gpu.buffer(Gpu::f16t_pad(tokens) * nb * 48).unwrap();
                let k = if paired { gpu.quant_xp_kernel(false) } else { gpu.quant_x_kernel(false) }.unwrap();
                gpu.quant_x(&k, &xb, nb, tokens, &got_x, 1).unwrap();
                let (a, b) = (got_x.as_slice::<u8>(), want_x.as_slice::<u8>());
                let mut differ = 0;
                for p in 0..tokens * nb {
                    let (d, dr) = (
                        f32::from_le_bytes(a[48 * p + 32..48 * p + 36].try_into().unwrap()),
                        f32::from_le_bytes(b[48 * p + 32..48 * p + 36].try_into().unwrap()),
                    );
                    assert!((d - dr).abs() <= dr * 2f32.powi(-11), "{} {name} piece {p}: d {d}, gguf-py {dr}", dir.display());
                    for k in 0..32 {
                        let (q, qr) = (a[48 * p + k] as i8 as i32, b[48 * p + k] as i8 as i32);
                        assert!((q - qr).abs() <= 1, "{} {name} piece {p} byte {k} (paired {paired}): code {q}, gguf-py {qr}", dir.display());
                        differ += (q != qr) as usize;
                    }
                }
                assert!(differ * 1000 <= tokens * cols, "{} {name}: {differ} of {} codes differ from gguf-py", dir.display(), tokens * cols);
            }
            // qx_gemv_q8.comp on gguf-py's codes.
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            let plain = pieces(dir, tokens, nb, false);
            for (nt, lanes) in [(1usize, 32), (1, 16), (3, 32), (8, 32), (8, 16)] {
                let k = kernel((0, m.ty, nt as u32, lanes), &|| gpu.qx_gemv_q8_lanes_kernel(m.ty, false, nt as u32, lanes));
                for t0 in (0..tokens).step_by(nt) {
                    let n = (tokens - t0).min(nt);
                    let mut part = gpu.buffer(n * nb * 48).unwrap();
                    part.as_mut_slice::<u8>().copy_from_slice(&plain.as_slice::<u8>()[t0 * nb * 48..(t0 + n) * nb * 48]);
                    let out = gpu.buffer(n * rows * 4).unwrap();
                    gpu.qx_gemv_q8(&k, &m, &part, n, &out, 1).unwrap();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..n * rows], &want[t0 * rows..(t0 + n) * rows]);
                    assert!(rel < tol, "{} {name} gemv, {nt} a dispatch, tokens {t0}..{}: rel {rel:.2e}", dir.display(), t0 + n);
                }
            }
            // qx_gemm_q8.comp on every format, set and accumulating, with
            // a row stride longer than the rows.
            {
                let mp = MatQT::new_paired(&gpu, &w, rows).unwrap();
                let xp = pieces(dir, tokens, nb, true);
                let npad = Gpu::f16t_pad(tokens);
                let stride = rows + 3;
                let push: Vec<u8> = [rows as u32, nb as u32, tokens as u32, npad as u32, stride as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
                let groups = [rows.div_ceil(256) as u32, (npad / 8) as u32, 1];
                for accum in [false, true] {
                    let k = kernel((3, mp.ty, accum.into(), 0), &|| gpu.qx_gemm_q8_kernel(mp.ty, accum));
                    let mut out = gpu.buffer(tokens * stride * 4).unwrap();
                    out.as_mut_slice::<f32>().fill(if accum { 1.0 } else { f32::NAN });
                    gpu.run(&k, &[&mp.q, &mp.s, &xp, &out], &push, groups, 1).unwrap();
                    let got: Vec<f32> = (0..tokens).flat_map(|t| out.as_slice::<f32>()[t * stride..t * stride + rows].to_vec()).collect();
                    let wanted: Vec<f32> = want.iter().map(|v| v + if accum { 1.0 } else { 0.0 }).collect();
                    let (_, rel) = crate::testutil::max_errors(&got, &wanted[..tokens * rows]);
                    // MatQT keeps a K-quant's per-piece scales (d · scale, dmin ·
                    // min) as f16. The random blocks of these goldens have scales
                    // that nearly cancel, so that rounding shows as up to 5e-3
                    // (numpy with the scales rounded to f16 gives the same
                    // 4.66e-3 on quant_k_1x256_t1); a wrong offset or scale is
                    // off by several percent.
                    let bound = if mp.ty >= 12 { 1e-2 } else { tol };
                    assert!(rel < bound, "{} {name} qx gemm (accum {accum}): rel {rel:.2e}", dir.display());
                }
            }
            // qx_gemv_t_q8.comp on every format, a token at a time, at the
            // splits the models use and one with more splits than pieces.
            {
                let mp = MatQT::new_paired(&gpu, &w, rows).unwrap();
                let xp = pieces(dir, tokens, nb, true);
                for (wg, ks) in [(64, 1), (32, 4), (16, 16), (8, 16), (4, 64)] {
                    let k = kernel((1, mp.ty, wg, ks), &|| gpu.qx_gemv_t_q8_kernel(mp.ty, (wg, ks)));
                    for t in 0..tokens {
                        let mut part = gpu.buffer(nb * 48).unwrap();
                        part.as_mut_slice::<u8>().copy_from_slice(&xp.as_slice::<u8>()[t * nb * 48..(t + 1) * nb * 48]);
                        let mut out = gpu.buffer(rows * 4).unwrap();
                        out.as_mut_slice::<f32>().fill(f32::NAN);
                        let (push, groups) = Gpu::qx_gemv_t_dispatch(rows, nb, wg);
                        gpu.run(&k, &[&mp.q, &mp.s, &part, &out], &push, groups, 1).unwrap();
                        let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..rows], &want[t * rows..(t + 1) * rows]);
                        // The K-quants' f16 scales, as for the GEMM above.
                        // One token's largest output can be smaller than the batch's.
                        let bound = if mp.ty >= 12 { 2.5e-2 } else { tol };
                        assert!(rel < bound, "{} {name} gemv_t {wg}x{ks}, token {t}: rel {rel:.2e}", dir.display());
                    }
                }
            }
            // q4_0_gemm_q8.comp, set and accumulating.
            if let Weight::Q4_0(blocks) = &w {
                let mt = MatQ4_0T::new(&gpu, blocks, rows).unwrap();
                let xp = pieces(dir, tokens, nb, true);
                let npad = Gpu::f16t_pad(tokens);
                // Decode's one token (a thread a row, or 4) at every split.
                for (g4, ks) in [(false, 1), (false, 4), (false, 8), (true, 1), (true, 2), (true, 8)] {
                    let k = kernel((2, 2, g4.into(), ks), &|| if g4 { gpu.q4_0_gemv_t4_q8_kernel(ks, 1) } else { gpu.q4_0_gemv_t_q8_kernel(ks, 1) });
                    for t in 0..tokens {
                        let mut part = gpu.buffer(nb * 48).unwrap();
                        part.as_mut_slice::<u8>().copy_from_slice(&xp.as_slice::<u8>()[t * nb * 48..(t + 1) * nb * 48]);
                        let out = gpu.buffer(rows * 4).unwrap();
                        let groups = [rows.div_ceil(if g4 { 256 } else { 64 }) as u32, 1, 1];
                        gpu.run(&k, &[&mt.q, &mt.d, &part, &out], &push_u32(&[rows as u32, nb as u32, 0, 0]), groups, 1).unwrap();
                        let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..rows], &want[t * rows..(t + 1) * rows]);
                        assert!(rel < tol, "{} {name} decode (4 rows a thread: {g4}, KS {ks}), token {t}: rel {rel:.2e}", dir.display());
                    }
                }
                let push: Vec<u8> = [rows as u32, nb as u32, tokens as u32, npad as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
                let groups = [rows.div_ceil(256) as u32, (npad / 8) as u32, 1];
                for accum in [false, true] {
                    let k = kernel((4, 2, accum.into(), 0), &|| gpu.q4_0_gemm_q8_kernel(accum));
                    let mut out = gpu.buffer(tokens * rows * 4).unwrap();
                    out.as_mut_slice::<f32>().fill(if accum { 1.0 } else { f32::NAN });
                    gpu.run(&k, &[&mt.q, &mt.d, &xp, &out], &push, groups, 1).unwrap();
                    let wanted: Vec<f32> = want.iter().map(|v| v + if accum { 1.0 } else { 0.0 }).collect();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..tokens * rows], &wanted[..tokens * rows]);
                    assert!(rel < tol, "{} {name} gemm (accum {accum}): rel {rel:.2e}", dir.display());
                }
                for (stream, nt) in [(true, 8), (false, 16), (true, 16)] {
                    let k = kernel((5, 2, stream.into(), nt), &|| gpu.q4_0_gemm_q8_t_kernel(stream, nt));
                    let mut out = gpu.buffer(tokens * rows * 4).unwrap();
                    out.as_mut_slice::<f32>().fill(f32::NAN);
                    gpu.run(&k, &[&mt.q, &mt.d, &xp, &out], &push, Gpu::gemm_q8_groups(rows, tokens, nt as usize), 1).unwrap();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..tokens * rows], &want[..tokens * rows]);
                    assert!(rel < tol, "{} {name} gemm (stream {stream}, {nt} tokens a thread): rel {rel:.2e}", dir.display());
                }
            }
        };
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// Q1_0's int8 decode shader on gguf-py's blocks (`tools/gen_q1_0.py`):
    /// dequant(Q8_0(x)) @ dequant(W)ᵀ in float64, the reference the CPU
    /// kernels use. Q1_0 keeps its file bytes, so a piece is the block's
    /// four-byte bit word; `quant_x` makes the same Q8_0 codes as gguf-py.
    #[test]
    fn q1_0_gemv_q8_matches_gguf_py() {
        use crate::quant::{BlockQ1_0, blocks_from_bytes};
        let Some(root) = crate::testutil::golden("quant_q1_0") else { return };
        let Ok(gpu) = Gpu::new() else { return };
        if !gpu.info.int_dot {
            return;
        }
        let quant = gpu.quant_x_kernel(false).unwrap();
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("deq_q1_0.npy"));
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let bytes = std::fs::read(dir.join("w_q1_0.bin")).unwrap();
            let w = Weight::Q1_0(crate::weight::Store::Owned(blocks_from_bytes::<BlockQ1_0>(&bytes)));
            let (rows, cols) = (ws[0], ws[1]);
            let tokens = xs[0];
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            cases += 1;
            for t0 in (0..tokens).step_by(8) {
                let n = (tokens - t0).min(8);
                let mut x = gpu.buffer(n * cols * 4).unwrap();
                x.as_mut_slice::<f32>().copy_from_slice(&xv[t0 * cols..(t0 + n) * cols]);
                let mut xq = gpu.buffer(n * (cols / 32) * 48).unwrap();
                gpu.quant_x(&quant, &x, cols / 32, n, &xq, 1).unwrap();
                // The reference's Q8_0 keeps d as f16 (gguf-py does, and so
                // does the CPU's BlockQ8_0); this shader keeps it f32, so
                // round each piece's d down to f16 for the comparison.
                for p in 0..n * (cols / 32) {
                    let at = 48 * p + 32;
                    let d = f32::from_le_bytes(xq.as_slice::<u8>()[at..at + 4].try_into().unwrap());
                    xq.as_mut_slice::<u8>()[at..at + 4].copy_from_slice(&crate::quant::f16_to_f32(crate::quant::f32_to_f16(d)).to_le_bytes());
                }
                let k = gpu.qx_gemv_q8_kernel(m.ty, false, n as u32).unwrap();
                let out = gpu.buffer(n * rows * 4).unwrap();
                gpu.qx_gemv_q8(&k, &m, &xq, n, &out, 1).unwrap();
                let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..n * rows], &want[t0 * rows..(t0 + n) * rows]);
                assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{}: tokens {t0}..{}: rel {rel:.2e}", dir.display(), t0 + n);
            }
        }
        assert!(cases >= 6, "only {cases} Q1_0 golden cases");
    }

    /// The int8 path (`quant_x`, `qx_gemv_q8`). First, x's codes and
    /// scales against gguf-py's Q8_0 quantizer (llama.cpp's reference:
    /// the same codes; d within f16 rounding, as ours stays f32), plain
    /// and through SwiGLU. Then the products, 1, 3 and 8 tokens a
    /// dispatch, all five formats, against numpy's X' @ dequant(W)ᵀ in
    /// float64, where X' is x as our codes say (code · d) and dequant is
    /// gguf-py's.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn qx_gemv_q8_matches_reference() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        if !gpu.info.int_dot {
            return;
        }
        let py = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/.venv/bin/python");
        let gguf_py = std::path::PathBuf::from(std::env::var("HOME").unwrap()).join("llama.cpp/gguf-py");
        assert!(py.exists() && gguf_py.join("gguf/quants.py").exists(), "needs tools/.venv and ~/llama.cpp/gguf-py");
        let script = "import sys\nsys.path.insert(0, sys.argv[1])\nimport numpy as np\nfrom gguf import GGMLQuantizationType as T\nfrom gguf.quants import dequantize, Q8_0\nmode = sys.argv[2]\nif mode == 'quant':\n    rows, cols, glu = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == '1'\n    x = np.fromfile(sys.argv[3], dtype='<f4').reshape(rows, -1)\n    if glu:\n        g, u = x[:, :cols], x[:, cols:]\n        x = (g / (np.float32(1) + np.exp(-g)) * u).astype(np.float32)\n    b = Q8_0.quantize_blocks(x.reshape(-1, 32))\n    b[:, 2:].tofile(sys.argv[7])\n    b[:, :2].copy().view(np.float16).astype(np.float32).tofile(sys.argv[8])\nelse:\n    typ = {'q4_0': T.Q4_0, 'q5_0': T.Q5_0, 'q8_0': T.Q8_0, 'q4_k': T.Q4_K, 'q6_k': T.Q6_K}[sys.argv[3]]\n    rows, cols = int(sys.argv[4]), int(sys.argv[5])\n    w = dequantize(np.fromfile(sys.argv[6], dtype=np.uint8).reshape(rows, -1), typ).astype(np.float64)\n    x = np.fromfile(sys.argv[7], dtype='<f4').astype(np.float64).reshape(-1, cols)\n    (x @ w.T).astype(np.float32).tofile(sys.argv[8])\n";
        let dir_out = std::env::temp_dir().join(format!("aether-q8-{}", std::process::id()));
        std::fs::create_dir_all(&dir_out).unwrap();
        let run_py = |args: &[&str]| {
            let st = std::process::Command::new(&py).args(["-c", script, gguf_py.to_str().unwrap()]).args(args).output().unwrap();
            assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
        };
        let f32s = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let path = |n: &str| dir_out.join(n).to_str().unwrap().to_string();
        // Quantizes `tokens` rows of x (gate then up with `glu`) on the GPU,
        // checks the codes and scales against gguf-py, and returns the GPU's
        // xq buffer and x as its codes say.
        let quantize = |x: &[f32], tokens: usize, cols: usize, glu: bool| -> (Buffer, Vec<f32>) {
            let nb = cols / 32;
            let mut xb = gpu.buffer(x.len() * 4).unwrap();
            xb.as_mut_slice::<f32>().copy_from_slice(x);
            let xq = gpu.buffer(tokens * nb * 48).unwrap();
            gpu.quant_x(&gpu.quant_x_kernel(glu).unwrap(), &xb, nb, tokens, &xq, 1).unwrap();
            std::fs::write(path("x.bin"), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            run_py(&["quant", &path("x.bin"), &tokens.to_string(), &cols.to_string(), if glu { "1" } else { "0" }, &path("q.bin"), &path("d.bin")]);
            let (want_q, want_d) = (std::fs::read(path("q.bin")).unwrap(), f32s(&std::fs::read(path("d.bin")).unwrap()));
            let raw = xq.as_slice::<u8>();
            let (mut differ, mut deq) = (0, Vec::with_capacity(tokens * cols));
            for p in 0..tokens * nb {
                let piece = &raw[48 * p..48 * p + 48];
                let d = f32::from_le_bytes(piece[32..36].try_into().unwrap());
                let dr = want_d[p];
                assert!((d - dr).abs() <= dr * 2f32.powi(-11), "piece {p}: d {d}, gguf-py {dr}");
                for k in 0..32 {
                    let (q, qr) = (piece[k] as i8, want_q[32 * p + k] as i8);
                    assert!((q as i32 - qr as i32).abs() <= 1, "piece {p} value {k}: code {q}, gguf-py {qr}");
                    differ += (q != qr) as usize;
                    deq.push(q as f32 * d);
                }
            }
            // A code may differ only where x / d is within rounding of a
            // half: our 1 / d and exp are not numpy's to the last bit.
            assert!(differ * 1000 <= tokens * cols * if glu { 10 } else { 1 }, "{differ} of {} codes differ from gguf-py", tokens * cols);
            (xq, deq)
        };
        let mut cases = 0;
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (tokens, cols) = (xs[0], xs[1]);
            let (xq, xd) = quantize(&xv, tokens, cols, false);
            std::fs::write(path("xd.bin"), xd.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            run_py(&[
                "ref",
                name,
                &rows.to_string(),
                &cols.to_string(),
                dir.join(format!("w_{name}.bin")).to_str().unwrap(),
                &path("xd.bin"),
                &path("want.bin"),
            ]);
            let want = f32s(&std::fs::read(path("want.bin")).unwrap());
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            let nb = cols / 32;
            for nt in [1usize, 3, 8] {
                let k = gpu.qx_gemv_q8_kernel(m.ty, false, nt as u32).unwrap();
                for t0 in (0..tokens).step_by(nt) {
                    let n = (tokens - t0).min(nt);
                    let mut part = gpu.buffer(n * nb * 48).unwrap();
                    part.as_mut_slice::<u8>().copy_from_slice(&xq.as_slice::<u8>()[t0 * nb * 48..(t0 + n) * nb * 48]);
                    let out = gpu.buffer(n * rows * 4).unwrap();
                    gpu.qx_gemv_q8(&k, &m, &part, n, &out, 1).unwrap();
                    let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..n * rows], &want[t0 * rows..(t0 + n) * rows]);
                    assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name}, {nt} a dispatch, tokens {t0}..{}: rel {rel:.2e}", dir.display(), t0 + n);
                }
            }
            // The transposed few-row kernel (`q8_0_gemv_t_q8.comp`, MatQT's
            // layout) against the same reference: the Q8_0 depth decoder's
            // product, up to its 12 slots a dispatch.
            if let Weight::Q8_0(_) = &w {
                let mt = MatQT::new(&gpu, &w, rows).unwrap();
                for (nt, ks, bc) in [(1usize, 1u32, 32u32), (3, 4, 32), (8, 4, 32), (12, 4, 32), (12, 1, 4)] {
                    let k = gpu.q8_0_gemv_t_q8_kernel(false, ks, nt as u32, bc, 64).unwrap();
                    for t0 in (0..tokens).step_by(nt) {
                        let n = (tokens - t0).min(nt);
                        let mut part = gpu.buffer(n * nb * 48).unwrap();
                        part.as_mut_slice::<u8>().copy_from_slice(&xq.as_slice::<u8>()[t0 * nb * 48..(t0 + n) * nb * 48]);
                        let out = gpu.buffer(n * rows * 4).unwrap();
                        let push: Vec<u8> = [rows as u32, nb as u32, n as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.run(&k, &[&mt.q, &mt.s, &part, &out], &push, [rows.div_ceil(64) as u32, 1, 1], 1).unwrap();
                        let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..n * rows], &want[t0 * rows..(t0 + n) * rows]);
                        assert!(
                            rel < 1e-6 * (cols as f32).sqrt().max(4.0),
                            "{} {name}, transposed {nt} a dispatch at KS {ks}, BC {bc}, tokens {t0}..{}: rel {rel:.2e}",
                            dir.display(),
                            t0 + n
                        );
                    }
                }
                // Split along the pieces across KG workgroup rows, the partial
                // sums added in order by split_sum.comp (with ACCUM, onto ones).
                let k = gpu.q8_0_gemv_t_q8_kernel(false, 1, 12, 4, 64).unwrap();
                let sum = Kernel::with_spec(&gpu, crate::spirv!("split_sum"), 2, 16, &[1]).unwrap();
                for kg in [2u32, 3, 8] {
                    for t0 in (0..tokens).step_by(12) {
                        let n = (tokens - t0).min(12);
                        let mut x = gpu.buffer(n * nb * 48).unwrap();
                        x.as_mut_slice::<u8>().copy_from_slice(&xq.as_slice::<u8>()[t0 * nb * 48..(t0 + n) * nb * 48]);
                        let part = gpu.buffer(kg as usize * n * rows * 4).unwrap();
                        let mut out = gpu.buffer(n * rows * 4).unwrap();
                        out.as_mut_slice::<f32>().fill(1.0);
                        let push: Vec<u8> = [rows as u32, nb as u32, n as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.run(&k, &[&mt.q, &mt.s, &x, &part], &push, [rows.div_ceil(64) as u32, kg, 1], 1).unwrap();
                        let push: Vec<u8> = [rows as u32, n as u32, 0, kg].iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.run(&sum, &[&part, &out], &push, [(n * rows).div_ceil(256) as u32, 1, 1], 1).unwrap();
                        let got: Vec<f32> = out.as_slice::<f32>()[..n * rows].iter().map(|v| v - 1.0).collect();
                        let (_, rel) = crate::testutil::max_errors(&got, &want[t0 * rows..(t0 + n) * rows]);
                        assert!(
                            rel < 1e-6 * (cols as f32).sqrt().max(4.0),
                            "{} {name}, transposed split {kg} ways, tokens {t0}..{}: rel {rel:.2e}",
                            dir.display(),
                            t0 + n
                        );
                    }
                }
            }
            // The prefill product: the same codes in the order of nibble
            // pairs, then q4_0_gemm_q8.comp against the same reference.
            if let Weight::Q4_0(blocks) = &w {
                let mut xb = gpu.buffer(xv.len() * 4).unwrap();
                xb.as_mut_slice::<f32>().copy_from_slice(&xv);
                let npad = Gpu::f16t_pad(tokens);
                let xp = gpu.buffer(npad * nb * 48).unwrap();
                gpu.quant_x(&gpu.quant_xp_kernel(false).unwrap(), &xb, nb, tokens, &xp, 1).unwrap();
                let (plain, paired) = (xq.as_slice::<u8>(), xp.as_slice::<u8>());
                for p in 0..tokens * nb {
                    assert_eq!(plain[48 * p + 32..48 * p + 48], paired[48 * p + 32..48 * p + 48], "piece {p}: scale and sums");
                    for g in 0..4 {
                        for j in 0..4 {
                            assert_eq!(paired[48 * p + 8 * g + j], plain[48 * p + 8 * g + 2 * j], "piece {p} group {g}: even value {j}");
                            assert_eq!(paired[48 * p + 8 * g + 4 + j], plain[48 * p + 8 * g + 2 * j + 1], "piece {p} group {g}: odd value {j}");
                        }
                    }
                }
                let mt = MatQ4_0T::new(&gpu, blocks, rows).unwrap();
                let mm = gpu.q4_0_gemm_q8_kernel(false).unwrap();
                let out = gpu.buffer(tokens * rows * 4).unwrap();
                let push: Vec<u8> = [rows as u32, nb as u32, tokens as u32, npad as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.run(&mm, &[&mt.q, &mt.d, &xp, &out], &push, [rows.div_ceil(256) as u32, (npad / 8) as u32, 1], 1).unwrap();
                let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..tokens * rows], &want[..tokens * rows]);
                assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} q4_0 prefill product: rel {rel:.2e}", dir.display());
            }
        };
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            // SwiGLU's input: gate x, up a different row order of x.
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (tokens, cols) = (xs[0], xs[1]);
            let glu: Vec<f32> = (0..tokens)
                .flat_map(|t| xv[t * cols..(t + 1) * cols].iter().chain(&xv[(tokens - 1 - t) * cols..(tokens - t) * cols]).copied().collect::<Vec<_>>())
                .collect();
            quantize(&glu, tokens, cols, true);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        let _ = std::fs::remove_dir_all(&dir_out);
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// The multi-format prefill shader against X @ dequant(W)ᵀ in float64:
    /// Q4_0, Q5_0, Q8_0 on llama.cpp's bytes (`quant_batch/`, odd row and
    /// token counts, so tiles have tails), Q4_K and Q6_K on random blocks
    /// dequantized by the gguf package (`quant_k/`).
    #[test]
    fn qx_gemm_matches_reference() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let mut cases = 0;
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_a.npy")));
            let (tokens, cols) = (xs[0], xs[1]);
            let m = MatQ::new(&gpu, &w, rows).unwrap();
            let mut x = gpu.buffer(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>().copy_from_slice(&xv);
            let mut out = gpu.buffer(want.len() * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            let k = gpu.qx_gemm_kernel(m.ty, false, false).unwrap();
            gpu.qx_gemm(&k, &m, &x, tokens, &out, 0, 1).unwrap();
            let (_, rel) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
            assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name}: rel {rel:.2e}", dir.display());
        };
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// The Q4_0 prefill shader on llama.cpp's Q4_0 bytes against
    /// X @ dequant(W)ᵀ in float64 (`out_q4_0_a`, the batch goldens: odd row
    /// and token counts, so tiles have tails).
    #[test]
    fn q4_0_gemm_matches_reference() {
        let Some(root) = crate::testutil::golden("quant_batch") else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let ks = [gpu.q4_0_gemm_kernel().unwrap()];
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            cases += 1;
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out_q4_0_a.npy"));
            let blocks = read_q4_0(&dir.join("w_q4_0.bin"));
            let w = MatQ4_0::new(&gpu, &blocks, ws[0]).unwrap();
            let mut x = gpu.buffer(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>().copy_from_slice(&xv);
            let mut out = gpu.buffer(want.len() * 4).unwrap();
            for k in &ks {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                gpu.q4_0_gemm(k, &w, &x, xs[0], &out, 1).unwrap();
                let (_, rel) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
                assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{}: rel {rel:.2e}", dir.display());
            }
        }
        assert!(cases >= 11, "only {cases} golden cases");
    }

    /// The f16 prefill shader on llama.cpp's Q4_0 bytes against X @
    /// dequant(W)ᵀ in float64 (the batch goldens). X, W's scales and each
    /// product are rounded to f16 (2⁻¹¹ each), and each block's 32
    /// products are summed in f16 before the f32 sum: the bound is a few
    /// f16 roundings of the largest output.
    #[test]
    fn q4_0_gemm_h_matches_reference() {
        let Some(root) = crate::testutil::golden("quant_batch") else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let (Ok(t), Ok(mm)) = (gpu.to_f16t_kernel(false), gpu.q4_0_gemm_h_kernel(false)) else { return };
        // The texel-buffer variant reads the same activations through texelFetch.
        let mmt = gpu.q4_0_gemm_ht_kernel(false).unwrap();
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            cases += 1;
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out_q4_0_a.npy"));
            let blocks = read_q4_0(&dir.join("w_q4_0.bin"));
            let w = MatQ4_0T::new(&gpu, &blocks, ws[0]).unwrap();
            let mut x = gpu.buffer(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>().copy_from_slice(&xv);
            let xt = gpu.buffer(w.nb * 32 * Gpu::f16t_pad(xs[0]) * 2).unwrap();
            let mut out = gpu.buffer(want.len() * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            for k in [&mm, &mmt] {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                gpu.q4_0_gemm_h(&t, k, &w, &x, &xt, xs[0], &out, 0).unwrap();
                let (_, rel) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
                assert!(rel < 4.0 * 2f32.powi(-11), "{}: rel {rel:.2e}", dir.display());
            }
        }
        assert!(cases >= 11, "only {cases} golden cases");
    }

    /// The f16 multi-format prefill shader against X @ dequant(W)ᵀ in
    /// float64, on the goldens of `qx_gemm_matches_reference`, with the
    /// bound of `q4_0_gemm_h_matches_reference` (the K-quants' per-piece
    /// scales are also rounded to f16 at upload).
    #[test]
    fn qx_gemm_h_matches_reference() {
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let Ok(t) = gpu.to_f16t_kernel(false) else { return };
        let mut cases = 0;
        let dirs = |r: &std::path::Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let check = |dir: &std::path::Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_a.npy")));
            let tokens = xs[0];
            let m = MatQT::new(&gpu, &w, rows).unwrap();
            let mut x = gpu.buffer(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>().copy_from_slice(&xv);
            let xt = gpu.buffer(m.nb * 32 * Gpu::f16t_pad(tokens) * 2).unwrap();
            let mut out = gpu.buffer(want.len() * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            let k = gpu.qx_gemm_h_kernel(m.ty, false).unwrap();
            gpu.qx_gemm_h(&t, &k, &m, &x, &xt, tokens, &out, 0).unwrap();
            let deq = dir.join(format!("deq_{name}.npy"));
            if !deq.exists() {
                let (_, rel) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
                assert!(rel < 4.0 * 2f32.powi(-11), "{} {name}: rel {rel:.2e}", dir.display());
                return;
            }
            // The K-quant cases: random blocks, where Q4_K's mins can make
            // a whole row lean one way and a single output a sum that
            // cancels (1x256: 2.3e-2 of itself). Each output is checked
            // against the sum of |w| · |x| that its roundings scale with
            // (W the gguf package's dequantization); measured up to 0.53
            // · 2⁻¹¹.
            let (_, wd) = crate::testutil::read_npy(&deq);
            let cols = wd.len() / rows;
            for (i, (&got, &r)) in out.as_slice::<f32>().iter().zip(&want).enumerate() {
                let (t, row) = (i / rows, i % rows);
                let mag: f32 = (0..cols).map(|k| (wd[row * cols + k] * xv[t * cols + k]).abs()).sum();
                assert!((got - r).abs() < 2f32.powi(-11) * mag, "{} {name} token {t} row {row}: {got} against {r}", dir.display());
            }
        };
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// The prompt's attention shaders on causal, grouped-query batches
    /// (`attention_causal_<nh>x<nkv>x<hs>_p<pos0>_t<nt>`, tools/gen_kernels.py).
    /// q, k and v are laid out and dispatched as `GpuModel::record_pass`
    /// does for a batch; `flash` runs `attention_flash.comp` (into `xb2`),
    /// else `attention_tile.comp` + `attention_merge.comp` (the `chunked`
    /// option, through `parts`).
    ///
    /// The keys and values pass through f16 in shared memory (2⁻¹¹
    /// relative each). The output is a weighted average of values, so its
    /// absolute error is about one value's rounding of max |v|, plus the
    /// scores' error carried through exp: a score is hs products each off
    /// by 2⁻¹¹ of its size, so δs ≈ √hs·2⁻¹¹ (≈ 8·2⁻¹¹ at hs = 64 for
    /// unit-variance inputs), and the weights follow by about w·δs. The
    /// bound is 4·2⁻¹¹ of max |v| — the largest value, not the largest
    /// output, whose size falls as the average takes in more positions.
    fn prompt_attention_matches(gpu: &Gpu, flash: bool) -> Option<(f32, usize)> {
        let root = crate::testutil::golden("kernels")?;
        let mut dirs: Vec<_> = std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("attention_causal_"))
            .collect();
        dirs.sort();
        let (mut worst, mut tested) = (0.0f32, 0);
        for dir in &dirs {
            let name = dir.file_name().unwrap().to_str().unwrap();
            let (shape, tail) = name.strip_prefix("attention_causal_").unwrap().split_once("_p").unwrap();
            let (pos0, nt) = tail.split_once("_t").unwrap();
            let dims: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
            let (nh, nkv, hs) = (dims[0], dims[1], dims[2]);
            // The shaders stop at head size 64 (LFM3's 128 is plans/lfm3.md A8).
            if hs > 64 {
                continue;
            }
            let (pos0, nt): (usize, usize) = (pos0.parse().unwrap(), nt.parse().unwrap());
            let (_, q) = crate::testutil::read_npy(&dir.join("q.npy"));
            let (_, k) = crate::testutil::read_npy(&dir.join("k.npy"));
            let (_, v) = crate::testutil::read_npy(&dir.join("v.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let qstride = nh * hs + 2 * nkv * hs;
            let chunks = (pos0 + nt).div_ceil(64);
            // q at tok * qstride + h * hs, k and v at pos * kv_dim + kvh * hs
            // (layer_off 0); parts (m, l, out) per token, head and chunk.
            let mut qb = gpu.buffer(nt * qstride * 4).unwrap();
            qb.as_mut_slice::<f32>().fill(0.0);
            for tok in 0..nt {
                let (d, s) = (tok * qstride, tok * nh * hs);
                qb.as_mut_slice::<f32>()[d..d + nh * hs].copy_from_slice(&q[s..s + nh * hs]);
            }
            let mut kb = gpu.buffer(k.len() * 4).unwrap();
            kb.as_mut_slice::<f32>().copy_from_slice(&k);
            let mut vb = gpu.buffer(v.len() * 4).unwrap();
            vb.as_mut_slice::<f32>().copy_from_slice(&v);
            // Only the chunked path reads parts; NaN in it would fail the
            // test if a shader read a chunk it did not write.
            let mut prts = (!flash).then(|| {
                let mut b = gpu.buffer(nt * nh * chunks * (hs + 2) * 4).unwrap();
                b.as_mut_slice::<f32>().fill(f32::NAN);
                b
            });
            let mut out = gpu.buffer(nt * nh * hs * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            let mut params = gpu.buffer(4).unwrap();
            params.as_mut_slice::<u32>()[0] = pos0 as u32;
            let cmds = if flash {
                let k = Kernel::new(gpu, crate::spirv!("attention_flash"), 5, 24).unwrap();
                let b = k.bind(gpu, &[&qb, &kb, &vb, &out, &params]).unwrap();
                let p = push_u32(&[nh as u32, nkv as u32, hs as u32, 0, qstride as u32, nt as u32]);
                gpu.record(|r| r.dispatch(&b, &p, [nh as u32, nt.div_ceil(32) as u32, 1])).unwrap()
            } else {
                let parts = prts.as_mut().unwrap();
                let tile = Kernel::new(gpu, crate::spirv!("attention_tile"), 5, 28).unwrap();
                let merge = Kernel::new(gpu, crate::spirv!("attention_merge"), 3, 12).unwrap();
                let tb = tile.bind(gpu, &[&qb, &kb, &vb, parts, &params]).unwrap();
                let mb = merge.bind(gpu, &[parts, &out, &params]).unwrap();
                let tp = push_u32(&[nh as u32, nkv as u32, hs as u32, chunks as u32, 0, qstride as u32, nt as u32]);
                let mp = push_u32(&[hs as u32, chunks as u32, 0]);
                gpu.record(|r| {
                    r.dispatch(&tb, &tp, [nh as u32, chunks as u32, nt.div_ceil(32) as u32]);
                    r.barrier();
                    r.dispatch(&mb, &mp, [nh as u32, nt as u32, 1]);
                })
                .unwrap()
            };
            gpu.submit(&cmds, false).unwrap();
            // The error is relative to the largest value, not to the largest
            // output: every value is rounded to f16 in shared memory (2⁻¹¹
            // relative), so the weighted average's absolute error is about
            // 2⁻¹¹ of max |v| whatever the context, while the output itself
            // shrinks as the average takes in more values (at 4000 positions
            // its largest component is 0.12 against v's 4.2). The scores'
            // f16 error moves the weights by a similar amount. Measured:
            // 1.6 · 2⁻¹¹ of max |v| on the Adreno, 0.73 on the Intel GPU.
            let (abs, _) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
            let vmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let bound = 4.0 * 2f32.powi(-11) * vmax;
            assert!(abs <= bound, "{name}: abs {abs:.2e}, {:.2e} of max |v| (bound {bound:.2e})", abs / vmax);
            worst = worst.max(abs / vmax);
            tested += 1;
        }
        Some((worst, tested))
    }

    #[test]
    fn attention_chunked_matches_reference() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some((worst, cases)) = prompt_attention_matches(&gpu, false) else { return };
        println!("attention chunked: {cases} cases vs numpy, worst {worst:.2e} of max |v|");
        assert!(cases >= 60, "only {cases} golden cases");
    }

    /// `attention.comp` + `attention_merge.comp` as decode and the
    /// per-token prompt path dispatch them (workgroup per head, chunk and
    /// token), on every causal golden, head sizes 17 to 512, and on the
    /// sliding-window goldens (`window_attention_<hs>_n<n>_p<pos>_w<w>`: one
    /// head at position `pos`, seeing `pos − w + 1 ..= pos`). The keys and
    /// values are read as f32 here, so the bound of the prompt shaders
    /// (f16 in shared memory) holds with room.
    #[test]
    fn attention_per_token_matches_reference() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let attn = Kernel::new(&gpu, crate::spirv!("attention"), 5, 28).unwrap();
        let merge = Kernel::new(&gpu, crate::spirv!("attention_merge"), 3, 12).unwrap();
        let mut dirs: Vec<_> = std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect();
        dirs.sort();
        let (mut worst, mut tested, mut windows) = (0.0f32, 0, 0);
        let (mut worst_gqa, mut gqa, mut gqa_windows, mut gqa_groups) = (0.0f32, 0, 0, 0);
        for dir in &dirs {
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            // (heads, kv heads, head size, first position, tokens, window)
            let case = if let Some(rest) = name.strip_prefix("attention_causal_") {
                let (shape, tail) = rest.split_once("_p").unwrap();
                let (pos0, nt) = tail.split_once("_t").unwrap();
                let d: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
                (d[0], d[1], d[2], pos0.parse::<usize>().unwrap(), nt.parse::<usize>().unwrap(), 0)
            } else if let Some(rest) = name.strip_prefix("window_attention_") {
                let f: Vec<&str> = rest.split('_').collect();
                (1, 1, f[0].parse().unwrap(), f[2][1..].parse().unwrap(), 1, f[3][1..].parse().unwrap())
            } else {
                continue;
            };
            let (nh, nkv, hs, pos0, nt, window) = case;
            let (_, q) = crate::testutil::read_npy(&dir.join("q.npy"));
            let (_, k) = crate::testutil::read_npy(&dir.join("k.npy"));
            let (_, v) = crate::testutil::read_npy(&dir.join("v.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let chunks = (pos0 + nt).div_ceil(64);
            let buf = |data: &[f32]| {
                let mut b = gpu.buffer(data.len().max(1) * 4).unwrap();
                b.as_mut_slice::<f32>().copy_from_slice(data);
                b
            };
            let (qb, kb, vb) = (buf(&q), buf(&k), buf(&v));
            // NaN in parts fails the test if the merge reads a chunk the
            // attention did not write (the window's skipped chunks).
            let parts = buf(&vec![f32::NAN; nt * nh * chunks * (hs + 2)]);
            let out = buf(&vec![f32::NAN; nt * nh * hs]);
            let mut params = gpu.buffer(4).unwrap();
            params.as_mut_slice::<u32>()[0] = pos0 as u32;
            let ab = attn.bind(&gpu, &[&qb, &kb, &vb, &parts, &params]).unwrap();
            let mb = merge.bind(&gpu, &[&parts, &out, &params]).unwrap();
            let ap = push_u32(&[nh as u32, nkv as u32, hs as u32, chunks as u32, 0, (nh * hs) as u32, window as u32]);
            let mp = push_u32(&[hs as u32, chunks as u32, window as u32]);
            // Only the chunks the window can touch, as the models dispatch.
            let live = Gpu::window_chunks(window, 1, chunks) as u32;
            let cmds = gpu
                .record(|r| {
                    r.dispatch(&ab, &ap, [nh as u32, live, nt as u32]);
                    r.barrier();
                    r.dispatch(&mb, &mp, [nh as u32, nt as u32, 1]);
                })
                .unwrap();
            gpu.submit(&cmds, false).unwrap();
            let (abs, _) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
            let vmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(abs <= 4.0 * 2f32.powi(-11) * vmax, "{name}: abs {abs:.2e}, {:.2e} of max |v|", abs / vmax);
            worst = worst.max(abs / vmax);
            tested += 1;
            windows += usize::from(window > 0);
            // The grouped-query shader, where its shape limits allow.
            let g = nh / nkv;
            if Gpu::attention_gqa_fits(nh, nkv, hs) {
                let gk = gpu.attention_gqa_kernel(g as u32, hs as u32).unwrap();
                let parts = buf(&vec![f32::NAN; nt * nh * chunks * (hs + 2)]);
                let out = buf(&vec![f32::NAN; nt * nh * hs]);
                let ab = gk.bind(&gpu, &[&qb, &kb, &vb, &parts, &params]).unwrap();
                let mb = merge.bind(&gpu, &[&parts, &out, &params]).unwrap();
                let cmds = gpu
                    .record(|r| {
                        r.dispatch(&ab, &ap, [nkv as u32, live, nt as u32]);
                        r.barrier();
                        r.dispatch(&mb, &mp, [nh as u32, nt as u32, 1]);
                    })
                    .unwrap();
                gpu.submit(&cmds, false).unwrap();
                let (abs, _) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
                assert!(abs <= 4.0 * 2f32.powi(-11) * vmax, "{name} (gqa): abs {abs:.2e}, {:.2e} of max |v|", abs / vmax);
                worst_gqa = worst_gqa.max(abs / vmax);
                gqa += 1;
                gqa_groups = gqa_groups.max(g);
                gqa_windows += usize::from(window > 0);
            }
        }
        println!("attention per token: {tested} cases ({windows} windowed) vs numpy, worst {worst:.2e} of max |v|");
        println!("attention_gqa: {gqa} cases ({gqa_windows} windowed, groups up to {gqa_groups}), worst {worst_gqa:.2e} of max |v|");
        assert!(tested >= 100 && windows >= 16, "only {tested} cases, {windows} windowed");
        assert!(gqa >= 20 && gqa_windows >= 4 && gqa_groups >= 2, "attention_gqa: only {gqa} cases, {gqa_windows} windowed, groups up to {gqa_groups}");
    }

    /// LFM3's new shaders against numpy: `short_conv.comp` on the
    /// `shortconv_*` goldens (in_proj rows B, C, x; B = u, C = x = 1 makes
    /// u = B⊙x), including a state carried across two dispatches, and
    /// `gate_heads.comp` on `gate_*`.
    #[test]
    fn lfm3_shaders_match_numpy() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let arr = |d: &std::path::Path, n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
        let buf = |data: &[f32]| {
            let mut b = gpu.buffer(data.len().max(1) * 4).unwrap();
            b.as_mut_slice::<f32>()[..data.len()].copy_from_slice(data);
            b
        };
        let cases = |prefix: &str| -> Vec<std::path::PathBuf> {
            let mut v: Vec<_> =
                std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
            v.sort();
            v
        };
        let conv = Kernel::new(&gpu, crate::spirv!("short_conv"), 5, 16).unwrap();
        let mut n = 0;
        for d in cases("shortconv_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> =
                name["shortconv_d".len()..].split('_').enumerate().map(|(i, x)| if i == 0 { x.parse().unwrap() } else { x[1..].parse().unwrap() }).collect();
            let (dim, width, t) = (f[0], f[1], f[2]);
            let u = arr(&d, "u");
            let w = arr(&d, "weight");
            let st = arr(&d, "state");
            let want = arr(&d, "out");
            let end = arr(&d, "state_out");
            // B = u, C = x = 1, interleaved per token as in_proj writes them.
            let mut x = vec![0.0f32; t * 3 * dim];
            for i in 0..t {
                x[i * 3 * dim..i * 3 * dim + dim].copy_from_slice(&u[i * dim..(i + 1) * dim]);
                x[i * 3 * dim + dim..(i + 1) * 3 * dim].fill(1.0);
            }
            let xb = buf(&x);
            let wb = buf(&w);
            let sb = buf(&st);
            let ob = buf(&vec![f32::NAN; t * dim]);
            let mut params = gpu.buffer(4).unwrap();
            let bound = conv.bind(&gpu, &[&xb, &wb, &sb, &ob, &params]).unwrap();
            params.as_mut_slice::<u32>()[0] = 1;
            let p = push_u32(&[dim as u32, width as u32, t as u32, 0, 0]);
            gpu.submit(&gpu.record(|r| r.dispatch(&bound, &p, [dim.div_ceil(256) as u32, 1, 1])).unwrap(), false).unwrap();
            let (_, rel) = crate::testutil::max_errors(ob.as_slice::<f32>(), &want);
            assert!(rel < 1e-5, "{name}: out rel {rel:.2e}");
            let (_, rel) = crate::testutil::max_errors(sb.as_slice::<f32>(), &end);
            assert!(rel < 1e-5, "{name}: state rel {rel:.2e}");
            // The same inputs as 3 + (t - 3) tokens: the state carries.
            if t > 3 {
                let sb = buf(&st);
                let oa = buf(&vec![f32::NAN; 3 * dim]);
                let b2 = conv.bind(&gpu, &[&xb, &wb, &sb, &oa, &params]).unwrap();
                params.as_mut_slice::<u32>()[0] = 1;
                let p = push_u32(&[dim as u32, width as u32, 3, 0, 0]);
                gpu.submit(&gpu.record(|r| r.dispatch(&b2, &p, [dim.div_ceil(256) as u32, 1, 1])).unwrap(), false).unwrap();
                let x2 = buf(&x[3 * 3 * dim..]);
                let ob2 = buf(&vec![f32::NAN; (t - 3) * dim]);
                let b3 = conv.bind(&gpu, &[&x2, &wb, &sb, &ob2, &params]).unwrap();
                params.as_mut_slice::<u32>()[0] = 4;
                let p = push_u32(&[dim as u32, width as u32, (t - 3) as u32, 0, 0]);
                gpu.submit(&gpu.record(|r| r.dispatch(&b3, &p, [dim.div_ceil(256) as u32, 1, 1])).unwrap(), false).unwrap();
                let mut got = oa.as_slice::<f32>().to_vec();
                got.extend_from_slice(ob2.as_slice::<f32>());
                let (_, rel) = crate::testutil::max_errors(&got, &want);
                assert!(rel < 1e-5, "{name}: split out rel {rel:.2e}");
                let (_, rel) = crate::testutil::max_errors(sb.as_slice::<f32>(), &end);
                assert!(rel < 1e-5, "{name}: split state rel {rel:.2e}");
            }
            n += 1;
        }
        let gate = Kernel::new(&gpu, crate::spirv!("gate_heads"), 2, 16).unwrap();
        for d in cases("gate_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> = name["gate_".len()..].split('x').map(|x| x.parse().unwrap()).collect();
            let (heads, hs) = (f[0], f[1]);
            let (x, g, want) = (arr(&d, "x"), arr(&d, "gates"), arr(&d, "out"));
            let ab = buf(&x);
            let mut q = vec![0.0f32; heads];
            q.copy_from_slice(&g);
            let qb = buf(&q);
            let b = gate.bind(&gpu, &[&ab, &qb]).unwrap();
            let p = push_u32(&[hs as u32, heads as u32, 0, (heads * hs) as u32]);
            gpu.submit(&gpu.record(|r| r.dispatch(&b, &p, [heads as u32, 1, 1])).unwrap(), false).unwrap();
            let (_, rel) = crate::testutil::max_errors(ab.as_slice::<f32>(), &want);
            assert!(rel < 1e-6, "{name}: gate rel {rel:.2e}");
            n += 1;
        }
        println!("LFM3 shaders: {n} cases vs numpy");
        assert!(n >= 24, "only {n} cases");
    }

    /// Gemma 4's element-wise shaders against numpy (tools/gen_kernels.py):
    /// `geglu` on the `gelu_` cases, `softcap` on `softcap_`, `qkv_norm`
    /// (per-head norms, partial RoPE from numpy's table, q × √hs, k and v
    /// stored at the position) on `qknorm_` and its v path without a gain on
    /// `plainnorm_`, `norm_add` on `normadd_`, and `ple_finish` on
    /// `plefinish_`. Relative bounds as the CPU
    /// kernels' (`gemma_elementwise_matches_numpy`), 1e-5 where a norm sums
    /// a head first.
    #[test]
    fn gemma_shaders_match_numpy() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let arr = |d: &std::path::Path, n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
        let buf = |data: &[f32]| {
            let mut b = gpu.buffer(data.len().max(1) * 4).unwrap();
            b.as_mut_slice::<f32>().copy_from_slice(data);
            b
        };
        let run = |b: &Bound, p: &[u8], g: [u32; 3]| gpu.submit(&gpu.record(|r| r.dispatch(b, p, g)).unwrap(), false).unwrap();
        let cases = |prefix: &str| -> Vec<std::path::PathBuf> {
            let mut v: Vec<_> =
                std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
            v.sort();
            v
        };
        let mut n = 0;
        let geglu = Kernel::new(&gpu, crate::spirv!("geglu"), 3, 16).unwrap();
        for d in cases("gelu_") {
            let (g, u, want) = (arr(&d, "gate"), arr(&d, "up"), arr(&d, "out"));
            let (gb, ub, ob) = (buf(&g), buf(&u), buf(&vec![f32::NAN; g.len()]));
            let len = g.len() as u32;
            run(&geglu.bind(&gpu, &[&gb, &ub, &ob]).unwrap(), &push_u32(&[len, len, len, len]), [len.div_ceil(256), 1, 1]);
            let (_, rel) = crate::testutil::max_errors(ob.as_slice::<f32>(), &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", d.display());
            n += 1;
        }
        let softcap = Kernel::new(&gpu, crate::spirv!("softcap"), 1, 8).unwrap();
        for d in cases("softcap_") {
            let (x, want) = (arr(&d, "x"), arr(&d, "out"));
            let xb = buf(&x);
            let p: Vec<u8> = [(x.len() as u32).to_le_bytes(), 30f32.to_le_bytes()].concat();
            run(&softcap.bind(&gpu, &[&xb]).unwrap(), &p, [(x.len() as u32).div_ceil(256), 1, 1]);
            let (_, rel) = crate::testutil::max_errors(xb.as_slice::<f32>(), &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", d.display());
            n += 1;
        }
        let qkv_norm = Kernel::new(&gpu, crate::spirv!("qkv_norm"), 6, 48).unwrap();
        // One token: q (n_q heads), k, v (one head each) in a row; the cache
        // holds `pos + 1` positions, the token's at `pos`.
        let norm_case =
            |q: &[f32], k: &[f32], v: &[f32], qn: &[f32], kn: &[f32], rot: &[f32], hs: usize, pairs: usize, pos: usize, vnorm: bool, qscale: f32| {
                let n_q = q.len() / hs;
                let row: Vec<f32> = [q, k, v].concat();
                let (qkv, qnb, knb) = (buf(&row), buf(qn), buf(kn));
                let (kc, vc) = (buf(&vec![f32::NAN; (pos + 1) * hs]), buf(&vec![f32::NAN; (pos + 1) * hs]));
                let mut params = gpu.buffer((4 + rot.len()) * 4).unwrap();
                params.as_mut_slice::<u32>()[0] = pos as u32;
                params.as_mut_slice::<f32>()[4..].copy_from_slice(rot);
                let b = qkv_norm.bind(&gpu, &[&qkv, &qnb, &knb, &kc, &vc, &params]).unwrap();
                let mut p = push_u32(&[hs as u32, n_q as u32, 1, row.len() as u32, 0, 0, (rot.len() / 2) as u32, pairs as u32, 1, vnorm as u32]);
                p.extend(qscale.to_le_bytes());
                p.extend(1e-6f32.to_le_bytes());
                run(&b, &p, [1, n_q as u32 + 2, 1]);
                let at = pos * hs;
                (qkv.as_slice::<f32>()[..n_q * hs].to_vec(), kc.as_slice::<f32>()[at..at + hs].to_vec(), vc.as_slice::<f32>()[at..at + hs].to_vec())
            };
        for d in cases("qknorm_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> = name["qknorm_".len()..].split('_').map(|x| x.parse().unwrap()).collect();
            let (hs, pairs) = (f[0], f[1]);
            let pos = if hs == 256 { 37 } else { 600 };
            let (q, k, v) = norm_case(
                &arr(&d, "q"),
                &arr(&d, "k"),
                &arr(&d, "v"),
                &arr(&d, "qn"),
                &arr(&d, "kn"),
                &arr(&d, "rot"),
                hs,
                pairs,
                pos,
                true,
                (hs as f32).sqrt(),
            );
            for (what, got, want) in [("q", q, arr(&d, "q_out")), ("k", k, arr(&d, "k_out")), ("v", v, arr(&d, "v_out"))] {
                let (_, rel) = crate::testutil::max_errors(&got, &want);
                assert!(rel < 1e-5, "{name} {what}: rel {rel:.2e}");
            }
            n += 1;
        }
        for d in cases("lfm3qknorm_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> = name["lfm3qknorm_".len()..].split('_').map(|x| x.parse().unwrap()).collect();
            let (hs, pairs) = (f[0], f[1]);
            let pos = 600;
            let (q, k, v) = norm_case(&arr(&d, "q"), &arr(&d, "k"), &arr(&d, "v"), &arr(&d, "qn"), &arr(&d, "kn"), &arr(&d, "rot"), hs, pairs, pos, true, 1.0);
            for (what, got, want) in [("q", q, arr(&d, "q_out")), ("k", k, arr(&d, "k_out")), ("v", v, arr(&d, "v_out"))] {
                let (_, rel) = crate::testutil::max_errors(&got, &want);
                assert!(rel < 1e-5, "{name} {what}: rel {rel:.2e}");
            }
            n += 1;
        }
        // The v path alone (no gain), on each head of the plain-norm cases.
        for d in cases("plainnorm_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let hs: usize = name.rsplit('x').next().unwrap().parse().unwrap();
            if hs % 2 == 1 {
                continue; // RoPE pairs need an even head; 17 is the CPU's odd case
            }
            let (x, want) = (arr(&d, "x"), arr(&d, "out"));
            for (h, (xh, wh)) in x.chunks(hs).zip(want.chunks(hs)).enumerate() {
                let ones = vec![1.0; hs];
                let (_, _, v) = norm_case(&vec![0.0; hs], &vec![0.0; hs], xh, &ones, &ones, &vec![0.0; hs], hs, 0, 0, true, (hs as f32).sqrt());
                let (_, rel) = crate::testutil::max_errors(&v, wh);
                assert!(rel < 1e-5, "{name} head {h}: rel {rel:.2e}");
            }
            n += 1;
        }
        let norm_add = Kernel::new(&gpu, crate::spirv!("norm_add"), 3, 12).unwrap();
        for d in cases("normadd_") {
            let (x, t, w, sc, want) = (arr(&d, "x"), arr(&d, "t"), arr(&d, "w"), arr(&d, "scale")[0], arr(&d, "out"));
            let (xb, tb, wb) = (buf(&x), buf(&t), buf(&w));
            let p: Vec<u8> = [(w.len() as u32).to_le_bytes(), 1e-6f32.to_le_bytes(), sc.to_le_bytes()].concat();
            run(&norm_add.bind(&gpu, &[&xb, &tb, &wb]).unwrap(), &p, [(x.len() / w.len()) as u32, 1, 1]);
            let (_, rel) = crate::testutil::max_errors(xb.as_slice::<f32>(), &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", d.display());
            n += 1;
        }
        let ple_finish = gpu.ple_finish_kernel().unwrap();
        for d in cases("plefinish_") {
            let (p, t, g, cs, want) = (arr(&d, "p"), arr(&d, "t"), arr(&d, "g"), arr(&d, "cs")[0], arr(&d, "out"));
            let pd = g.len();
            let (pb, tb, gb) = (buf(&p), buf(&t), buf(&g));
            let ob = buf(&vec![f32::NAN; p.len()]);
            let push: Vec<u8> = [(pd as u32).to_le_bytes(), 1e-6f32.to_le_bytes(), cs.to_le_bytes(), (pd as f32).sqrt().to_le_bytes()].concat();
            run(&ple_finish.bind(&gpu, &[&pb, &tb, &gb, &ob]).unwrap(), &push, [(p.len() / pd) as u32, 1, 1]);
            let (_, rel) = crate::testutil::max_errors(ob.as_slice::<f32>(), &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", d.display());
            n += 1;
        }
        // The fused steps that end in 8-bit codes, in the nibble-pair order.
        let check_codes = |what: &str, xq: &Buffer, q: &[f32], d: &[f32]| {
            let (raw, mut differ) = (xq.as_slice::<u8>(), 0);
            for (p, &dr) in d.iter().enumerate() {
                let piece = &raw[48 * p..48 * p + 48];
                let got = f32::from_le_bytes(piece[32..36].try_into().unwrap());
                assert!((got - dr).abs() <= dr * 1e-5, "{what} piece {p}: d {got}, numpy {dr}");
                let mut sums = [0i32; 2];
                for k in 0..32 {
                    // Value k: word 2(k / 8) + k % 2, byte (k % 8) / 2.
                    let c = piece[8 * (k / 8) + 4 * (k % 2) + (k % 8) / 2] as i8 as i32;
                    let want = q[32 * p + k] as i32;
                    assert!((c - want).abs() <= 1, "{what} piece {p} value {k}: code {c}, numpy {want}");
                    differ += usize::from(c != want);
                    sums[k / 16] += c;
                }
                for (h, s) in sums.iter().enumerate() {
                    assert_eq!(i32::from_le_bytes(piece[36 + 4 * h..40 + 4 * h].try_into().unwrap()), *s, "{what} piece {p}: sum {h}");
                }
            }
            assert!(differ * 500 <= q.len(), "{what}: {differ} of {} codes differ from numpy", q.len());
        };
        let fused = cases("normaddq_").len() + cases("gegluq_").len();
        assert!(fused >= 7, "{fused} fused cases: regenerate with tools/gen_kernels.py");
        for d in cases("normaddq_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let (x, t, w, g, sc, want) = (arr(&d, "x"), arr(&d, "t"), arr(&d, "w"), arr(&d, "g"), arr(&d, "scale")[0], arr(&d, "out"));
            for (norm, q, dq) in [(true, arr(&d, "qn"), arr(&d, "dn")), (false, arr(&d, "qx"), arr(&d, "dx"))] {
                let (xb, tb, wb, gb, xq) = (buf(&x), buf(&t), buf(&w), buf(&g), gpu.buffer(x.len() / 32 * 48).unwrap());
                let k = gpu.norm_add_quant_kernel(w.len(), norm).unwrap();
                let p: Vec<u8> = [(w.len() as u32).to_le_bytes(), 1e-6f32.to_le_bytes(), sc.to_le_bytes()].concat();
                run(&k.bind(&gpu, &[&xb, &tb, &wb, &gb, &xq]).unwrap(), &p, [(x.len() / w.len()) as u32, 1, 1]);
                let (_, rel) = crate::testutil::max_errors(xb.as_slice::<f32>(), &want);
                assert!(rel < 1e-5, "{name}: x rel {rel:.2e}");
                check_codes(&format!("{name} (norm {norm})"), &xq, &q, &dq);
            }
            n += 1;
        }
        for d in cases("gegluq_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let len: usize = name.rsplit('x').next().unwrap().parse().unwrap();
            let (a, b) = (arr(&d, "a"), arr(&d, "b"));
            for (silu, q, dq) in [(false, arr(&d, "qg"), arr(&d, "dg")), (true, arr(&d, "qs"), arr(&d, "ds"))] {
                let (ab, bb, xq) = (buf(&a), buf(&b), gpu.buffer(a.len() / 32 * 48).unwrap());
                let k = gpu.geglu_quant_kernel(silu).unwrap();
                let l = len as u32;
                run(&k.bind(&gpu, &[&ab, &bb, &xq]).unwrap(), &push_u32(&[l, l, l, (a.len() / len) as u32]), groups_for(a.len() / 32, 64));
                check_codes(&format!("{name} (silu {silu})"), &xq, &q, &dq);
            }
            n += 1;
        }
        println!("Gemma shaders: {n} cases vs numpy");
        assert!(n >= 20, "only {n} cases");
    }

    #[test]
    fn attention_flash_matches_reference() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some((worst, cases)) = prompt_attention_matches(&gpu, true) else { return };
        println!("attention flash: {cases} cases vs numpy, worst {worst:.2e} of max |v|");
        assert!(cases >= 60, "only {cases} golden cases");
    }

    /// Gemma 4's one-pass prompt attention (`attention_flash_gemma.comp`) on
    /// the head sizes the tuned shader stops below: 8 query heads to 1 K/V
    /// head at 256 and 512 (and LFM3's 128), causal, a 256-token tile at
    /// depth 2000, and sliding-window batches past the window
    /// (`gemma_window_8x1x<hs>_p<pos0>_t<nt>_w<window>`). The goldens'
    /// score scale is 1/sqrt(hs); the model folds `qscale` (attn_scale ×
    /// √hs) into q and passes 1/√hs. Same f16-shared-memory bound as the
    /// tuned shader's test.
    #[test]
    fn attention_flash_gemma_matches_reference() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let (Ok(k4), Ok(k8)) = (gpu.attention_flash_gemma_kernel(4), gpu.attention_flash_gemma_kernel(8)) else { return };
        let mut dirs: Vec<_> = std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect();
        dirs.sort();
        let (mut worst, mut tested) = (0.0f32, 0);
        for dir in &dirs {
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let case = if let Some(rest) = name.strip_prefix("gemma_window_") {
                let (shape, tail) = rest.split_once("_p").unwrap();
                let (pos_nt, w) = tail.split_once("_w").unwrap();
                let (pos0, nt) = pos_nt.split_once("_t").unwrap();
                let d: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
                (d[0], d[1], d[2], pos0.parse::<usize>().unwrap(), nt.parse::<usize>().unwrap(), w.parse::<usize>().unwrap())
            } else if let Some(rest) = name.strip_prefix("attention_causal_") {
                let (shape, tail) = rest.split_once("_p").unwrap();
                let (pos0, nt) = tail.split_once("_t").unwrap();
                let d: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
                let (g, parts) = (d[0] / d[1], d[2] / 16);
                if !d[2].is_multiple_of(16) || d[2] > 512 || g == 0 || !(256 / parts).is_multiple_of(g) {
                    continue;
                }
                (d[0], d[1], d[2], pos0.parse().unwrap(), nt.parse().unwrap(), 0)
            } else {
                continue;
            };
            let (nh, nkv, hs, pos0, nt, window) = case;
            if (hs / 16) as u32 > gpu.info.subgroup_size {
                continue;
            }
            let (_, q) = crate::testutil::read_npy(&dir.join("q.npy"));
            let (_, kb) = crate::testutil::read_npy(&dir.join("k.npy"));
            let (_, vb) = crate::testutil::read_npy(&dir.join("v.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let qstride = nh * hs + 2 * nkv * hs;
            let mut qb = gpu.buffer(nt * qstride * 4).unwrap();
            qb.as_mut_slice::<f32>().fill(0.0);
            for tok in 0..nt {
                let (d, s) = (tok * qstride, tok * nh * hs);
                qb.as_mut_slice::<f32>()[d..d + nh * hs].copy_from_slice(&q[s..s + nh * hs]);
            }
            let buf = |v: &[f32]| {
                let mut b = gpu.buffer(v.len() * 4).unwrap();
                b.as_mut_slice::<f32>().copy_from_slice(v);
                b
            };
            let (kb, vb) = (buf(&kb), buf(&vb));
            let mut out = gpu.buffer(nt * nh * hs * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            let mut params = gpu.buffer(4).unwrap();
            params.as_mut_slice::<u32>()[0] = pos0 as u32;
            let scale = 1.0 / (hs as f32).sqrt();
            let mut p = push_u32(&[nh as u32, nkv as u32, hs as u32, 0, qstride as u32, nt as u32, window as u32]);
            p.extend(scale.to_le_bytes());
            let tq = Gpu::flash_tq(hs, nh / nkv);
            // Both tile sizes: 4 positions (the default) and 8.
            for (sub, k) in [(4, &k4), (8, &k8)] {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                let b = k.bind(&gpu, &[&qb, &kb, &vb, &out, &params]).unwrap();
                let cmds = gpu.record(|r| r.dispatch(&b, &p, [nkv as u32, nt.div_ceil(tq) as u32, 1])).unwrap();
                gpu.submit(&cmds, false).unwrap();
                let (abs, _) = crate::testutil::max_errors(out.as_slice::<f32>(), &want);
                let vmax = vb.as_slice::<f32>().iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let bound = 4.0 * 2f32.powi(-11) * vmax;
                assert!(abs <= bound, "{name} SUB {sub}: abs {abs:.2e}, {:.2e} of max |v| (bound {bound:.2e})", abs / vmax);
                worst = worst.max(abs / vmax);
            }
            tested += 1;
        }
        println!("Gemma attention flash (SUB 4 and 8): {tested} cases vs numpy, worst {worst:.2e} of max |v|");
        assert!(tested >= 8, "only {tested} golden cases");
    }

    /// The attention products' f16 product (`attn_mm.comp`, mode 0, no
    /// position masks) on the `gemm_<t>x<d>x<n>` goldens: A = Wᵀ and B = Xᵀ
    /// rounded to f16, out = X · Wᵀ. Each input rounds by 2⁻¹¹ and the
    /// 16-input f16 sums by a few more, so the bound is relative to
    /// max Σ|w||x|.
    #[test]
    fn attn_mm_matches_numpy_gemm() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let (Ok(k16), Ok(k32)) = (gpu.attn_mm_kernel(0, false), gpu.attn_mm_kernel(0, true)) else { return };
        let (mut worst, mut tested) = ([0.0f32; 2], 0);
        for e in std::fs::read_dir(root).unwrap() {
            let dir = e.unwrap().path();
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let Some(shape) = name.strip_prefix("gemm_") else { continue };
            let d: Vec<usize> = shape.split('x').map(|v| v.parse().unwrap()).collect();
            let (t, rows, kd) = (d[0], d[1], d[2]);
            let (_, w) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (_, x) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let (ld, npad) = (rows.next_multiple_of(4), t.next_multiple_of(8));
            let h = crate::quant::f32_to_f16;
            let mut a = gpu.buffer(kd * ld * 2).unwrap();
            let av = a.as_mut_slice::<u16>();
            av.fill(0);
            for r in 0..rows {
                for i in 0..kd {
                    av[i * ld + r] = h(w[r * kd + i]);
                }
            }
            let mut b = gpu.buffer(kd * npad * 2).unwrap();
            let bv = b.as_mut_slice::<u16>();
            bv.fill(0);
            for c in 0..t {
                for i in 0..kd {
                    bv[i * npad + c] = h(x[c * kd + i]);
                }
            }
            let mut o = gpu.buffer(t * rows * 4).unwrap();
            o.as_mut_slice::<f32>().fill(f32::NAN);
            let mut mag = 0.0f32;
            for c in 0..t {
                for r in 0..rows {
                    mag = mag.max((0..kd).map(|i| (w[r * kd + i] * x[c * kd + i]).abs()).sum());
                }
            }
            // f16 sums of 16: a few roundings of the partial sums; f32 sums:
            // the inputs' two roundings (2⁻¹² each) and f32's own.
            for (i, (k, bound)) in [(&k16, 4.0 * 2f32.powi(-11)), (&k32, 2.0 * 2f32.powi(-11))].into_iter().enumerate() {
                o.as_mut_slice::<f32>().fill(f32::NAN);
                let bd = k.bind(&gpu, &[&a, &b, &o]).unwrap();
                let p = push_u32(&[rows as u32, kd as u32, t as u32, npad as u32, rows as u32, (ld / 4) as u32, rows as u32, 0, 0, 1]);
                let cmds = gpu.record(|r| r.dispatch(&bd, &p, [rows.div_ceil(256) as u32, t.div_ceil(8) as u32, 1])).unwrap();
                gpu.submit(&cmds, false).unwrap();
                let (abs, _) = crate::testutil::max_errors(o.as_slice::<f32>(), &want);
                assert!(abs <= bound * mag, "{name} acc32 {}: abs {abs:.2e} against max sum |w||x| {mag:.2e}", i == 1);
                worst[i] = worst[i].max(abs / mag);
            }
            tested += 1;
        }
        println!("attn_mm: {tested} gemm cases vs numpy, worst {:.2e} (f16 sums) / {:.2e} (f32 sums) of max sum |w||x|", worst[0], worst[1]);
        assert!(tested >= 8, "only {tested} golden cases");
    }

    /// Gemma's prompt attention as plain products ([`Gpu::record_attn_gemm`]:
    /// the f16 gathers, the scores, the masked softmax and the output) on
    /// the one-pass shader's goldens with one K/V head: causal at head sizes
    /// 256 and 512 (a 256-token batch at depth 2000 among them) and the
    /// sliding-window cases, before, across and past the window (the real
    /// last batch of a 2048-token prompt among them). q · 1/√hs, the keys,
    /// values and P are rounded to f16; the bound is the one-pass shader's.
    #[test]
    fn attn_gemm_matches_reference() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let (Ok(ks), Ok(ks16)) = (gpu.attn_gemm_kernels(false), gpu.attn_gemm_kernels(true)) else { return };
        let mut dirs: Vec<_> = std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect();
        dirs.sort();
        let (mut worst, mut tested) = (0.0f32, 0);
        for dir in &dirs {
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let parse = |rest: &str, windowed: bool| {
                let (shape, tail) = rest.split_once("_p").unwrap();
                let (pos_nt, w) = if windowed { tail.split_once("_w").unwrap() } else { (tail, "0") };
                let (pos0, nt) = pos_nt.split_once("_t").unwrap();
                let d: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
                (d[0], d[1], d[2], pos0.parse::<usize>().unwrap(), nt.parse::<usize>().unwrap(), w.parse::<usize>().unwrap())
            };
            let (nh, nkv, hs, pos0, nt, window) = if let Some(rest) = name.strip_prefix("gemma_window_") {
                parse(rest, true)
            } else if let Some(rest) = name.strip_prefix("attention_causal_") {
                parse(rest, false)
            } else {
                continue;
            };
            if nkv != 1 || !hs.is_multiple_of(4) {
                continue;
            }
            let (_, q) = crate::testutil::read_npy(&dir.join("q.npy"));
            let (_, kb) = crate::testutil::read_npy(&dir.join("k.npy"));
            let (_, vb) = crate::testutil::read_npy(&dir.join("v.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out.npy"));
            let qstride = nh * hs + 2 * hs;
            let mut qb = gpu.buffer(nt * qstride * 4).unwrap();
            qb.as_mut_slice::<f32>().fill(0.0);
            for tok in 0..nt {
                let (d, s) = (tok * qstride, tok * nh * hs);
                qb.as_mut_slice::<f32>()[d..d + nh * hs].copy_from_slice(&q[s..s + nh * hs]);
            }
            let buf = |v: &[f32]| {
                let mut b = gpu.buffer(v.len() * 4).unwrap();
                b.as_mut_slice::<f32>().copy_from_slice(v);
                b
            };
            let buf16 = |v: &[f32]| {
                let mut b = gpu.buffer(v.len().next_multiple_of(2) * 2).unwrap();
                crate::kernels::kv::f32_to_f16(&mut b.as_mut_slice::<u16>()[..v.len()], v);
                b
            };
            // The cache in f32, then in f16 (the stages round to f16 anyway).
            for (ks, kc, vc) in [(&ks, buf(&kb), buf(&vb)), (&ks16, buf16(&kb), buf16(&vb))] {
                let mut att = gpu.buffer(nt * nh * hs * 4).unwrap();
                att.as_mut_slice::<f32>().fill(f32::NAN);
                let sizes = Gpu::attn_gemm_sizes(nt, nh, hs, pos0 + nt);
                let bufs: [Buffer; 5] = sizes.map(|n| {
                    let mut b = gpu.buffer(n).unwrap();
                    // NaN f32s / f16s: a read of something no step wrote shows.
                    b.as_mut_slice::<u32>().fill(0x7fc0_7e00);
                    b
                });
                let b = gpu.bind_attn_gemm(ks, &qb, &kc, &vc, &bufs, &att).unwrap();
                let shape = AttnGemmShape { hs, g: nh, qstride, kv_dim: hs, cache_off: 0, pos: pos0, ntok: nt, window, scale: 1.0 / (hs as f32).sqrt() };
                let cmds = gpu.record(|r| Gpu::record_attn_gemm(r, &b, &shape, &mut |r, _| r.barrier())).unwrap();
                gpu.submit(&cmds, false).unwrap();
                let (abs, _) = crate::testutil::max_errors(att.as_slice::<f32>(), &want);
                let vmax = vb.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let bound = 4.0 * 2f32.powi(-11) * vmax;
                assert!(abs <= bound, "{name}: abs {abs:.2e}, {:.2e} of max |v| (bound {bound:.2e})", abs / vmax);
                worst = worst.max(abs / vmax);
            }
            tested += 1;
        }
        println!("Gemma attention as products: {tested} cases vs numpy, worst {worst:.2e} of max |v|");
        assert!(tested >= 8, "only {tested} golden cases");
    }
}
