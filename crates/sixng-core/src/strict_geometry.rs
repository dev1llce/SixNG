//! Export one physical drawable LOD without substitution or geometry repair.
use crate::drawable::{decode_mesh_strict, dictionary_members, find_buffers, lod_models, GfxBuffer};
use crate::gltf::{mesh_glb, NodeGroup, TriPrim};
use crate::resource::Resource;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;

fn bytes<'a>(resource: &'a Resource, buffer: &GfxBuffer) -> Result<&'a [u8]> {
    let end = buffer.gfx_off.checked_add(buffer.bytes).context("buffer size overflow")?;
    resource.gfx.get(buffer.gfx_off as usize..end as usize).context("truncated graphics buffer")
}

/// Export ordinary drawables or the main drawable of a fragment. The caller
/// supplies the original indexed resource type and entry ID. No sibling files,
/// nested drawables, materials, textures, or skin are resolved.
pub fn export(resource: &Resource, resource_type: &str, archive: &str, entry: &str, lod: usize) -> Result<(Vec<u8>, Value)> {
    ensure!(lod < 4, "LOD must be a physical slot in 0..=3");
    let root = match resource_type {
        "dr" => {
            ensure!(dictionary_members(resource).is_empty(), "drawable dictionaries are outside strict export");
            0
        }
        "ft" => resource.sys_off(resource.u64(0x18)).context("fragment has no main drawable")?,
        _ => anyhow::bail!("strict geometry requires a drawable (dr) or fragment (ft)"),
    };
    let available: Vec<_> = (0..4).filter(|&i| lod_models(resource, root, i).is_some()).collect();
    let models = lod_models(resource, root, lod)
        .with_context(|| format!("physical LOD slot {lod} is missing or invalid; available slots: {available:?}"))?;
    let buffers = find_buffers(resource);
    let at_buffer: HashMap<_, _> = buffers.iter().map(|buffer| (buffer.struct_off as usize, buffer)).collect();
    let buffer_at = |pointer| {
        resource.sys_off(pointer).and_then(|off| at_buffer.get(&off).copied()).context("unresolved graphics buffer")
    };
    let mut groups = Vec::new();
    let mut draws = Vec::new();
    for (ordinal, model) in models.into_iter().enumerate() {
        // Model pointers address the object header. The geometry array is
        // eight bytes after that header, as in drawable::find_models.
        ensure!(model + 8 + 0x30 <= resource.sys.len(), "truncated model");
        let model = model + 8;
        let count = resource.u16(model + 8) as usize;
        let capacity = resource.u16(model + 10) as usize;
        ensure!(count > 0 && count <= capacity, "invalid model geometry count");
        let geometry_ptrs = resource.sys_off(resource.u64(model)).context("missing model geometry array")?;
        let shader_indices = resource.sys_off(resource.u64(model + 0x18)).context("missing model shader-index array")?;
        ensure!(geometry_ptrs + count * 8 <= resource.sys.len() && shader_indices + count * 2 <= resource.sys.len(),
            "truncated model arrays");
        let mut group = NodeGroup { name: format!("model_{ordinal}_{:x}", model - 8), prims: Vec::new() };
        for draw in 0..count {
            let geometry = resource.sys_off(resource.u64(geometry_ptrs + 8 * draw)).context("unresolved geometry pointer")?;
            ensure!(geometry + 8 + 0x40 <= resource.sys.len(), "truncated geometry");
            let vertex = buffer_at(resource.u64(geometry + 8))?;
            let holder = resource.sys_off(resource.u64(geometry + 8 + 0x38)).context("unresolved index-buffer holder")?;
            let indices = buffer_at(resource.u64(holder))?;
            let header = vertex.mesh_blob.as_ref().context("geometry has no packed vertex stream")?;
            let mesh = decode_mesh_strict(bytes(resource, vertex)?, header, bytes(resource, indices)?)
                .with_context(|| format!("LOD {lod}, model {ordinal}, draw {draw} (system offset {geometry:#x})"))?;
            let name = format!("{}_draw_{draw}_{geometry:x}", group.name);
            let degenerate = mesh.indices.chunks_exact(3).filter(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]).count();
            draws.push(json!({
                "name": name,
                "model_ordinal": ordinal,
                "model_system_offset": model - 8,
                "draw_ordinal": draw,
                "geometry_system_offset": geometry,
                "vertex_buffer_graphics_offset": vertex.gfx_off,
                "index_buffer_graphics_offset": indices.gfx_off,
                "shader_index": resource.u16(shader_indices + 2 * draw),
                "render_mask": resource.sys[model + 0x2c],
                "vertices": mesh.positions.len(),
                "triangles": mesh.indices.len() / 3,
                "index_degenerate_triangles": degenerate,
                "position_axis_order": mesh.axis_order,
                "normals_present": mesh.normals.is_some(),
                "uv_slots": mesh.uvs.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            }));
            group.prims.push(TriPrim {
                name, positions: mesh.positions, normals: mesh.normals, tangents: None,
                uvs: mesh.uvs.into_iter().map(|(_, uv)| uv).collect(),
                colors: mesh.colors, colors1: mesh.colors1, regions: mesh.regions, tint: None,
                indices: mesh.indices, material: None, joints: None, weights: None,
                joints1: None, weights1: None, morphs: Vec::new(),
            });
        }
        groups.push(group);
    }
    let report = json!({
        "schema": 1,
        "source_id": entry,
        "source_archive": archive,
        "resource_type": resource_type,
        "requested_lod": lod,
        "actual_lod": lod,
        "available_lods": available,
        "coordinate_system": crate::export::COORDS,
        "triangle_winding_repaired": false,
        "normals_rebuilt": false,
        "draws": draws,
    });
    let glb = mesh_glb(entry, &groups, &[], &[], json!({"strict_geometry": report}));
    Ok((glb, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{GFX_BASE, SYS_BASE};

    fn u16s(bytes: &mut [u8], at: usize, values: &[u16]) {
        for (i, value) in values.iter().enumerate() {
            bytes[at + 2 * i..at + 2 * i + 2].copy_from_slice(&value.to_le_bytes());
        }
    }

    fn put32(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn ptr(bytes: &mut [u8], at: usize, address: u64) {
        bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
    }

    fn fixture() -> Resource {
        let mut sys = vec![0; 0x600];
        let mut gfx = vec![0; 0x200];
        // One physical slot, with a hole before it. Both draws intentionally
        // reuse the same vertex buffer and have independent shader identity.
        ptr(&mut sys, 0x58, SYS_BASE + 0x100);
        ptr(&mut sys, 0x100, SYS_BASE + 0x160);
        u16s(&mut sys, 0x108, &[1, 1]);
        ptr(&mut sys, 0x160, SYS_BASE + 0x200);
        ptr(&mut sys, 0x208, SYS_BASE + 0x280);
        u16s(&mut sys, 0x210, &[2, 2]);
        ptr(&mut sys, 0x220, SYS_BASE + 0x2a0);
        sys[0x234] = 0b101;
        ptr(&mut sys, 0x280, SYS_BASE + 0x300);
        ptr(&mut sys, 0x288, SYS_BASE + 0x350);
        u16s(&mut sys, 0x2a0, &[7, 11]);
        for (geometry, holder, index) in [(0x300, 0x3d0, 0x4c0), (0x350, 0x3e0, 0x500)] {
            ptr(&mut sys, geometry + 8, SYS_BASE + 0x480);
            ptr(&mut sys, geometry + 0x40, SYS_BASE + holder as u64);
            ptr(&mut sys, holder, SYS_BASE + index);
        }
        for (buffer, offset, length) in [(0x480, 0, 0xa4), (0x4c0, 0xc0, 40), (0x500, 0x100, 40)] {
            put32(&mut sys, buffer + 8, length / 4);
            u16s(&mut sys, buffer + 0xc, &[4, 8]);
            ptr(&mut sys, buffer + 0x18, GFX_BASE + offset);
        }
        put32(&mut gfx, 0, 0x4042);
        put32(&mut gfx, 8, (0x98 / 2) << 8 | 0x21);
        put32(&mut gfx, 0x6c, 2);
        for i in 0..3 {
            put32(&mut gfx, 0x70 + 4 * i, 1.0f32.to_bits());
            put32(&mut gfx, 0x98 + 4 * i, 0xffff); // stored normal faces -Z
        }
        gfx[0x88] = 1;
        gfx[0x91] = 1;
        for (offset, triangle) in [(0xc0, 1 << 7 | 2 << 14), (0x100, 1 << 7 | 1 << 14)] {
            u16s(&mut gfx, offset, &[1]);
            put32(&mut gfx, offset + 4, 1);
            put32(&mut gfx, offset + 8, 3);
            put32(&mut gfx, offset + 12, 2); // three local vertices
            put32(&mut gfx, offset + 28, triangle);
            u16s(&mut gfx, offset + 32, &[0, 1, 2]);
        }
        Resource { sys, gfx, gfx_base: 0 }
    }

    fn glb_json(glb: &[u8]) -> (Value, &[u8]) {
        let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        (serde_json::from_slice(&glb[20..20 + len]).unwrap(), &glb[28 + len..])
    }

    fn accessor_bytes<'a>(doc: &Value, bin: &'a [u8], accessor: &Value, size: usize) -> &'a [u8] {
        let a = &doc["accessors"][accessor.as_u64().unwrap() as usize];
        let b = &doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let start = (b["byteOffset"].as_u64().unwrap_or(0) + a["byteOffset"].as_u64().unwrap_or(0)) as usize;
        &bin[start..start + a["count"].as_u64().unwrap() as usize * size]
    }

    #[test]
    fn strict_geometry_keeps_physical_lod_draw_identity_and_indices() {
        let (glb, report) = export(&fixture(), "dr", "original.rpf", "original_fixture", 1).unwrap();
        assert_eq!(report["actual_lod"], 1);
        assert_eq!(report["source_archive"], "original.rpf");
        assert_eq!(report["available_lods"], json!([1]));
        assert_eq!(report["draws"][0]["shader_index"], 7);
        assert_eq!(report["draws"][1]["shader_index"], 11);
        assert_eq!(report["draws"][0]["geometry_system_offset"], 0x300);
        assert_eq!(report["draws"][1]["geometry_system_offset"], 0x350);
        assert_eq!(report["draws"][0]["render_mask"], 5);
        assert_eq!(report["draws"][1]["index_degenerate_triangles"], 1);
        let (doc, bin) = glb_json(&glb);
        assert_eq!(doc["scenes"][0]["extras"]["strict_geometry"], report);
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 2);
        for (i, expected) in [[0, 1, 2], [0, 1, 1]].into_iter().enumerate() {
            let mesh = &doc["meshes"][i];
            assert_eq!(mesh["name"], report["draws"][i]["name"]);
            let prim = &mesh["primitives"][0];
            let accessor = &prim["indices"];
            let component = doc["accessors"][accessor.as_u64().unwrap() as usize]["componentType"].as_u64().unwrap();
            let width = if component == 5123 { 2 } else { assert_eq!(component, 5125); 4 };
            let indices: Vec<u32> = accessor_bytes(&doc, bin, accessor, width).chunks_exact(width).map(|b| {
                if width == 2 { u32::from(u16::from_le_bytes(b.try_into().unwrap())) }
                else { u32::from_le_bytes(b.try_into().unwrap()) }
            }).collect();
            assert_eq!(indices, expected);
            let normals = accessor_bytes(&doc, bin, &prim["attributes"]["NORMAL"], 12);
            assert_eq!(f32::from_le_bytes(normals[4..8].try_into().unwrap()), -1.0);
        }
    }

    #[test]
    fn strict_geometry_rejects_missing_lod_and_irrecoverable_draws() {
        let mut r = fixture();
        assert!(export(&r, "dr", "original.rpf", "fixture", 0).unwrap_err().to_string().contains("available slots: [1]"));
        // A broken second draw invalidates the selected slot, rather than
        // exporting a successful partial mesh.
        put32(&mut r.gfx, 0x100 + 28, 3 << 7);
        assert!(format!("{:#}", export(&r, "dr", "original.rpf", "fixture", 1).unwrap_err()).contains("invalid meshlet triangle indices"));
        let mut r = fixture();
        put32(&mut r.gfx, 0x98, 0);
        assert!(format!("{:#}", export(&r, "dr", "original.rpf", "fixture", 1).unwrap_err()).contains("stored normal stream"));
        put32(&mut r.gfx, 0x6c, 9);
        assert!(format!("{:#}", export(&r, "dr", "original.rpf", "fixture", 1).unwrap_err()).contains("position-axis order"));
    }

    #[test]
    fn strict_geometry_uses_the_fragment_main_drawable_only() {
        let mut r = fixture();
        ptr(&mut r.sys, 0x18, SYS_BASE + 0x80);
        ptr(&mut r.sys, 0xd8, SYS_BASE + 0x100);
        // The fragment root has a separate valid-looking slot 0.
        ptr(&mut r.sys, 0x50, SYS_BASE + 0x100);
        let (_, report) = export(&r, "ft", "original.rpf", "fragment", 1).unwrap();
        assert_eq!(report["available_lods"], json!([1]));
        assert!(export(&r, "ft", "original.rpf", "fragment", 0).is_err());
    }
}
