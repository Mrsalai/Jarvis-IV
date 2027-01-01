//! DXGI Desktop Duplication screen capturer with reusable staging texture and
//! change-driven frame wait helpers. Falls back to GDI when unavailable.

use anyhow::{Result, anyhow, bail};

/// Crops `(crop_x, crop_y, crop_w, crop_h)` out of a tightly-packed `src_w x src_h`
/// BGRA framebuffer and scales it into a packed `dst_w x dst_h` RGB buffer using
/// nearest/bilinear-safe integer math with zero unchecked indexing.
pub(crate) fn crop_and_scale_bgra_to_rgb(
    bgra: &[u8],
    src_w: usize,
    src_h: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    if src_w == 0 || src_h == 0 || crop_w == 0 || crop_h == 0 || dst_w == 0 || dst_h == 0 {
        bail!(
            "invalid crop/scale dimensions: src={src_w}x{src_h} crop={crop_w}x{crop_h} dst={dst_w}x{dst_h}"
        );
    }
    let crop_right = crop_x
        .checked_add(crop_w)
        .ok_or_else(|| anyhow!("crop right overflow"))?;
    let crop_bottom = crop_y
        .checked_add(crop_h)
        .ok_or_else(|| anyhow!("crop bottom overflow"))?;
    if crop_right > src_w || crop_bottom > src_h {
        bail!(
            "crop rect ({crop_x},{crop_y},{crop_w}x{crop_h}) exceeds source ({src_w}x{src_h})"
        );
    }
    let required_bgra = src_w
        .checked_mul(src_h)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| anyhow!("source BGRA size overflow"))?;
    if bgra.len() < required_bgra {
        bail!(
            "source BGRA buffer too small: got {}, need {required_bgra}",
            bgra.len()
        );
    }
    let rgb_len = dst_w
        .checked_mul(dst_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| anyhow!("destination RGB size overflow"))?;
    let mut rgb = Vec::with_capacity(rgb_len);

    // Fast path for 1:1 copy without scaling.
    if crop_w == dst_w && crop_h == dst_h {
        let row_bytes = crop_w
            .checked_mul(4)
            .ok_or_else(|| anyhow!("row byte size overflow"))?;
        for dy in 0..dst_h {
            let sy = crop_y.saturating_add(dy);
            let start = sy
                .saturating_mul(src_w)
                .saturating_add(crop_x)
                .saturating_mul(4);
            let end = start.saturating_add(row_bytes);
            let row = bgra
                .get(start..end)
                .ok_or_else(|| anyhow!("BGRA row slice out of bounds"))?;
            for px in row.as_chunks::<4>().0 {
                let [b, g, r, _a] = *px;
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }
        return Ok(rgb);
    }

    // Bilinear downscale / upscale with fixed-point arithmetic (8 fractional bits).
    let max_x = crop_w.saturating_sub(1);
    let max_y = crop_h.saturating_sub(1);
    let src_w_minus_1 = max_x as u64;
    let src_h_minus_1 = max_y as u64;
    let dst_w_denom = dst_w.saturating_sub(1).max(1) as u64;
    let dst_h_denom = dst_h.saturating_sub(1).max(1) as u64;

    for dy in 0..dst_h {
        let fy_fp = if dst_h == 1 {
            0u64
        } else {
            ((dy as u64).saturating_mul(src_h_minus_1) << 8) / dst_h_denom
        };
        let iy0 = (fy_fp >> 8) as usize;
        let wy1 = (fy_fp & 0xFF) as u32;
        let wy0 = 256u32.saturating_sub(wy1);
        let sy0 = crop_y.saturating_add(iy0.min(max_y));
        let sy1 = crop_y.saturating_add(iy0.saturating_add(1).min(max_y));
        let row0_base = sy0.saturating_mul(src_w);
        let row1_base = sy1.saturating_mul(src_w);

        for dx in 0..dst_w {
            let fx_fp = if dst_w == 1 {
                0u64
            } else {
                ((dx as u64).saturating_mul(src_w_minus_1) << 8) / dst_w_denom
            };
            let ix0 = (fx_fp >> 8) as usize;
            let wx1 = (fx_fp & 0xFF) as u32;
            let wx0 = 256u32.saturating_sub(wx1);
            let sx0 = crop_x.saturating_add(ix0.min(max_x));
            let sx1 = crop_x.saturating_add(ix0.saturating_add(1).min(max_x));

            let o00 = row0_base.saturating_add(sx0).saturating_mul(4);
            let o10 = row0_base.saturating_add(sx1).saturating_mul(4);
            let o01 = row1_base.saturating_add(sx0).saturating_mul(4);
            let o11 = row1_base.saturating_add(sx1).saturating_mul(4);

            let p00 = bgra
                .get(o00..o00.saturating_add(4))
                .ok_or_else(|| anyhow!("BGRA sample o00 out of bounds"))?;
            let p10 = bgra
                .get(o10..o10.saturating_add(4))
                .ok_or_else(|| anyhow!("BGRA sample o10 out of bounds"))?;
            let p01 = bgra
                .get(o01..o01.saturating_add(4))
                .ok_or_else(|| anyhow!("BGRA sample o01 out of bounds"))?;
            let p11 = bgra
                .get(o11..o11.saturating_add(4))
                .ok_or_else(|| anyhow!("BGRA sample o11 out of bounds"))?;

            let w00 = wx0.saturating_mul(wy0);
            let w10 = wx1.saturating_mul(wy0);
            let w01 = wx0.saturating_mul(wy1);
            let w11 = wx1.saturating_mul(wy1);

            let b = (u32::from(p00.first().copied().unwrap_or(0)).saturating_mul(w00)
                + u32::from(p10.first().copied().unwrap_or(0)).saturating_mul(w10)
                + u32::from(p01.first().copied().unwrap_or(0)).saturating_mul(w01)
                + u32::from(p11.first().copied().unwrap_or(0)).saturating_mul(w11)
                + 32768)
                >> 16;
            let g = (u32::from(p00.get(1).copied().unwrap_or(0)).saturating_mul(w00)
                + u32::from(p10.get(1).copied().unwrap_or(0)).saturating_mul(w10)
                + u32::from(p01.get(1).copied().unwrap_or(0)).saturating_mul(w01)
                + u32::from(p11.get(1).copied().unwrap_or(0)).saturating_mul(w11)
                + 32768)
                >> 16;
            let r = (u32::from(p00.get(2).copied().unwrap_or(0)).saturating_mul(w00)
                + u32::from(p10.get(2).copied().unwrap_or(0)).saturating_mul(w10)
                + u32::from(p01.get(2).copied().unwrap_or(0)).saturating_mul(w01)
                + u32::from(p11.get(2).copied().unwrap_or(0)).saturating_mul(w11)
                + 32768)
                >> 16;

            rgb.push(r.min(255) as u8);
            rgb.push(g.min(255) as u8);
            rgb.push(b.min(255) as u8);
        }
    }

    Ok(rgb)
}

#[cfg(target_os = "windows")]
mod imp {
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result, anyhow, bail};
    use windows::Win32::Graphics::Direct3D::{
        D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0,
    };
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
        D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, IDXGIAdapter, IDXGIDevice,
        IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
    };
    use windows::core::Interface;

    use crate::desktop_control::ScreenRect;

    struct FrameReleaseGuard<'a>(&'a IDXGIOutputDuplication);
    impl Drop for FrameReleaseGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.ReleaseFrame() };
        }
    }

    struct MapGuard<'a> {
        context: &'a ID3D11DeviceContext,
        staging: &'a ID3D11Texture2D,
    }
    impl Drop for MapGuard<'_> {
        fn drop(&mut self) {
            unsafe { self.context.Unmap(self.staging, 0) };
        }
    }

    struct DxgiSession {
        _device: ID3D11Device,
        context: ID3D11DeviceContext,
        duplication: IDXGIOutputDuplication,
        staging: ID3D11Texture2D,
        output_rect: ScreenRect,
        last_bgra: Vec<u8>,
        has_frame: bool,
    }

    // SAFETY: DxgiSession is only ever accessed while holding the DXGI_SESSION mutex.
    // D3D11/DXGI interfaces created here support free-threaded use when externally serialized.
    unsafe impl Send for DxgiSession {}

    static DXGI_SESSION: OnceLock<Mutex<Option<DxgiSession>>> = OnceLock::new();

    fn session_cell() -> &'static Mutex<Option<DxgiSession>> {
        DXGI_SESSION.get_or_init(|| Mutex::new(None))
    }

    impl DxgiSession {
        fn create() -> Result<Self> {
            unsafe {
                let mut device: Option<ID3D11Device> = None;
                let mut context: Option<ID3D11DeviceContext> = None;
                let feature_levels = [D3D_FEATURE_LEVEL_11_0];
                let flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;

                let hw_res = D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    windows::Win32::Foundation::HMODULE::default(),
                    flags,
                    Some(&feature_levels),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                );
                if hw_res.is_err() {
                    D3D11CreateDevice(
                        None,
                        D3D_DRIVER_TYPE_WARP,
                        windows::Win32::Foundation::HMODULE::default(),
                        flags,
                        Some(&feature_levels),
                        D3D11_SDK_VERSION,
                        Some(&mut device),
                        None,
                        Some(&mut context),
                    )
                    .context("D3D11CreateDevice (WARP) failed")?;
                }

                let device = device.ok_or_else(|| anyhow!("D3D11CreateDevice returned no device"))?;
                let context =
                    context.ok_or_else(|| anyhow!("D3D11CreateDevice returned no context"))?;

                let dxgi_device: IDXGIDevice = device
                    .cast()
                    .context("failed to cast ID3D11Device to IDXGIDevice")?;
                let adapter: IDXGIAdapter = dxgi_device
                    .GetAdapter()
                    .context("IDXGIDevice::GetAdapter failed")?;
                let output = adapter
                    .EnumOutputs(0)
                    .context("IDXGIAdapter::EnumOutputs(0) failed")?;
                let output_desc = output
                    .GetDesc()
                    .context("IDXGIOutput::GetDesc failed")?;
                let rect = output_desc.DesktopCoordinates;
                let width = rect.right.saturating_sub(rect.left);
                let height = rect.bottom.saturating_sub(rect.top);
                if width <= 0 || height <= 0 {
                    bail!("invalid DXGI output dimensions: {width}x{height}");
                }

                let output1: IDXGIOutput1 = output
                    .cast()
                    .context("failed to cast IDXGIOutput to IDXGIOutput1")?;
                let duplication = output1
                    .DuplicateOutput(&device)
                    .context("IDXGIOutput1::DuplicateOutput failed")?;

                let staging_desc = D3D11_TEXTURE2D_DESC {
                    Width: width as u32,
                    Height: height as u32,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_STAGING,
                    BindFlags: 0,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    MiscFlags: 0,
                };
                let mut staging: Option<ID3D11Texture2D> = None;
                device
                    .CreateTexture2D(&staging_desc, None, Some(&mut staging))
                    .context("ID3D11Device::CreateTexture2D staging failed")?;
                let staging =
                    staging.ok_or_else(|| anyhow!("CreateTexture2D returned no staging texture"))?;

                let buf_len = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|px| px.checked_mul(4))
                    .ok_or_else(|| anyhow!("DXGI framebuffer size overflow"))?;

                Ok(Self {
                    _device: device,
                    context,
                    duplication,
                    staging,
                    output_rect: ScreenRect {
                        x: rect.left,
                        y: rect.top,
                        width,
                        height,
                    },
                    last_bgra: vec![0u8; buf_len],
                    has_frame: false,
                })
            }
        }

        fn acquire_into_cache(&mut self, timeout_ms: u32) -> Result<bool> {
            unsafe {
                let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
                let mut resource: Option<IDXGIResource> = None;
                let res = self
                    .duplication
                    .AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource);
                if let Err(err) = res {
                    if err.code() == DXGI_ERROR_WAIT_TIMEOUT {
                        return Ok(false);
                    }
                    return Err(anyhow!("DXGI AcquireNextFrame failed: {err}"));
                }
                let _release = FrameReleaseGuard(&self.duplication);
                let Some(resource) = resource else {
                    return Ok(false);
                };
                let texture: ID3D11Texture2D = resource
                    .cast()
                    .context("failed to cast desktop frame to ID3D11Texture2D")?;
                self.context.CopyResource(&self.staging, &texture);

                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context
                    .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .context("ID3D11DeviceContext::Map failed")?;
                let _unmap = MapGuard {
                    context: &self.context,
                    staging: &self.staging,
                };
                if mapped.pData.is_null() {
                    bail!("DXGI staging map returned null pointer");
                }

                let src_w = self.output_rect.width as usize;
                let src_h = self.output_rect.height as usize;
                let row_bytes = src_w.saturating_mul(4);
                let row_pitch = mapped.RowPitch as usize;
                if row_pitch < row_bytes {
                    bail!("DXGI mapped RowPitch ({row_pitch}) < row bytes ({row_bytes})");
                }
                let total_src = row_pitch
                    .checked_mul(src_h)
                    .ok_or_else(|| anyhow!("DXGI mapped buffer size overflow"))?;
                let src_slice = std::slice::from_raw_parts(mapped.pData as *const u8, total_src);

                for y in 0..src_h {
                    let src_start = y.saturating_mul(row_pitch);
                    let src_end = src_start.saturating_add(row_bytes);
                    let dst_start = y.saturating_mul(row_bytes);
                    let dst_end = dst_start.saturating_add(row_bytes);
                    if let (Some(src_row), Some(dst_row)) = (
                        src_slice.get(src_start..src_end),
                        self.last_bgra.get_mut(dst_start..dst_end),
                    ) {
                        dst_row.copy_from_slice(src_row);
                    }
                }

                self.has_frame = true;
                Ok(true)
            }
        }
    }

    fn ensure_session(slot: &mut Option<DxgiSession>) -> Result<&mut DxgiSession> {
        if slot.is_none() {
            *slot = Some(DxgiSession::create()?);
        }
        slot.as_mut()
            .ok_or_else(|| anyhow!("DXGI session unavailable after init"))
    }

    pub(crate) fn drain_pending_frame() {
        let Ok(mut guard) = session_cell().lock() else {
            return;
        };
        if let Some(session) = guard.as_mut()
            && session.acquire_into_cache(0).is_err()
        {
            *guard = None;
        }
    }

    pub(crate) fn wait_for_frame_change(
        max_wait: Duration,
        settle_debounce: Duration,
        is_cancelled: impl Fn() -> bool,
    ) -> Option<bool> {
        let Ok(mut guard) = session_cell().lock() else {
            return None;
        };
        let session = match ensure_session(&mut guard) {
            Ok(s) => s,
            Err(_) => {
                *guard = None;
                return None;
            }
        };

        let deadline = Instant::now() + max_wait;
        let mut changed = false;
        loop {
            if is_cancelled() {
                return Some(changed);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let slice_ms = remaining.as_millis().min(35) as u32;
            match session.acquire_into_cache(slice_ms) {
                Ok(true) => {
                    changed = true;
                    break;
                }
                Ok(false) => {}
                Err(_) => {
                    *guard = None;
                    return None;
                }
            }
        }

        if changed && !settle_debounce.is_zero() {
            let debounce_deadline = Instant::now() + settle_debounce;
            loop {
                if is_cancelled() {
                    break;
                }
                let remaining = debounce_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let slice_ms = remaining.as_millis().min(15) as u32;
                match session.acquire_into_cache(slice_ms) {
                    Ok(true) => continue,
                    Ok(false) => break,
                    Err(_) => {
                        *guard = None;
                        break;
                    }
                }
            }
        }

        Some(changed)
    }

    pub(crate) fn capture_rgb_rect_scaled(
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        target_w: i32,
        target_h: i32,
    ) -> Result<Vec<u8>> {
        if width <= 0 || height <= 0 || target_w <= 0 || target_h <= 0 {
            bail!("invalid capture dimensions: {width}x{height} -> {target_w}x{target_h}");
        }
        let Ok(mut guard) = session_cell().lock() else {
            bail!("DXGI session lock poisoned");
        };
        let session = match ensure_session(&mut guard) {
            Ok(s) => s,
            Err(err) => {
                *guard = None;
                return Err(err);
            }
        };

        let out = session.output_rect;
        let out_right = out.x.saturating_add(out.width);
        let out_bottom = out.y.saturating_add(out.height);
        let req_right = x.saturating_add(width);
        let req_bottom = y.saturating_add(height);
        if x < out.x || y < out.y || req_right > out_right || req_bottom > out_bottom {
            bail!("requested rect outside primary DXGI output bounds");
        }

        let timeout_ms = if session.has_frame { 0 } else { 100 };
        if let Err(err) = session.acquire_into_cache(timeout_ms) {
            *guard = None;
            return Err(err);
        }
        if !session.has_frame {
            bail!("DXGI did not deliver an initial frame yet");
        }

        let crop_x = (x - out.x) as usize;
        let crop_y = (y - out.y) as usize;
        super::crop_and_scale_bgra_to_rgb(
            &session.last_bgra,
            out.width as usize,
            out.height as usize,
            crop_x,
            crop_y,
            width as usize,
            height as usize,
            target_w as usize,
            target_h as usize,
        )
    }
}

#[cfg(target_os = "windows")]
pub(crate) use imp::{capture_rgb_rect_scaled, drain_pending_frame, wait_for_frame_change};
