// SPDX-License-Identifier: GPL-3.0-or-later
//! Overlay panel.
//!
//! The HUD panel is rasterized on the CPU (off the render thread) into the
//! swapchain's 8-bit format with a 5×7 bitmap font authored in this file.
//! A Vulkan overlay pass then needs no shader: it uploads [`Panel::pixels`]
//! to a host-visible buffer and records one `vkCmdCopyBufferToImage` into the
//! presented image over [`Panel::copy_region`], between
//! `PRESENT_SRC_KHR → TRANSFER_DST_OPTIMAL → PRESENT_SRC_KHR` layout
//! transitions, before `vkQueuePresentKHR`.
// SPEC: VK-1.3, §"Copying Data Between Buffers and Images" (unverified section no.).

use crate::telemetry::Snapshot;

/// Glyph width in font pixels.
pub const GLYPH_W: u32 = 5;
/// Glyph height in font pixels.
pub const GLYPH_H: u32 = 7;
/// Screen pixels per font pixel.
pub const SCALE: u32 = 2;
/// Margin between the panel and the image corner, in pixels.
pub const MARGIN: u32 = 8;
const PAD: u32 = 4;
const CELL_W: u32 = (GLYPH_W + 1) * SCALE;
const CELL_H: u32 = (GLYPH_H + 2) * SCALE;

/// 8-bit, 4-channel image formats the panel can be written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// `VK_FORMAT_R8G8B8A8_*`.
    Rgba8,
    /// `VK_FORMAT_B8G8R8A8_*` (the most common swapchain format).
    Bgra8,
}

const BACKGROUND: [u8; 4] = [12, 14, 22, 255];
const FOREGROUND: [u8; 4] = [120, 255, 170, 255];

/// A rasterized panel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Panel {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Pixel format of [`Self::pixels`].
    pub format: PixelFormat,
    /// Tightly packed rows, 4 bytes per pixel.
    pub pixels: Vec<u8>,
}

/// Destination of the overlay copy (`VkBufferImageCopy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRegion {
    /// `imageOffset.x`.
    pub x: u32,
    /// `imageOffset.y`.
    pub y: u32,
    /// `imageExtent.width` (clipped to the image).
    pub width: u32,
    /// `imageExtent.height` (clipped to the image).
    pub height: u32,
    /// `bufferRowLength` in texels (the unclipped panel width).
    pub buffer_row_length: u32,
}

const FONT: &[(char, [u8; 7])] = &[
    (
        'A',
        [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'B',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        'C',
        [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
    ),
    (
        'D',
        [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        'E',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'F',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'G',
        [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
    ),
    (
        'H',
        [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'I',
        [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        'J',
        [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
    ),
    (
        'K',
        [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'L',
        [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'M',
        [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'N',
        [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
    ),
    (
        'O',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'P',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'Q',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
    ),
    (
        'R',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'S',
        [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        'T',
        [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'U',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'V',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
    ),
    (
        'W',
        [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
    ),
    (
        'X',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
    ),
    (
        'Y',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'Z',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        '0',
        [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
    ),
    (
        '1',
        [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        '2',
        [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
    ),
    (
        '3',
        [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        '4',
        [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
    ),
    (
        '5',
        [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        '6',
        [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '7',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
    ),
    (
        '8',
        [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '9',
        [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
    ),
    (
        '.',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
    ),
    (
        '%',
        [
            0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011,
        ],
    ),
    (
        ':',
        [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
    ),
    (
        '-',
        [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        '/',
        [
            0b00000, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b00000,
        ],
    ),
    (
        '?',
        [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b00000, 0b00100,
        ],
    ),
];

/// The glyph rows for `c` (lower case is drawn as upper case; unknown characters as `?`).
#[must_use]
pub fn glyph(c: char) -> Option<[u8; 7]> {
    if c == ' ' {
        return Some([0; 7]);
    }
    let c = c.to_ascii_uppercase();
    FONT.iter()
        .find(|(k, _)| *k == c)
        .or_else(|| FONT.iter().find(|(k, _)| *k == '?'))
        .map(|(_, g)| *g)
}

impl Panel {
    /// Rasterizes `lines` of text.
    #[must_use]
    pub fn from_lines(lines: &[String], format: PixelFormat) -> Self {
        let cols = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let cols = u32::try_from(cols).unwrap_or(u32::MAX / CELL_W);
        let rows = u32::try_from(lines.len()).unwrap_or(u32::MAX / CELL_H);
        let width = cols.saturating_mul(CELL_W).saturating_add(2 * PAD);
        let height = rows.saturating_mul(CELL_H).saturating_add(2 * PAD);
        let mut panel = Self {
            width,
            height,
            format,
            pixels: Vec::new(),
        };
        let bg = panel.encode(BACKGROUND);
        panel.pixels =
            bg.repeat(usize::try_from(u64::from(width) * u64::from(height)).unwrap_or(0));
        let fg = panel.encode(FOREGROUND);
        for (row, line) in (0u32..).zip(lines) {
            for (col, c) in (0u32..).zip(line.chars()) {
                let Some(g) = glyph(c) else { continue };
                let ox = PAD + col * CELL_W;
                let oy = PAD + row * CELL_H + SCALE;
                for (gy, bits) in (0u32..).zip(g) {
                    for gx in 0..GLYPH_W {
                        if bits & (1 << (GLYPH_W - 1 - gx)) != 0 {
                            panel.fill(ox + gx * SCALE, oy + gy * SCALE, SCALE, fg);
                        }
                    }
                }
            }
        }
        panel
    }

    /// Rasterizes the HUD panel for a telemetry snapshot.
    #[must_use]
    pub fn from_snapshot(s: &Snapshot, format: PixelFormat) -> Self {
        Self::from_lines(&s.panel_lines(), format)
    }

    fn encode(&self, rgba: [u8; 4]) -> [u8; 4] {
        match self.format {
            PixelFormat::Rgba8 => rgba,
            PixelFormat::Bgra8 => [rgba[2], rgba[1], rgba[0], rgba[3]],
        }
    }

    fn fill(&mut self, x: u32, y: u32, size: u32, px: [u8; 4]) {
        for yy in y..y.saturating_add(size).min(self.height) {
            for xx in x..x.saturating_add(size).min(self.width) {
                let at = (u64::from(yy) * u64::from(self.width) + u64::from(xx)) * 4;
                let Ok(at) = usize::try_from(at) else { return };
                if let Some(dst) = self.pixels.get_mut(at..at + 4) {
                    dst.copy_from_slice(&px);
                }
            }
        }
    }

    /// RGBA value of one pixel, independent of the storage format (tests and tools).
    #[must_use]
    pub fn rgba_at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let at = usize::try_from((u64::from(y) * u64::from(self.width) + u64::from(x)) * 4).ok()?;
        let p = self.pixels.get(at..at + 4)?;
        Some(match self.format {
            PixelFormat::Rgba8 => [p[0], p[1], p[2], p[3]],
            PixelFormat::Bgra8 => [p[2], p[1], p[0], p[3]],
        })
    }

    /// Where the panel goes in an image of `image_width × image_height`
    /// (top-left corner, clipped); `None` if the image is too small to show any of it.
    #[must_use]
    pub fn copy_region(&self, image_width: u32, image_height: u32) -> Option<CopyRegion> {
        let width = self.width.min(image_width.saturating_sub(MARGIN));
        let height = self.height.min(image_height.saturating_sub(MARGIN));
        (width > 0 && height > 0).then_some(CopyRegion {
            x: MARGIN,
            y: MARGIN,
            width,
            height,
            buffer_row_length: self.width,
        })
    }
}
