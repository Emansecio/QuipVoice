#!/usr/bin/env swift
import AppKit
import CoreGraphics
import Foundation

// Renders a macOS HIG-compliant AppIcon for Quip Voice (Google Luminous Design / Gemini Core).
// Usage: swift generate_icon.swift <out_master_png> <out_icns>

func makeContinuousSquirclePath(in rect: CGRect, radius r: CGFloat) -> CGPath {
    // Smooth superellipse-inspired continuous curve path approximating Apple's macOS squircle.
    let path = CGMutablePath()
    let minX = rect.minX, maxX = rect.maxX
    let minY = rect.minY, maxY = rect.maxY
    let k: CGFloat = r * 1.28 // extended handle reach for Apple continuous corner feel
    let c: CGFloat = r * 0.45 // bezier control pull

    path.move(to: CGPoint(x: minX + k, y: maxY))
    path.addLine(to: CGPoint(x: maxX - k, y: maxY))
    path.addCurve(to: CGPoint(x: maxX, y: maxY - k),
                  control1: CGPoint(x: maxX - c, y: maxY),
                  control2: CGPoint(x: maxX, y: maxY - c))

    path.addLine(to: CGPoint(x: maxX, y: minY + k))
    path.addCurve(to: CGPoint(x: maxX - k, y: minY),
                  control1: CGPoint(x: maxX, y: minY + c),
                  control2: CGPoint(x: maxX - c, y: minY))

    path.addLine(to: CGPoint(x: minX + k, y: minY))
    path.addCurve(to: CGPoint(x: minX, y: minY + k),
                  control1: CGPoint(x: minX + c, y: minY),
                  control2: CGPoint(x: minX, y: minY + c))

    path.addLine(to: CGPoint(x: minX, y: maxY - k))
    path.addCurve(to: CGPoint(x: minX + k, y: maxY),
                  control1: CGPoint(x: minX, y: maxY - c),
                  control2: CGPoint(x: minX + c, y: maxY))
    path.closeSubpath()
    return path
}

func rgba(_ hex: UInt32, _ alpha: CGFloat = 1.0) -> CGColor {
    let r = CGFloat((hex >> 16) & 0xFF) / 255.0
    let g = CGFloat((hex >> 8) & 0xFF) / 255.0
    let b = CGFloat(hex & 0xFF) / 255.0
    return CGColor(colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, components: [r, g, b, alpha])!
}

func renderIcon(size px: Int) -> CGImage {
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(
        data: nil,
        width: px,
        height: px,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.interpolationQuality = .high

    let s = CGFloat(px) / 1024.0
    ctx.clear(CGRect(x: 0, y: 0, width: px, height: px))

    // Apple macOS icon grid: 824x824 squircle centered on 1024x1024 canvas (100px safe margin).
    let box = CGRect(x: 100.0 * s, y: 100.0 * s, width: 824.0 * s, height: 824.0 * s)
    let squircle = makeContinuousSquirclePath(in: box, radius: 185.0 * s)

    // 1. Soft macOS Dock ambient drop shadow
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -14.0 * s), blur: 28.0 * s, color: rgba(0x000000, 0.42))
    ctx.addPath(squircle)
    ctx.setFillColor(rgba(0x0B0C10, 1.0))
    ctx.fillPath()
    ctx.restoreGState()

    // 2. Clipped dark Luminous interior
    ctx.saveGState()
    ctx.addPath(squircle)
    ctx.clip()

    // Vertical tonal obsidian gradient (top-lit studio surface)
    let bgGrad = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x181B25, 1.0), rgba(0x0D0F15, 1.0), rgba(0x07080C, 1.0)] as CFArray,
        locations: [0.0, 0.52, 1.0]
    )!
    ctx.drawLinearGradient(
        bgGrad,
        start: CGPoint(x: 512.0 * s, y: box.maxY),
        end: CGPoint(x: 512.0 * s, y: box.minY),
        options: []
    )

    // Subtle Gemini Core ambient radial blooms (left blue, right violet)
    let blueBloom = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x4285F4, 0.24), rgba(0x4285F4, 0.06), rgba(0x4285F4, 0.0)] as CFArray,
        locations: [0.0, 0.45, 1.0]
    )!
    ctx.drawRadialGradient(
        blueBloom,
        startCenter: CGPoint(x: 340.0 * s, y: 620.0 * s),
        startRadius: 0,
        endCenter: CGPoint(x: 340.0 * s, y: 620.0 * s),
        endRadius: 430.0 * s,
        options: []
    )

    let violetBloom = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x8B5CF6, 0.24), rgba(0x8B5CF6, 0.06), rgba(0x8B5CF6, 0.0)] as CFArray,
        locations: [0.0, 0.45, 1.0]
    )!
    ctx.drawRadialGradient(
        violetBloom,
        startCenter: CGPoint(x: 690.0 * s, y: 400.0 * s),
        startRadius: 0,
        endCenter: CGPoint(x: 690.0 * s, y: 400.0 * s),
        endRadius: 430.0 * s,
        options: []
    )

    // Subtle inner capsule glow behind the center waveform mark
    let coreGlow = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x6366F1, 0.22), rgba(0x4285F4, 0.08), rgba(0x000000, 0.0)] as CFArray,
        locations: [0.0, 0.45, 1.0]
    )!
    ctx.drawRadialGradient(
        coreGlow,
        startCenter: CGPoint(x: 512.0 * s, y: 512.0 * s),
        startRadius: 0,
        endCenter: CGPoint(x: 512.0 * s, y: 512.0 * s),
        endRadius: 310.0 * s,
        options: []
    )

    // Subtle top specular sheen arc inside squircle
    let topSheen = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0xFFFFFF, 0.14), rgba(0xFFFFFF, 0.0)] as CFArray,
        locations: [0.0, 1.0]
    )!
    ctx.drawLinearGradient(
        topSheen,
        start: CGPoint(x: 512.0 * s, y: box.maxY),
        end: CGPoint(x: 512.0 * s, y: box.maxY - 190.0 * s),
        options: []
    )

    // 3. Signature Quip 7-bar symmetric luminous waveform (reads cleanly from 16px to 1024px)
    let barHeights: [CGFloat] = [132.0, 248.0, 376.0, 480.0, 376.0, 248.0, 132.0]
    let barColorsTop: [UInt32] = [0x60A5FA, 0x8AB4F8, 0xF8FAFC, 0xFFFFFF, 0xF5F3FF, 0xC4B5FD, 0xA78BFA]
    let barColorsBot: [UInt32] = [0x3B82F6, 0x60A5FA, 0xDBEAFE, 0xEFF6FF, 0xEDE9FE, 0xA78BFA, 0x7C3AED]

    // Use 5 bold bars at tiny 16px size so zero pixel blending occurs, 7 bars at >=32px
    let useFive = px <= 20
    let indices = useFive ? [1, 2, 3, 4, 5] : [0, 1, 2, 3, 4, 5, 6]
    let barW: CGFloat = (useFive ? 68.0 : 50.0) * s
    let gap: CGFloat  = (useFive ? 42.0 : 34.0) * s
    let count = CGFloat(indices.count)
    let totalW = count * barW + (count - 1.0) * gap
    let startX = (CGFloat(px) - totalW) * 0.5

    for (pos, idx) in indices.enumerated() {
        let h = barHeights[idx] * s
        let x = startX + CGFloat(pos) * (barW + gap)
        let y = (CGFloat(px) - h) * 0.5
        let r = barW * 0.5
        let barRect = CGRect(x: x, y: y, width: barW, height: h)
        let barPath = CGPath(roundedRect: barRect, cornerWidth: r, cornerHeight: r, transform: nil)

        // Subtle luminous halo under center bars
        if idx >= 2 && idx <= 4 {
            ctx.saveGState()
            let haloColor = idx == 3 ? rgba(0x8AB4F8, 0.35) : rgba(0x8B5CF6, 0.24)
            ctx.setShadow(offset: .zero, blur: 24.0 * s, color: haloColor)
            ctx.addPath(barPath)
            ctx.setFillColor(rgba(0xFFFFFF, 0.85))
            ctx.fillPath()
            ctx.restoreGState()
        }

        ctx.saveGState()
        ctx.addPath(barPath)
        ctx.clip()
        let g = CGGradient(
            colorsSpace: cs,
            colors: [rgba(barColorsTop[idx], 1.0), rgba(barColorsBot[idx], 1.0)] as CFArray,
            locations: [0.0, 1.0]
        )!
        ctx.drawLinearGradient(
            g,
            start: CGPoint(x: barRect.midX, y: barRect.maxY),
            end: CGPoint(x: barRect.midX, y: barRect.minY),
            options: []
        )
        ctx.restoreGState()
    }

    // 4. Spectral Luminous inner rim stroke (Gemini Core #4285F4 -> #8B5CF6)
    let rimInset = 5.5 * s
    let rimBox = box.insetBy(dx: rimInset, dy: rimInset)
    let rimPath = makeContinuousSquirclePath(in: rimBox, radius: (185.0 - 5.5) * s)
    let rimStrokeW = max(1.25, 11.0 * s)

    ctx.saveGState()
    ctx.addPath(rimPath)
    ctx.setLineWidth(rimStrokeW)
    ctx.replacePathWithStrokedPath()
    ctx.clip()
    let rimGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            rgba(0x60A5FA, 0.92),
            rgba(0x4285F4, 0.88),
            rgba(0x8B5CF6, 0.92),
            rgba(0xC084FC, 0.80)
        ] as CFArray,
        locations: [0.0, 0.35, 0.72, 1.0]
    )!
    ctx.drawLinearGradient(
        rimGrad,
        start: CGPoint(x: box.minX, y: box.maxY),
        end: CGPoint(x: box.maxX, y: box.minY),
        options: []
    )
    ctx.restoreGState()

    // Crisp hairline inner highlight (subtle glass rim catchlight)
    ctx.saveGState()
    let hiBox = box.insetBy(dx: 12.0 * s, dy: 12.0 * s)
    let hiPath = makeContinuousSquirclePath(in: hiBox, radius: (185.0 - 12.0) * s)
    ctx.addPath(hiPath)
    ctx.setLineWidth(max(0.75, 2.5 * s))
    ctx.setStrokeColor(rgba(0xFFFFFF, 0.14))
    ctx.strokePath()
    ctx.restoreGState()

    ctx.restoreGState() // unclip squircle

    return ctx.makeImage()!
}

func savePNG(_ image: CGImage, to url: URL) throws {
    let rep = NSBitmapImageRep(cgImage: image)
    guard let data = rep.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "QuipIcon", code: 1, userInfo: [NSLocalizedDescriptionKey: "PNG encode failed"])
    }
    try data.write(to: url)
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: generate_icon.swift <out_master_png> <out_icns>\n", stderr)
    exit(1)
}

let masterURL = URL(fileURLWithPath: args[1])
let icnsURL = URL(fileURLWithPath: args[2])
let fm = FileManager.default

try fm.createDirectory(at: masterURL.deletingLastPathComponent(), withIntermediateDirectories: true)
try fm.createDirectory(at: icnsURL.deletingLastPathComponent(), withIntermediateDirectories: true)

let tmpDir = fm.temporaryDirectory.appendingPathComponent("QuipIcon-\(UUID().uuidString).iconset")
try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
defer { try? fm.removeItem(at: tmpDir) }

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

var masterImg: CGImage?
for (name, px) in specs {
    let img = renderIcon(size: px)
    try savePNG(img, to: tmpDir.appendingPathComponent(name))
    if px == 1024 { masterImg = img }
}

if let m = masterImg {
    try savePNG(m, to: masterURL)
}

let proc = Process()
proc.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
proc.arguments = ["-c", "icns", tmpDir.path, "-o", icnsURL.path]
try proc.run()
proc.waitUntilExit()
if proc.terminationStatus != 0 {
    fputs("iconutil failed with status \(proc.terminationStatus)\n", stderr)
    exit(proc.terminationStatus)
}
print("Generated \(masterURL.path) and \(icnsURL.path)")
