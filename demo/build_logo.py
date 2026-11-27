"""The Matchev logo as plain SVG paths (no font needed to view it): a mark of matched record bars (one payment settling two
invoices, one settling one, one left over) and the wordmark in IBM Plex Mono Medium, as imajev's logo is built.

    python demo/build_logo.py <IBMPlexMono-Medium.ttf>   # needs fonttools; writes docs/assets/brand/logo-{light,dark}.svg
"""
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

SIZE, X0, BASE = 60, 82.0, 49.47   # imajev's wordmark size and placement


def wordmark(font_path, text="matchev"):
    font = TTFont(font_path)
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    scale = SIZE / font["head"].unitsPerEm
    pen, x = SVGPathPen(glyphs), 0.0
    for ch in text:
        name = cmap[ord(ch)]
        glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x, 0)))
        x += glyphs[name].width * scale
    return pen.getCommands(), x


def svg(d, width, ink, other):
    bar = lambda x, y, fill, extra="": f'<rect x="{x}" y="{y}" width="18" height="7" rx="2" fill="{fill}"{extra}/>'
    line = lambda d_, c: f'<path d="{d_}" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round"/>'
    w = round(X0 + width + 6, 1)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="64" viewBox="0 0 {w} 64" role="img" aria-label="matchev">'
            f'<title>matchev</title><defs><pattern id="h" width="4" height="4" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="4" height="4" fill="none"/><line x1="0" y1="0" x2="0" y2="4" '
            f'stroke="{other}" stroke-width="2"/></pattern></defs>'
            + bar(4, 10, ink) + bar(4, 28.5, other) + bar(4, 47, "url(#h)", f' stroke="{other}" stroke-width="1.2"')
            + bar(44, 10, ink) + bar(44, 28.5, ink) + bar(44, 47, other)
            + line("M22 13.5H44", ink) + line("M22 13.5C33 13.5 33 32 44 32", ink) + line("M22 32C33 32 33 50.5 44 50.5", other)
            + f'<path transform="translate({X0:.2f} {BASE:.2f})" d="{d}" fill="{ink}"/></svg>\n')


if __name__ == "__main__":
    d, width = wordmark(sys.argv[1])
    out = Path(__file__).resolve().parents[1] / "docs" / "assets" / "brand"
    out.mkdir(parents=True, exist_ok=True)
    (out / "logo-light.svg").write_text(svg(d, width, "#111111", "#8F8F8A"))
    (out / "logo-dark.svg").write_text(svg(d, width, "#EDEDEA", "#6A6A66"))
    print(out, round(width, 1))
