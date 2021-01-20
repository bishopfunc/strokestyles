# Segmentation output format
The segmentation procedure generates JSON files, which are located under the
`output/data/glyphs` directory. Each glyph is stored as a separate JSON file.
The filename is composed of two parts, separated by underscores: The first part
is the font name (note that this can be different from the actual TrueType file
name) and the second part is the character. If the character is lower case, it
will be prefixed by a string `"lower"` also separated by underscores (this is
necessary since Windows and in some cases also MacOS, it seems, are not
case-sensitive). For example, `Arial Bold_A.json` and `Arial Bold_lower_a.json`
would be the files for "A" and "a" in the Arial Bold font.

The segmentation procedure can also handle SVG files, in which case the name is
considered to be a whitespace character.

## Format 
Each segmented glyph is stored as a JSON file, which contains the following information
- Stroke connectivity information
- Information on the glyph
- The original glyph shape 
- Segmented strokes, both spine thickness info as well as the corresponding glyph area.

All shapes are stored as polylines, consisting of a `2xN` json array with two
rows of `N` coordinates (horizontal and vertical), and assuming the origin is on
the top-left. A compound shape is stored as a (`M*2*N`) array of `M` such
polylines.

The following is a description of the JSON entries, organized according to the
hierarchy of a file. Some of the entries are currently unused and will be
described skipped.

- `connectivity`: Connectivity information between strokes
  - `links': Incidence relations between strokes, each link is stored as a dictionary with the following entries:
    - `link_stroke`: Index of the stroke incident stroke.
    - `linked_stroke`: Index of the stroke it is incident to.
    - `link_terminal`: The endpoint of the incident stroke, can be `0` first point or `1` last point.  
  - `terminals`: Stroke endpoints that are "free", that is they are not incident to any other stroke. These are again stored as JSON objects with the following entries:     
    - `stroke`: Index of stroke
    - `terminal`: Stroke endpoint index, can be `0` first point or `1` last point. 
- `info`: Glyph information (dictionary):
  - `char`: Character of this glyph.
  - `height`: Glyph height.
  - `name`: Font name.
  - `type`: Glyph type. "ttf" or "svg".
  - `width`: Glyph width (for kerning)
- `shape`: The input shape (sampled), stored as a compound shape
- `strokes`: A list of all segmented strokes, each stroke is a dictionary with the following entries:
  - `P`: The stroke spine polyline (`N*2` array).
  - `W`: Per-segment width profile (array with `N-1` elements). This takes into account discontinuous width profiles (e.g. at corners)
  - `Wv`: Per-vertex width profile (array with N elements)
  - `corner_flags`: Array of `N` corner flags. Indicating either no corner `0`, a corner `1` or a "flexure" (`2`, a bend, but not a sharp corner). 
  - `corner_radii`: Array of `N` curvature radius values. Only applies where `corner_flags` is non-zero. When this is the case, the value is the radius of curvature along the original glyph outline, representative of the corner or flexure.
  - `shape`: The shape of the glyph area corresponding to the stroke (strored as a compound shape, see above).
