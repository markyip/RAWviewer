# Headless MCP server

Non-destructive edits for an AI agent: **XMP sidecars + a small JPEG preview loop**. Does not start Qt/GUI. Original pixels are never overwritten.

Typical loop: `list_photos` / `get_photo` → `get_preview` → `set_adjustments` or `auto_adjust` → `get_preview` → `export_jpeg`.

## From the app: Share to AI agent

**Share to AI agent** (share menu or right-click) sets everything up for one share. Pick what the assistant should do
and where to open it:

| Open with | What happens |
|---|---|
| Claude Code, Cursor Agent, Gemini CLI | Opens in a terminal window and starts on the photo. It may first ask whether you trust the folder, and asks before using the tools. In Gemini CLI, **Trust parent folder** saves being asked at every share. |
| Cursor | Opens the share folder in a new window. Turn on the `rawviewer` server if Cursor asks, then paste: the sentence to send is already copied. |
| Copy the instructions | For any other assistant. |

Only assistants found on the computer are listed. RAWviewer makes a folder in the system's temporary folder for each
share and deletes old ones after two days. It holds the previews (up to 2048 px, without EXIF, XMP or location), the
instructions and the server settings (`mcp.json` for Claude Code, `.cursor/mcp.json` for Cursor,
`.gemini/settings.json` for Gemini CLI). Your own assistant settings are not changed. The assistant's company receives what the assistant reads: the preview, the description, file
names and paths.

### A whole folder

**Tools → Edit this folder with AI…** shares every photo of the open folder, or only those the gallery is narrowed to
by a search or filter. Sharing a selection of more than 8 photos works the same way. The assistant:

1. looks at numbered thumbnail sheets, 24 photos each;
2. edits one typical photo of each scene and checks it;
3. copies that look to the rest of the scene with `copy_adjustments`, which also evens out the exposure from the
   camera settings (or the measured brightness, if a photo has none);
4. checks new sheets and corrects what stands out.

It can open only the photos you shared. The assistant's company receives the thumbnails, some larger previews, file
names, paths, dates and camera settings. Copying replaces the color and light of photos you had already edited, but
keeps their crop, masks, retouching and stars.

**Tools → Undo AI edits…** puts every XMP file back exactly as it was before the last run in this folder. Photos you
changed after the assistant did are left alone, and undo no longer offers them. Stop the assistant first, or it may go
on editing. The records are in `~/.rawviewer/ai_runs`, for the last 20 runs; servers you set up yourself are recorded
too.

Measured on an Apple silicon Mac with 33-megapixel RAW files: 2 to 3 s for a sheet of 24 unedited photos, 16 s when all
are edited, and 1 s to copy a look to 23 photos.

## Set it up yourself

One folder of photos per server. Every path the tools take must be inside it.

Packaged Mac app (no Python needed):

```json
{
  "mcpServers": {
    "rawviewer": {
      "command": "/Applications/RAWviewer.app/Contents/MacOS/RAWviewer",
      "args": ["--mcp-server", "--root", "/path/to/photos"]
    }
  }
}
```

Source checkout:

```json
{
  "mcpServers": {
    "rawviewer": {
      "command": "/path/to/RAWviewer/.pixi/envs/default/bin/python3",
      "args": ["/path/to/RAWviewer/src/main.py", "--mcp-server", "--root", "/path/to/photos"]
    }
  }
}
```

Cursor reads this from `.cursor/mcp.json` in a project, or from its settings. Claude Code takes the file with
`claude --mcp-config mcp.json`. Gemini CLI reads it from `.gemini/settings.json` in a trusted folder. On Windows, use Share to AI agent: it fills in the installed app's Python and paths.

The server speaks one JSON message per line on stdin and stdout, as the
[MCP specification](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) says. Clients that send
`Content-Length` headers, as test builds of 4.0 expected, still get them back. Everything else the program prints goes to
stderr.

## Tools (v1)

| Tool | Notes |
|------|--------|
| `list_photos` | RAW + JPEG/TIFF/etc. Optional `glob`, `limit`. |
| `contact_sheet` | Up to 24 numbered thumbnails with file, time and exposure. Optional `page`, or `photos` by number or path. |
| `copy_adjustments` | One photo's edits on up to 40 others. Evens out exposure by up to 1 stop unless `match_exposure` is false. |
| `undo_changes` | Photos back to how they were before this conversation; optional `photos`. |
| `get_photo` | EXIF summary, rating, label, keywords, adjustments. |
| `get_preview` | JPEG of the **current edit** (long edge ~1000). Image content + path/width/height. |
| `set_adjustments` | Partial slider patch → XMP. Values clamped to `SLIDER_SPECS`. |
| `auto_adjust` | App Auto: WB + Light + straighten. Does **not** bake P-key Reconstruct. |
| `reset_adjustments` | Defaults; keeps rating/label/keywords. |
| `apply_preset` | Named preset from `raw_xmp_presets` library. |
| `set_catalog` | `rating` / color `label` / `keywords`. |
| `export_jpeg` | Bake JPEG under the root. `strip_gps` default `true`. No watermark. |
| `save_derivative` | Copy an image the agent made next to the photo as `{name}_gen.jpg` (or `.webp`): `image_file` for a picture in the share folder, or `image_base64`. Never overwrites an existing file. |

No generative inpainting, no mask alpha dump, no brush/heal tools in v1.

## Known gaps

- Checked on a Mac in December 2026:

  | Assistant | Connects | Edited photos from start to finish |
  |---|---|---|
  | Claude Code | Yes | Yes: one test picture and a 12-picture test folder |
  | Cursor Agent | Yes | Not tried |
  | Gemini CLI 0.74 | Yes | Not tried |

  Windows has not been tried at all, nor has a folder of RAW files with any assistant.
- The app picks up sidecars written by MCP while the photo is open (`mcp_live_reload`, on by default).
- Preview decode uses `UnifiedImageProcessor.decode_raw_edit_base` (half-res). That module imports Qt but this server never starts `QApplication`.
- `export_jpeg` is a bake to a **new** file under the root; it does not replace the original.
