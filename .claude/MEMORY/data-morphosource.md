# MorphoSource Data Acquisition

`scripts/download_morphosource_project.py` downloads the open media of a MorphoSource project into
`data/`. The default project is **000381689**, *"UF Photogrammetry scans at the Florida Museum of
Natural History"*. It is the source of the UF scenes that `prepare_uf_dataset.py` consumes.

- **Install:** `morphosource>=1.2.0` is in `requirements.txt`. For an existing env, run
  `python -m pip install --upgrade morphosource`. It is pure Python with no numpy dependency.
- **API key:** export `MORPHOSOURCE_API_KEY` (Dashboard → Profile → *View API Key*). `--dry-run` does not need
  it. A download implies consent to the [user agreements](https://www.morphosource.org/terms) for those files.

## What is in project 000381689

Each specimen has one image series plus one or two meshes:

| Kind | File | Open count | Total |
|------|------|-----------:|------:|
| `images` | `<specimen>_images.zip` — `cameraN/*.jpg` + `*.jpg.mask.png` | 662 | 737 GB (avg 1.1 GB, max 14 GB) |
| `highpoly` | `<specimen>_mesh_highpoly.zip` | 478 | ~71 GB |
| `lowpoly` | `<specimen>_mesh_lowpoly[_edited].zip` | 482 | ~60 GB |
| **all** | | **1,818** (596 specimens) | **~869 GB** |

The default sample (3 specimens, images + high-poly mesh) is ~3.2 GB.

## Flags

```
--project-id 000381689        MorphoSource project id
--output-dir PATH             default data/morphosource/<project_id>
--kinds images highpoly       subset of {images, lowpoly, highpoly}
--num-specimens 3             size of the seeded sample
--seed 0                      sample seed
--all-specimens               every eligible specimen instead of a sample
--specimen ID [ID ...]        explicit physical object ids; bypasses sampling
--specimen-file PATH          ids from a text file, one per line; combines with --specimen
--dry-run                     write manifest + print the size table, download nothing
--extract                     unzip each bundle beside itself
--overwrite                   re-download even when a complete file is present
--use-statement TEXT          sent with each download request (default: research statement)
--use-categories Research     MorphoSource use categories
```

A specimen is *eligible* only if it has an open medium of **every** requested kind (422 for the
default kinds). `--specimen` and `--specimen-file` skip that check and warns about gaps.

## Output layout

```
data/morphosource/000381689/
  manifest.json                        # project, selection args (incl. seed), every planned file
  UF_Fish_233247__000811670/           # sanitised physical_object_title + "__" + object id
    metadata.json                      # this specimen's slice of the manifest
    UF_Fish_233247_images.zip          # without --extract
    UF_Fish_233247_mesh_highpoly.zip
    UF_Fish_233247_images/             # with --extract; the zip is deleted
      camera1/camera1_IMG_8717.JPG
      camera1/camera1_IMG_8717.jpg.mask.png
      ms_usage_std_comm_no_rearc_ms_3d_limited.pdf
      media-manifest-<uuid>.csv / .xlsx
```

**A download is a bundle, not the media file.** Each zip holds the payload as an inner zip
(`Media <id> - <title>/<name>-<id>.zip`), the usage agreement and the media manifests. `--extract`
unwraps both layers and deletes **both** zips. A plain `unzip` stops one level short.

- Meshes unwrap to `object_full.obj` + `.mtl` + `object_full_diffuse.1001.png`.
- Image series unwrap to `cameraN/` dirs in the mixed layout that `prepare_uf_dataset.py` parses,
  including the doubled `.jpg.mask.jpg.mask.png` suffix it strips. Give that script the
  whole `_images` directory:

```bash
python scripts/download_morphosource_project.py --num-specimens 1 --extract
python pipeline/preparation/prepare_uf_dataset.py \
    data/morphosource/000381689/UF_Fish_181080__000816964/UF_Fish_181080_images \
    --out data/uf_fish_181080
```

**Resuming:** run the command again. Downloads are atomic (`.zip.part` → `os.replace`) and checked
with `zipfile.is_zipfile`. A re-run skips complete zips or, under `--extract`, unpacked directories.

- It cannot skip on size: MorphoSource re-packs each bundle, so sizes never match `file_size_all`.
- A re-run *without* `--extract` over extracted specimens downloads the zips again. Use one form.
- Extraction rejects zip members with absolute or `..` paths.

## MorphoSource API gotchas

- **`search_media()` has no project filter**, but the REST API has a `project` facet. The script calls
  the internal `morphosource.fetch.fetch_items(url=Endpoints.MEDIA, params={"f.project": ...})` and
  wraps the dicts in `morphosource.search.Media`. This reuses paging, `download_bundle()` and
  `get_file_metadata()`. The `>=1.2.0` pin exists because these names are internal.
- **Every API field is wrapped in a list** (`{"id": ["000811670"]}`). `first()` unwraps them.
- **`media.visibility` is `"open"`**, but the facet value is `"Open Download"`
  (`DownloadVisibility.OPEN`). The script filters on the server, then checks again on the client.
- **`file_name` is empty in search results** for 1,803 of the 1,818 open media. Real names come from
  `GET /api/media/<id>/file-metadata`, one request each.
- **`short_description` is the cheap kind signal** (`"High polygon mesh"`, `"Low polygon mesh"`,
  `"Edited low polygon mesh"`). 196 open meshes lack it. They fall back to the file name, then to a
  size ranking of the two sibling meshes under one `media_parent_id`.
- **Classification for *sampling* must not use the network.** `/file-metadata` returns 503 under
  bursts, which made one `--seed` pick different specimens per run. `classify_media()` uses only the
  search response. `refine_kinds()` sends requests later, for the selected specimens only.
- `/file-metadata` is rate-limited: 2 workers with exponential backoff (`METADATA_WORKERS`,
  `METADATA_RETRIES`, `METADATA_BACKOFF`).
- **The `www.morphosource.org` HTML is behind Cloudflare** (*Access Denied*), but `/api/...` is open.
  Project metadata: `GET /api/projects/<id>` → `response.collection.title[0]`. The package has no
  helper for it.
- `DownloadConfig` raises `ValueError` without `use_statement` plus `use_categories` or
  `use_category_other`.
