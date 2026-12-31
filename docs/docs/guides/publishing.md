---
icon: octicons/cloud-16
---

# Publishing to mjswan Cloud

[Deployment](deployment.md) covers hosting a built `dist/` yourself. mjswan Cloud is the
alternative: upload only the *data* files and get a hosted page back, with no static host
to configure and no `base_path` to get right.

!!! note "Beta"
    mjswan Cloud is in beta. The `publish` verb, the token env vars, and the URL shape are
    stable enough to script against; the hosted UI is still moving.

## What gets uploaded

Only data files travel, never the compiled JavaScript. Cloud renders your
simulation with its own pinned copy of the engine, loaded from a CDN.

| Uploaded | Not uploaded |
|---|---|
| `manifest.json` | `index.html`, `logo.svg`, `robots.txt` |
| `scene.mjz` | the compiled JS/CSS bundle and its WASM (`assets/`) |
| `policy/<policy-id>.onnx` | `_headers`, `coi-serviceworker.js` |
| traced graphs (`mdp/<mdp-id>/{obs,term,command,event}/`) | |
| `assets/<motion-id>.npz`, `assets/<splat-id>.spz`, `assets/<splat-id>.collider.glb` | |
| `assets/<skin-id>.vrm`, `assets/<skin-id>.glb` | |
| `<project-id>/LICENSE`, `NOTICE` and `<project-id>/licenses/` (64 KB each at most) | the root `LICENSE` and `THIRD_PARTY_LICENSES.md`, the engine's own |

What travels is exactly the [simulation document](../getting-started/core-concepts.md#output-structure),
so a `.swn` written by `app.save_document()` publishes the same file set as the directory
it came from: `mjswan publish sim.swn`.

Limits: see "Service limits" in the [mjswan Cloud Terms](https://mjswan.com/terms). They
count what the build holds, each scene's `.mjz` unpacked, and a file two scenes share once.

Cloud keeps every file once, under the SHA-256 of its bytes, so `publish` sends only what
Cloud does not hold yet: publishing a build again, or one that shares meshes, policies or
clips with any simulation on Cloud, sends only what is new. A scene's `.mjz` travels as its
files, and a policy as pieces cut at its larger weight tensors, so a retrained policy sends
only the layers that changed. Cloud checks every piece's SHA-256 before it publishes
anything (`Checking n of m piece(s)…`), and a piece that changed or was damaged on the way
stops the whole upload.

Cloud takes `.mjz` scenes only, so `mjswan publish` refuses a build with a scene added
as `add_scene(model=...)` (a `.mjb`). Add it with `spec=` to publish it.

Before the first byte moves, `publish` prints every license file it will carry with the
license it identifies, `demo/LICENSE (Apache-2.0)` or
`demo/licenses/LICENSE.unitree_go2 (BSD-3-Clause)`, so nothing travels unseen. A file under a
*restricted* license (Creative Commons NC / SA / ND, the GPL family) earns a warning naming
the clause; the publish goes ahead, and the responsibility is yours. A file whose terms
forbid redistribution (the Max Planck research license behind SMPL and AMASS, Universal
Robots' graphical-documentation terms, or one tagged `LicenseRef-AMASS` / `LicenseRef-SMPL`)
is refused locally, naming the file; the platform refuses the same file at commit. A custom
text is carried and shown without comment. See
[Licenses](../getting-started/core-concepts.md#licenses) for how the files get into the
build.

### Skins

A skin is uploaded as it was bundled, and checked the way Cloud checks it at commit:

- A file the engine cannot draw is refused locally: anything but one whole binary glTF
  with everything embedded, or one compressed with Draco, meshopt or KTX2/Basis. Export
  it again as glTF Binary, without compression.
- So is one Cloud does not take as it is: a `.vrm` with no VRM extension or a `.glb` with
  one, a glTF JSON chunk over 8 MB, or a VRM meta longer than Cloud stores (256
  characters a name, 32 authors, 2048 characters a URL).
- A VRM's license is read from the file itself. One that forbids redistribution is
  refused: publishing hosts it for anyone to download.
- A VRM only its author, or someone they licensed, may use as an avatar is sent only on
  your word. `mjswan publish` names the file and its license and asks whether you are
  its author or licensed by them; answer no, or run without a terminal, and the publish
  stops before any upload. The page then shows that the uploader confirmed they are.
- A VRM for non-commercial use only earns a warning, and its page says so.

A `.glb` carries its license as any other component does: its config's `license` and
`notice` become `LICENSE.skin-<id>` and `NOTICE.skin-<id>` in the project's `licenses/`,
checked like the files above. From Python, `publish_dist(..., attest=...)` is asked the same question,
once per such VRM, with the file and its terms.

!!! warning "Custom-TS builds are rejected"
    A build whose `manifest.json` carries `uses_custom_js: true` or names a `plugins`
    module (one using a `*Binding` with `ts_src`, i.e. an author-written TypeScript term
    class) cannot be published. Cloud will not execute author-supplied code in its own
    origin. Traced ONNX terms are fine; they are inert data run by a fixed runtime. This is
    checked locally before any upload starts.

!!! warning "Splats are published from the build"
    Cloud serves only the files a document carries, so a build with `add_splat(url=...)`
    or a URL `collider_url` is refused: bundle the splat with `add_splat(source=...)`
    and give its collider as a local file.

## From the CLI

```bash
python build.py                # writes dist/
mjswan publish dist --title "G1 Locomotion"
```

The first `publish` runs a GitHub sign-in automatically (a `gh`-style loopback OAuth flow)
and prints the resulting page URL:

```
Published! https://mjswan.com/s/<id>
```

Manage the session explicitly when you want to:

```bash
mjswan login             # or --no-open to print the URL instead, e.g. over SSH
mjswan whoami
mjswan logout
```

## From Python

`Builder.build()` returns an `MjswanApp`, which publishes directly, with no
intermediate `dist/` path to pass around:

```python
app = builder.build()
result = app.publish(title="G1 Locomotion", tags=["locomotion", "g1"])
print(result.id)
```

## In CI

Interactive login has no place in a pipeline. Set `MJSWAN_TOKEN` instead and the browser
flow is skipped:

```yaml
- name: Build and publish
  run: |
    uv run python build.py
    uv run mjswan publish dist --title "Nightly"
  env:
    MJSWAN_TOKEN: ${{ secrets.MJSWAN_TOKEN }}
    MJSWAN_NO_LAUNCH: "1"
```

| Variable | Effect |
|---|---|
| `MJSWAN_TOKEN` | Access token. Equivalent to `--token`; skips the interactive login. |
| `MJSWAN_API_BASE` | Cloud API base URL. Defaults to `https://api.mjswan.com`. Requests to it carry your token, so it must be https, or http on `localhost`, `127.0.0.1` or `::1` for a local server; a redirect is refused rather than followed. |
| `MJSWAN_WEB_BASE` | Web app base used to build the printed page URL. Defaults to `https://mjswan.com`. |

## Embedding a published simulation

A published page can be embedded like any other, and the npm engine can load a published
`manifest.json` directly. See [Embedding](embedding.md) and the
[Engine API](../api/engine.md).
