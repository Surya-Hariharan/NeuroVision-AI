# Web app and API

## Running

| Command | What you get |
| --- | --- |
| `python run.py` | Builds the website and serves it with the API at <http://127.0.0.1:8000/> |
| `python run.py --port 8080` | The same on another port |
| `python run.py --dev` | Auto-reloading API on port 8000 and website on <http://127.0.0.1:5173/> |

Run it from the repository root in the Python environment with the requirements installed. The first run
installs the website's packages.

```
Browser ──► one address ──► /          website
                            /api/...   ──► analysis ──► model
                                       ──► history  ──► SQLite
                                       ──► samples  ──► local test scans
```

In development the Vite server forwards `/api` to port 8000, so the browser still uses one address.

Interactive documentation: <http://127.0.0.1:8000/api/docs>.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | `checkpoint_available`, `calibration_available`, `studies_stored`, `samples_available` |
| `GET /api/lesion/status` | Whether a checkpoint and a held-out evaluation exist |
| `GET /api/lesion/model` | Architecture, preprocessing, GPU or CPU, loaded epoch and planes |
| `GET /api/lesion/metrics` | `history` per epoch and, after evaluation, `evaluation` on the test patients |
| `POST /api/lesion/analyze` | Segment one study |
| `GET /api/studies?search=&limit=&offset=` | History, newest first: `{ total, items }`; `limit` 1 to 100, default 20 |
| `GET /api/studies/{id}` | One saved analysis |
| `PATCH /api/studies/{id}` | Change `label` (1 to 80 characters) or `note` (up to 2,000) |
| `DELETE /api/studies/{id}` | Delete one analysis |
| `GET /api/samples` | Up to four local test patients |
| `GET /api/samples/{id}/{sequence}` | One file of a sample |

### Analyze a study

Send `multipart/form-data` with the fields `flair`, `t1`, `t1ce` and `t2`.

```powershell
curl.exe -F "flair=@case_flair.nii.gz" -F "t1=@case_t1.nii.gz" -F "t1ce=@case_t1ce.nii.gz" -F "t2=@case_t2.nii.gz" http://127.0.0.1:8000/api/lesion/analyze
```

| Response field | Meaning |
| --- | --- |
| `epoch`, `planes` | Which model answered |
| `measurements` | For `whole_tumor`, `tumor_core`, `enhancing_tumor`: `volume_ml` and `extent_mm` (`left_right`, `anterior_posterior`, `inferior_superior`), which is null when the region is empty |
| `input_checks` | List of `{ check, status: "ok" or "warning", detail }` |
| `plane_disagreement` | 0 when the three planes agree |
| `mask_nifti_gzip_base64` | Mask with labels 0, 1, 2, 4, on the grid of the uploaded FLAIR |
| `gradcam_nifti_gzip_base64`, `gradcam_axial_index` | Heatmap (0 to 255) on one axial slice, or null |
| `held_out_evaluation_available` | Whether test results exist |
| `study_id` | History entry, or null if it could not be saved |

### Errors

Errors return `{ "detail": ... }`.

| Code | Reason |
| --- | --- |
| 400 | Request addressed to a host name that is not allowed |
| 404 | Unknown endpoint, study or sample |
| 422 | Missing field, unreadable file, wrong grid, or invalid history change |
| 429 | Another analysis is running |
| 503 | No trained checkpoint, or the analysis failed (see the server log) |

## Settings

Set these as environment variables before starting. The app does not read `.env` files for them.

| Variable | Default |
| --- | --- |
| `LESION_MODEL_PATH` | `results/radimagenet_lesion/best.pt` |
| `LESION_HISTORY_DB` | `results/neurovision.db` |
| `LESION_SAMPLE_ROOT` | `data/raw/brats2021` |
| `LESION_CACHE` | `%LOCALAPPDATA%\neurovision\lesion-cache` (training) |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost,testserver` |

`VITE_API_BASE_URL` (website, build time) defaults to `/api` and normally needs no change.

## Stored data

The history is one SQLite file with a `studies` table: id, time, name, note, model epoch, plane
disagreement, measurements and input checks.

- **No images or masks are stored.** Uploaded files are processed for the request.
- The study name comes from the FLAIR file name. Use de-identified file names, and do not put patient
  identifiers in notes.
- To reset the history, stop the server and delete the database file.

## Security

The server is meant for one person on one computer.

- It listens only on `127.0.0.1`.
- It rejects requests for other host names.
- It has **no sign-in, no encryption and no access control**. Do not expose it to a network or use it with
  identifiable patient data.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Server offline" in the header | Start `python run.py`, then select the status to check again |
| "No trained model" | Finish training in notebook 2, or set `LESION_MODEL_PATH` |
| "Expected a trained ... checkpoint" in the log | The checkpoint was made with other code; retrain |
| "Use co-registered, skull-stripped BraTS-style NIfTI volumes" | The volume is not on the 240 × 240 × 155, 1 mm grid |
| No sample studies listed | The dataset or `patients.csv` is missing |
| Port already in use | Stop the other server, or use `--port` |
| Little movement on the pages | Your system has "reduce motion" turned on, which the website respects |
