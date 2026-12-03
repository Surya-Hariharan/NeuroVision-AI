/** Types, constants and API calls for lesion review. */
import { config } from "@/lib/config";

export const SEQUENCES = [
  { key: "flair", label: "FLAIR", hint: "Fluid-attenuated inversion recovery" },
  { key: "t1", label: "T1", hint: "T1-weighted, before contrast" },
  { key: "t1ce", label: "T1ce", hint: "T1-weighted, after contrast" },
  { key: "t2", label: "T2", hint: "T2-weighted" },
] as const;
export type Sequence = (typeof SEQUENCES)[number]["key"];
export type StudyFiles = Partial<Record<Sequence, File>>;

/** Mask labels as the API returns them. Colours match the viewer overlay. */
export const TISSUES = [
  { label: 4, name: "Enhancing tumor", rgb: [239, 177, 61] },
  { label: 1, name: "Necrotic or non-enhancing core", rgb: [49, 202, 202] },
  { label: 2, name: "Edema", rgb: [95, 151, 255] },
] as const;
export type TissueLabel = (typeof TISSUES)[number]["label"];

export const REGIONS = [
  { key: "whole_tumor", name: "Whole tumor", includes: "All three tissues" },
  { key: "tumor_core", name: "Tumor core", includes: "Enhancing and core" },
  { key: "enhancing_tumor", name: "Enhancing tumor", includes: "Enhancing only" },
] as const;
export type RegionKey = (typeof REGIONS)[number]["key"];

export type Measurement = {
  volume_ml: number;
  extent_mm: { left_right: number; anterior_posterior: number; inferior_superior: number } | null;
};
export type InputCheck = { check: string; status: "ok" | "warning"; detail: string };
export type Result = {
  epoch: number;
  planes: string[];
  input_checks: InputCheck[];
  plane_disagreement: number | null;
  measurements: Record<RegionKey, Measurement>;
  mask_nifti_gzip_base64: string;
  gradcam_nifti_gzip_base64: string | null;
  gradcam_axial_index: number | null;
  held_out_evaluation_available: boolean;
  study_id: string | null;
};
export type ModelStatus = "checking" | "ready" | "no-model" | "offline";

const CHECK_NAMES: Record<string, string> = {
  anterior_posterior_longest: "Header orientation",
  skull_stripped: "Skull stripping",
  flair_acquisition: "FLAIR slice thickness",
  t1_acquisition: "T1 slice thickness",
  t1ce_acquisition: "T1ce slice thickness",
  t2_acquisition: "T2 slice thickness",
  plane_agreement: "Agreement between viewing planes",
};
export const checkName = (id: string) => CHECK_NAMES[id] ?? id.replace(/_/g, " ");

const TOKENS: Record<string, Sequence> = { flair: "flair", t1: "t1", t1ce: "t1ce", t1gd: "t1ce", t1c: "t1ce", t2: "t2" };

/** Match files to sequences by the usual BraTS suffixes, for example case_t1ce.nii.gz. */
export function assignFiles(files: File[]): { matched: StudyFiles; skipped: string[] } {
  const matched: StudyFiles = {};
  const skipped: string[] = [];
  for (const file of files) {
    const stem = /\.nii(\.gz)?$/i.test(file.name) ? file.name.toLowerCase().replace(/\.nii(\.gz)?$/, "") : "";
    const token = stem.split(/[_\-. ]+/).reverse().find((part) => part in TOKENS);
    const key = token ? TOKENS[token] : undefined;
    if (key && !matched[key]) matched[key] = file;
    else skipped.push(file.name);
  }
  return { matched, skipped };
}

export async function fetchStatus(): Promise<ModelStatus> {
  try {
    const response = await fetch(`${config.apiBaseUrl}/lesion/status`);
    if (!response.ok) return "offline";
    return (await response.json()).checkpoint_available ? "ready" : "no-model";
  } catch {
    return "offline";
  }
}

export async function analyzeStudy(files: StudyFiles): Promise<Result> {
  const form = new FormData();
  for (const { key } of SEQUENCES) form.append(key, files[key]!);
  let response: Response;
  try {
    response = await fetch(`${config.apiBaseUrl}/lesion/analyze`, { method: "POST", body: form });
  } catch {
    throw new Error(`The analysis server at ${config.apiBaseUrl} did not respond. Start it and try again.`);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === "string" ? data.detail : `Analysis failed (HTTP ${response.status}).`);
  }
  return data as Result;
}

export function decodeFile(base64: string, name: string) {
  const binary = atob(base64);
  return new File([Uint8Array.from(binary, (character) => character.charCodeAt(0))], name);
}

export function download(file: Blob, name: string) {
  const url = URL.createObjectURL(file);
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function measurementsCsv(result: Pick<Result, "measurements">) {
  const rows = REGIONS.map(({ key, name }) => {
    const { volume_ml, extent_mm } = result.measurements[key];
    return [name, volume_ml, extent_mm?.left_right ?? "", extent_mm?.anterior_posterior ?? "",
      extent_mm?.inferior_superior ?? ""].join(",");
  });
  return ["region,volume_ml,left_right_mm,anterior_posterior_mm,inferior_superior_mm", ...rows].join("\n") + "\n";
}

export type EpochRecord = {
  epoch: number;
  train_loss: number;
  validation_dice: number;
  validation_dice_whole_tumor: number;
  validation_dice_tumor_core: number;
  validation_dice_enhancing_tumor: number;
};
export type RunMetrics = {
  history: EpochRecord[];
  evaluation: {
    selected_epoch: number;
    test_patients: number;
    test: Record<RegionKey, { mean_dice: number; mean_hd95_mm: number | null; mean_abs_volume_error_ml: number }>;
  } | null;
};

export async function fetchMetrics(): Promise<RunMetrics> {
  const response = await fetch(`${config.apiBaseUrl}/lesion/metrics`);
  if (!response.ok) throw new Error(`The server answered ${response.status}.`);
  return response.json();
}

export type ModelInfo = {
  architecture: string; preprocessing: string; sequences: string[];
  device: string; epoch: number | null; planes: string[] | null;
};
export type Study = Pick<Result, "epoch" | "measurements" | "input_checks" | "plane_disagreement"> & {
  id: string; created: string; label: string;
};
export type Sample = { id: string; files: Record<Sequence, string> };

async function request(path: string, init?: RequestInit) {
  let response: Response;
  try {
    response = await fetch(`${config.apiBaseUrl}${path}`, init);
  } catch {
    throw new Error(`The analysis server at ${config.apiBaseUrl} did not respond. Start it and try again.`);
  }
  if (!response.ok) throw new Error(`The server answered ${response.status}. Restart it if it was already running.`);
  return response;
}

export const fetchModelInfo = (): Promise<ModelInfo> => request("/lesion/model").then((r) => r.json());
export const fetchStudies = (): Promise<Study[]> => request("/studies").then((r) => r.json());
export const deleteStudy = (id: string) => request(`/studies/${id}`, { method: "DELETE" });
export const fetchSamples = (): Promise<Sample[]> => request("/samples").then((r) => r.json());

/** Download the four files of a sample study, ready to use like uploaded files. */
export async function loadSample(sample: Sample): Promise<StudyFiles> {
  const entries = await Promise.all(SEQUENCES.map(async ({ key }) => {
    const blob = await (await request(`/samples/${sample.id}/${key}`)).blob();
    return [key, new File([blob], sample.files[key])] as const;
  }));
  return Object.fromEntries(entries);
}
