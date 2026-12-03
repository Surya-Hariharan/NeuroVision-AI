import { useEffect, useMemo, useRef, useState } from "react";
import { Niivue, NVImage, SLICE_TYPE } from "@niivue/niivue";
import LatticeLoader from "@/components/lattice-loader/LatticeLoader";
import { decodeFile, Result, TissueLabel, TISSUES } from "./lesion";

export const VIEWS = [
  { key: "multi", label: "Three planes", type: SLICE_TYPE.MULTIPLANAR },
  { key: "axial", label: "Axial", type: SLICE_TYPE.AXIAL },
  { key: "coronal", label: "Coronal", type: SLICE_TYPE.CORONAL },
  { key: "sagittal", label: "Sagittal", type: SLICE_TYPE.SAGITTAL },
] as const;
export type View = (typeof VIEWS)[number]["key"];
export type Overlay = "none" | "mask" | "heatmap";

const TRANSPARENT_BELOW_MINIMUM = 1;
// Grad-CAM++ values run from 0 to 255. Weak values below this share of the peak are not drawn.
export const HEATMAP_FLOOR = 0.3;

/** Position in mm of the strongest heatmap voxel, which lies inside the largest predicted region. */
function peakPosition(heatmap: NVImage): [number, number, number] | null {
  const values = heatmap.img;
  const { dims, affine } = heatmap.hdr ?? {};
  if (!values || !dims || !affine) return null;
  let peak = 0;
  for (let index = 1; index < values.length; index++) if (values[index] > values[peak]) peak = index;
  const voxel = [peak % dims[1], Math.floor(peak / dims[1]) % dims[2], Math.floor(peak / (dims[1] * dims[2]))];
  return [0, 1, 2].map((row) => affine[row][3] + voxel.reduce((sum, value, axis) => sum + affine[row][axis] * value, 0)) as [number, number, number];
}

function tissueColormap(hidden: ReadonlySet<TissueLabel>) {
  const map = { I: [0, 1, 2, 3, 4], R: [0, 0, 0, 0, 0], G: [0, 0, 0, 0, 0], B: [0, 0, 0, 0, 0], A: [0, 0, 0, 0, 0] };
  for (const { label, rgb } of TISSUES) {
    [map.R[label], map.G[label], map.B[label]] = rgb;
    map.A[label] = hidden.has(label) ? 0 : 255;
  }
  return map;
}

type Props = {
  scan: File;
  result: Result | null;
  view: View;
  overlay: Overlay;
  opacity: number;
  hidden: ReadonlySet<TissueLabel>;
};

export function VolumeViewer({ scan, result, view, overlay, opacity, hidden }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const [viewer, setViewer] = useState<Niivue | null>(null);
  const [error, setError] = useState("");
  const [location, setLocation] = useState("");
  const overlays = useMemo(() => result && {
    mask: decodeFile(result.mask_nifti_gzip_base64, "segmentation.nii.gz"),
    heatmap: result.gradcam_nifti_gzip_base64 ? decodeFile(result.gradcam_nifti_gzip_base64, "gradcam.nii.gz") : null,
  }, [result]);

  useEffect(() => {
    const instance = new Niivue({
      dragAndDropEnabled: false, isColorbar: false, backColor: [0, 0, 0, 1], crosshairColor: [1, 1, 1, 0.45],
    });
    // A fresh canvas per scan: a canvas keeps its WebGL context after the viewer is cleaned up.
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-label", "MRI slices. Scroll to move through slices, click to place the crosshair.");
    host.current!.replaceChildren(canvas);
    let active = true;
    let attached = false;
    setViewer(null);
    setError("");
    async function open() {
      const background = await NVImage.loadFromFile({ file: scan });
      const mask = overlays && await NVImage.loadFromFile({ file: overlays.mask, opacity: 0 });
      if (mask) mask.setColormapLabel(tissueColormap(new Set()));
      const heatmap = overlays?.heatmap && await NVImage.loadFromFile({
        file: overlays.heatmap, colormap: "hot", opacity: 0, cal_min: 255 * HEATMAP_FLOOR, cal_max: 255,
      });
      if (heatmap) heatmap.colormapType = TRANSPARENT_BELOW_MINIMUM;
      if (!active) return;
      await instance.attachToCanvas(canvas);
      attached = true;
      if (!active) return instance.cleanup();
      instance.onLocationChange = (data) => {
        const { mm, values } = data as { mm: ArrayLike<number>; values: { value: number }[] };
        const position = Array.from(mm).slice(0, 3).map((value) => Math.round(value)).join(", ");
        setLocation(`Position ${position} mm. Scan intensity ${Math.round(values[0]?.value ?? 0)}.`);
      };
      instance.addVolume(background);
      if (mask) instance.addVolume(mask);
      if (heatmap) instance.addVolume(heatmap);
      setViewer(instance);
    }
    open().catch((cause: unknown) => {
      if (active) setError(`${scan.name} could not be opened. ${cause instanceof Error ? cause.message : ""}`);
    });
    return () => {
      active = false;
      if (attached) instance.cleanup();
    };
  }, [scan, overlays]);

  useEffect(() => {
    viewer?.setSliceType(VIEWS.find((item) => item.key === view)!.type);
  }, [viewer, view]);

  useEffect(() => {
    if (!viewer) return;
    if (viewer.volumes.length > 1) {
      viewer.volumes[1].setColormapLabel(tissueColormap(hidden));
      viewer.setOpacity(1, overlay === "mask" ? opacity : 0);
    }
    if (viewer.volumes.length > 2) viewer.setOpacity(2, overlay === "heatmap" ? opacity : 0);
    viewer.updateGLVolume();
  }, [viewer, overlay, opacity, hidden]);

  // Open new findings, and the heatmap, with all three planes cutting through the predicted tumor.
  const onHeatmap = overlay === "heatmap";
  useEffect(() => {
    const position = viewer && viewer.volumes.length > 2 ? peakPosition(viewer.volumes[2]) : null;
    if (!viewer || !position) return;
    viewer.scene.crosshairPos = viewer.mm2frac(position);
    viewer.drawScene();
    viewer.createOnLocationChange();
  }, [viewer, onHeatmap]);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-[10px] bg-black">
      <div className="relative min-h-0 flex-1">
        <div ref={host} className="absolute inset-0" />
        {!viewer && !error && <div data-loading className="absolute inset-0 grid place-items-center text-white"><LatticeLoader label="Opening scan" pattern="spiral" showTimer={false} cellSize={5} gap={2} fontSize={14} color="#e8ebee" /></div>}
        {error && <p role="alert" className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-white">{error}</p>}
      </div>
      <p className="h-7 truncate px-3 text-xs leading-7 text-white/60">{location || scan.name}</p>
    </div>
  );
}
