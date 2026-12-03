import { useCallback, useEffect, useState } from "react";
import LatticeLoader from "@/components/lattice-loader/LatticeLoader";
import { Layout } from "@/components/layout";
import { LineChart } from "@/features/Charts";
import { fetchHealth, fetchMetrics, fetchModelInfo, fetchStatus, Health, ModelInfo, ModelStatus, REGIONS, RunMetrics } from "@/features/lesion";

const COLORS = { whole_tumor: "rgb(95 151 255)", tumor_core: "rgb(49 202 202)", enhancing_tumor: "rgb(239 177 61)" } as const;

const FACTS = [
  ["Input", "FLAIR, T1, T1ce and T2 of one study: co-registered, skull-stripped, 1 mm NIfTI."],
  ["Network", "U-Net on a RadImageNet ResNet50 encoder. Axial, coronal and sagittal answers are averaged."],
  ["Data", "BraTS 2021 glioma studies: 875 patients to train, 188 to validate, 188 held out to test."],
  ["Limits", "It cannot screen healthy people, rule out a tumor, or vouch for scans from untested hospitals."],
] as const;

export default function Model() {
  const [status, setStatus] = useState<ModelStatus>("checking");
  const [metrics, setMetrics] = useState<RunMetrics | null>(null);
  const [failed, setFailed] = useState("");
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [health, setHealth] = useState<Health | null>(null);

  const load = useCallback(() => {
    setStatus("checking");
    setFailed("");
    void fetchStatus().then(setStatus);
    fetchModelInfo().then(setInfo).catch(() => setInfo(null));
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchMetrics().then(setMetrics).catch(() => setFailed("Training results could not be loaded. Start the analysis server, or restart it if it was already running, then check the server again."));
  }, []);
  useEffect(load, [load]);

  const history = metrics?.history ?? [];
  const best = history.reduce<(typeof history)[number] | undefined>((a, b) => (!a || b.validation_dice > a.validation_dice ? b : a), undefined);
  const test = metrics?.evaluation;
  const epochs = history.map((record) => record.epoch);

  return (
    <Layout status={status} onRefresh={load}>
      <div className="mx-auto flex w-full max-w-[960px] flex-col gap-6 px-4 py-8 sm:px-6 sm:py-12">
        <div>
          <h1 className="text-2xl font-bold tracking-tight sm:text-4xl">Model results</h1>
          <p className="mt-2 max-w-prose text-muted-foreground">
            {test ? `Dice overlap on ${test.test_patients} held-out test patients, using epoch ${test.selected_epoch}.`
              : best ? `Validation Dice at the best epoch so far, number ${best.epoch}. The held-out test has not been run yet.`
              : metrics ? "Results appear after the first training epoch."
              : "Dice overlap between predicted and reference tumor regions."}
          </p>
          {failed && <p role="alert" className="mt-3 text-sm text-warning">{failed}</p>}
          {!metrics && !failed && <div className="mt-4"><LatticeLoader label="Loading results" pattern="ripple" cellSize={5} gap={2} fontSize={14} color="hsl(var(--primary))" /></div>}
        </div>

        {best && (
          <>
            <dl className="panel grid divide-y sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              {REGIONS.map(({ key, name, includes }) => (
                <div key={key} className="p-5">
                  <dt className="flex items-center gap-2 text-sm font-medium"><span aria-hidden className="size-2.5 rounded-sm" style={{ background: COLORS[key] }} />{name}</dt>
                  <dd className="mt-2 text-4xl font-bold tracking-tight">{(test ? test.test[key].mean_dice : best[`validation_dice_${key}`]).toFixed(3)}</dd>
                  <dd className="mt-1 text-[13px] text-muted-foreground">{includes}</dd>
                </div>
              ))}
            </dl>

            <section className="panel p-5">
              <h2 className="mb-4 font-bold">Validation Dice by epoch</h2>
              <LineChart caption="Validation Dice for each tumor region by epoch" labels={epochs}
                series={REGIONS.map(({ key, name }) => ({ name, color: COLORS[key], values: history.map((r) => r[`validation_dice_${key}`]) }))} />
            </section>
            <section className="panel p-5">
              <h2 className="mb-4 font-bold">Training loss by epoch</h2>
              <LineChart caption="Training loss by epoch" labels={epochs} series={[{ name: "Loss", color: "hsl(var(--primary))", values: history.map((r) => r.train_loss) }]} />
            </section>
          </>
        )}

        {test && (
          <section className="panel overflow-x-auto p-5">
            <h2 className="mb-3 font-bold">Held-out test</h2>
            <table className="w-full min-w-[28rem] text-sm">
              <thead><tr className="border-b text-left text-muted-foreground"><th className="py-2 font-medium">Region</th><th className="text-right font-medium">Mean Dice</th><th className="text-right font-medium">HD95</th><th className="text-right font-medium">Volume error</th></tr></thead>
              <tbody className="tabular-nums">
                {REGIONS.map(({ key, name }) => (
                  <tr key={key} className="border-b last:border-0">
                    <th className="py-2 text-left font-normal">{name}</th>
                    <td className="text-right">{test.test[key].mean_dice.toFixed(3)}</td>
                    <td className="text-right">{test.test[key].mean_hd95_mm == null ? "Not available" : `${test.test[key].mean_hd95_mm!.toFixed(1)} mm`}</td>
                    <td className="text-right">{test.test[key].mean_abs_volume_error_ml.toFixed(1)} mL</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {info && (
          <section className="panel p-5">
            <h2 className="font-bold">Running on this server</h2>
            <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
              {[["Loaded checkpoint", info.epoch ? `Epoch ${info.epoch}` : "None"], ["Hardware", info.device],
                ["Viewing planes", info.planes?.join(", ") ?? "Not loaded"], ["Architecture", info.architecture],
                ...(health ? [["Input checks", health.calibration_available ? "Calibrated" : "Not calibrated. Run notebook 1."], ["Analyses in history", String(health.studies_stored)]] : [])].map(([term, value]) => (
                <div key={term}><dt className="text-[13px] text-muted-foreground">{term}</dt><dd className="break-words">{value}</dd></div>
              ))}
            </dl>
          </section>
        )}

        <dl className="divide-y border-y">
          {FACTS.map(([term, text]) => (
            <div key={term} className="grid gap-1 py-4 sm:grid-cols-[10rem_1fr]"><dt className="font-medium">{term}</dt><dd className="max-w-prose text-muted-foreground">{text}</dd></div>
          ))}
        </dl>
      </div>
    </Layout>
  );
}
