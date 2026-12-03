import { useCallback, useEffect, useState } from "react";
import { Link } from "wouter";
import GradientWaves from "@/components/GradientWaves";
import { Layout } from "@/components/layout";
import { fetchStatus, ModelStatus, TISSUES } from "@/features/lesion";
import { useDark } from "@/hooks/use-dark";

const STEPS = [
  ["Add the study", "Drop the FLAIR, T1, T1ce and T2 volumes of one patient. They stay in your browser while you preview them."],
  ["Run the analysis", "The model reads the brain from three viewing planes and combines the answers."],
  ["Read the result", "Scroll the scan with the predicted tumor on it, check the warnings, then download the mask and measurements."],
] as const;

const OUTPUTS = [
  ["Tumor mask", "Three tissues, each shown or hidden on the scan and downloadable as NIfTI."],
  ["Measurements", "Volume and extent of the whole tumor, tumor core and enhancing tumor."],
  ["Input checks", "Warnings when a study looks unlike the training data."],
  ["Grad-CAM++", "A heatmap of what raised the tumor score on one slice."],
] as const;

export default function Home() {
  const dark = useDark();
  const [status, setStatus] = useState<ModelStatus>("checking");
  const refresh = useCallback(() => { setStatus("checking"); void fetchStatus().then(setStatus); }, []);
  useEffect(refresh, [refresh]);

  return (
    <Layout status={status} onRefresh={refresh}>
      <section className="relative isolate flex min-h-[40rem] flex-col overflow-hidden border-b bg-card sm:min-h-[calc(100vh-10rem)]">
        <div aria-hidden className="absolute -inset-x-[30%] bottom-0 -z-10 h-[34%] sm:h-[60%] [mask-image:linear-gradient(to_bottom,transparent,black_35%)]">
          <GradientWaves lightMode={!dark} horizonColor={dark ? "#2747d6" : "#3552d8"} waveColor={dark ? "#16205a" : "#7d98ff"}
            crestColor={dark ? "#8aa2ff" : "#c9d4ff"} speed={0.25} amplitude={2} fogDepth={45} zoom={1.15} grain={0.08} quality="low" dpr={1.25}
            swellOnClick={false} parallaxStrength={0.25} mouseStrength={0.35} />
        </div>
        <div className="mx-auto w-full max-w-[1080px] px-4 pt-16 sm:px-6 sm:pt-24">
          <h1 className="max-w-3xl text-4xl font-bold leading-[1.05] tracking-tight sm:text-6xl">Glioma segmentation you can inspect slice by slice</h1>
          <p className="mt-5 max-w-xl text-lg text-muted-foreground">Upload four MRI sequences, see the predicted tumor on the scan and take the measurements with you. For research use only.</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link href="/review" className="button-primary px-6">Analyze a study</Link>
            <Link href="/review?sample=first" className="button-secondary px-6">Open a sample study</Link>
          </div>
        </div>
      </section>

      <div className="mx-auto w-full max-w-[1080px] px-4 sm:px-6">
        <section aria-labelledby="how-heading" className="py-16">
          <h2 id="how-heading" className="text-2xl font-bold tracking-tight">How a review works</h2>
          <ol className="mt-8 grid gap-8 md:grid-cols-3">
            {STEPS.map(([title, text], index) => (
              <li key={title} className="border-t-2 !border-foreground pt-4">
                <h3 className="font-bold">{index + 1}. {title}</h3>
                <p className="mt-2 text-muted-foreground">{text}</p>
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="outputs-heading" className="grid gap-8 border-t py-16 md:grid-cols-[1fr_2fr]">
          <div>
            <h2 id="outputs-heading" className="text-2xl font-bold tracking-tight">What you get</h2>
            <ul className="mt-5 space-y-2 text-sm">
              {TISSUES.map(({ label, name, rgb }) => <li key={label} className="flex items-center gap-3"><span aria-hidden className="size-3 rounded-sm" style={{ background: `rgb(${rgb})` }} />{name}</li>)}
            </ul>
          </div>
          <dl className="divide-y border-y">
            {OUTPUTS.map(([term, text]) => (
              <div key={term} className="grid gap-1 py-4 sm:grid-cols-[10rem_1fr]"><dt className="font-medium">{term}</dt><dd className="text-muted-foreground">{text}</dd></div>
            ))}
          </dl>
        </section>

        <footer className="flex flex-wrap justify-between gap-4 border-t py-8 text-[13px] text-muted-foreground">
          <p className="max-w-prose">Trained on BraTS 2021 glioma studies. It has not been validated for clinical use and cannot rule out a tumor.</p>
          <Link href="/model" className="link">See how well the model does</Link>
        </footer>
      </div>
    </Layout>
  );
}
